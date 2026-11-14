"""SVM training/prediction over features exported by the team's shared extractor."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def read_schema(path):
    schema = json.loads(Path(path).read_text())
    columns = schema.get("feature_columns")
    if not isinstance(schema.get("extractor_version"), str) or not schema["extractor_version"].strip():
        raise ValueError("Schema needs an extractor_version identifying Thomas's export.")
    if (not isinstance(columns, list) or not columns
            or any(not isinstance(c, str) or not c.strip() for c in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError("feature_columns must be a nonempty list of unique names.")
    return schema


def read_table(path, id_column):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle), [])
    if len(set(header)) != len(header):
        raise ValueError("CSV has duplicate column names.")
    frame = pd.read_csv(path, dtype={id_column: str}, encoding="utf-8-sig")
    if id_column not in frame or frame.empty:
        raise ValueError("CSV must contain rows and the requested ID column.")
    if frame[id_column].isna().any() or frame[id_column].str.strip().eq("").any():
        raise ValueError("IDs cannot be missing or blank.")
    if frame[id_column].duplicated().any():
        raise ValueError("IDs must be unique.")
    return frame


def feature_matrix(frame, schema, metadata_columns):
    names = schema["feature_columns"]
    if set(names) & set(metadata_columns):
        raise ValueError("Identifiers, labels, and grouping columns cannot be features.")
    missing = set(names) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    features = frame.loc[:, names].apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Features must be finite numbers; resolve missing values in the shared extractor.")
    return features


def group_folds(features, labels, groups, n_splits, seed):
    if n_splits < 2:
        raise ValueError("At least two folds are required.")
    for label in (0, 1):
        if groups[labels == label].nunique() < n_splits:
            raise ValueError(f"Class {label} needs at least {n_splits} distinct groups.")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(features, labels, groups))
    for train, valid in folds:
        if labels.iloc[train].nunique() != 2 or labels.iloc[valid].nunique() != 2:
            raise ValueError("A grouped fold lacks one class; change the fold count or shared split.")
        if set(groups.iloc[train]) & set(groups.iloc[valid]):
            raise ValueError("Groups overlap between training and validation.")
    return folds


def positive_probability(model, features):
    positive_index = list(model.classes_).index(1)
    result = model.predict_proba(features)[:, positive_index]
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError("Invalid probability output.")
    return result


def train(args):
    schema = read_schema(args.schema)
    metadata = [args.id_column, args.label_column, args.group_column]
    if len(set(metadata)) != 3:
        raise ValueError("ID, label, and group columns must be distinct.")
    frame = read_table(args.input, args.id_column)
    if any(column not in frame for column in metadata):
        raise ValueError("Training CSV lacks a requested label or group column.")
    # Unknown labels are excluded for this task, never converted into negatives.
    known = frame[args.label_column].notna()
    excluded = int((~known).sum())
    frame = frame.loc[known].reset_index(drop=True)
    labels = pd.to_numeric(frame[args.label_column], errors="raise")
    if set(labels.unique()) != {0, 1}:
        raise ValueError("Known labels must contain both classes, encoded as 0 and 1.")
    labels = labels.astype(int)
    groups = frame[args.group_column]
    if groups.isna().any() or groups.astype(str).str.strip().eq("").any():
        raise ValueError("Known-label rows need nonempty sequence/cluster group identifiers.")
    features = feature_matrix(frame, schema, metadata)

    if args.split_column:
        if args.split_column in metadata or args.split_column in schema["feature_columns"]:
            raise ValueError("The split column must be separate from labels, groups, IDs, and features.")
        if args.split_column not in frame or set(frame[args.split_column]) != {"train", "validation"}:
            raise ValueError("Shared split column must contain only 'train' and 'validation', both present.")
        train_rows = np.flatnonzero(frame[args.split_column].eq("train"))
        valid_rows = np.flatnonzero(frame[args.split_column].eq("validation"))
        if set(groups.iloc[train_rows]) & set(groups.iloc[valid_rows]):
            raise ValueError("Shared split places the same group in training and validation.")
        if labels.iloc[train_rows].nunique() != 2 or labels.iloc[valid_rows].nunique() != 2:
            raise ValueError("Both classes are required in each shared split.")
    else:
        train_rows, valid_rows = group_folds(
            features, labels, groups, args.holdout_folds, args.seed)[0]

    x_train, y_train = features.iloc[train_rows], labels.iloc[train_rows]
    folds = group_folds(x_train, y_train, groups.iloc[train_rows], args.cv_folds, args.seed)
    # Scaling stays inside the pipeline and is refitted independently in every fold.
    pipeline = make_pipeline(StandardScaler(), SVC(probability=False, random_state=args.seed))
    common = {"svc__C": [0.1, 1.0, 10.0], "svc__class_weight": [None, "balanced"]}
    grid = [{**common, "svc__kernel": ["linear"]},
            {**common, "svc__kernel": ["rbf"], "svc__gamma": ["scale", 0.01]}]
    search = GridSearchCV(pipeline, grid, scoring=args.scoring, cv=folds,
                          n_jobs=args.jobs, error_score="raise")
    search.fit(x_train, y_train)

    # Explicit grouped out-of-fold calibration avoids SVC's hidden random CV.
    evaluated = CalibratedClassifierCV(
        estimator=clone(search.best_estimator_), method="sigmoid", cv=folds, ensemble=False)
    evaluated.fit(x_train, y_train)
    probabilities = positive_probability(evaluated, features.iloc[valid_rows])
    predictions = (probabilities >= 0.5).astype(int)
    truth = labels.iloc[valid_rows]
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
    report = {
        "task": args.task, "sklearn_version": sklearn.__version__,
        "selection_metric": args.scoring, "best_parameters": search.best_params_,
        "best_inner_cv_score": float(search.best_score_),
        "holdout_metrics": {
            "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
            "positive_recall": float(tp / (tp + fn)),
            "negative_recall": float(tn / (tn + fp)),
            "mcc": float(matthews_corrcoef(truth, predictions)),
            "roc_auc": float(roc_auc_score(truth, probabilities)),
            "brier_score": float(brier_score_loss(truth, probabilities)),
            "confusion_matrix_order_0_1": [[int(tn), int(fp)], [int(fn), int(tp)]]},
        "unknown_labels_excluded": excluded,
        "holdout_train_ids": frame.iloc[train_rows][args.id_column].tolist(),
        "holdout_validation_ids": frame.iloc[valid_rows][args.id_column].tolist(),
        "threshold": 0.5,
        "final_fit": "Selected settings refitted on all supplied known-label rows; holdout metrics above use training split only.",
        "schema": schema, "seed": args.seed,
        "training_csv_sha256": hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
    }
    final_folds = group_folds(features, labels, groups, args.cv_folds, args.seed)
    final_model = CalibratedClassifierCV(
        estimator=clone(search.best_estimator_), method="sigmoid", cv=final_folds, ensemble=False)
    final_model.fit(features, labels)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "schema": schema, "task": args.task,
                 "sklearn_version": sklearn.__version__, "metadata_columns": metadata},
                output / f"{args.task}_svm.joblib")
    (output / f"{args.task}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame({args.id_column: frame.iloc[valid_rows][args.id_column].to_numpy(),
                  "label": truth.to_numpy(), "probability": probabilities,
                  "prediction": predictions}).to_csv(output / f"{args.task}_validation.csv", index=False)
    print(json.dumps(report["holdout_metrics"], indent=2))


def predict(args):
    # Load only model files produced by you/the team: joblib uses pickle.
    artifact = joblib.load(args.model)
    if artifact["sklearn_version"] != sklearn.__version__:
        raise ValueError("Use the same scikit-learn version as training.")
    if read_schema(args.schema) != artifact["schema"]:
        raise ValueError("Feature contract differs from training; use the same extractor version and schema.")
    frame = read_table(args.input, args.id_column)
    features = feature_matrix(frame, artifact["schema"],
                              artifact["metadata_columns"] + [args.id_column])
    if args.probability_column == args.id_column:
        raise ValueError("Probability column cannot overwrite the ID column.")
    result = pd.DataFrame({args.id_column: frame[args.id_column],
                           args.probability_column: positive_probability(artifact["model"], features)})
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    print(f"Wrote {len(result)} predictions to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--task", choices=["anticancer", "hemolytic"], required=True)
    training.add_argument("--label-column", required=True)
    training.add_argument("--group-column", required=True)
    training.add_argument("--split-column", help="Optional team-shared train/validation assignment")
    training.add_argument("--output-dir", required=True)
    training.add_argument("--cv-folds", type=int, default=3)
    training.add_argument("--holdout-folds", type=int, default=5)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--jobs", type=int, default=1)
    training.add_argument("--scoring", choices=["balanced_accuracy", "roc_auc"],
                          default="balanced_accuracy")
    training.set_defaults(handler=train)
    prediction = commands.add_parser("predict")
    prediction.add_argument("--model", required=True)
    prediction.add_argument("--probability-column", required=True)
    prediction.add_argument("--output", required=True)
    prediction.set_defaults(handler=predict)
    for command in (training, prediction):
        command.add_argument("--input", required=True)
        command.add_argument("--schema", required=True)
        command.add_argument("--id-column", required=True)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
