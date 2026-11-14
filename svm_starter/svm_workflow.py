"""SVM training/prediction over features exported by the team's shared extractor."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import VarianceThreshold, f_classif
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC
from scipy.stats import loguniform
from peptide_features import NonemptySelectPercentile


SUBMISSION_COLUMNS = ["sequence", "anticancer_probability", "anticancer_prediction",
                      "hemolytic_probability", "hemolytic_prediction", "verdict"]
VERDICTS = {(1, 0): "Selective", (1, 1): "Works but toxic",
            (0, 1): "Toxic and doesn't work", (0, 0): "Does nothing"}


def validate_threshold(value):
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    return value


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
    frame = pd.read_csv(path, dtype={id_column: str}, encoding="utf-8-sig",
                        keep_default_na=False, na_values=[""])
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


def format_validation_report(report):
    """Render saved metrics without changing model decisions or calculations."""
    metrics = report["holdout_metrics"]
    (tn, fp), (fn, tp) = metrics["confusion_matrix_order_0_1"]
    total, correct = tn + fp + fn + tp, tn + tp
    task = report["task"]
    positive = "anticancer" if task == "anticancer" else "hemolytic"
    rows = [
        ("Accuracy", f"{metrics['accuracy']:.2%}"),
        ("Balanced accuracy", f"{metrics['balanced_accuracy']:.2%}"),
        ("Sensitivity (positive recall)", f"{metrics['positive_recall']:.2%}"),
        ("Specificity (negative recall)", f"{metrics['negative_recall']:.2%}"),
        ("ROC AUC", f"{metrics['roc_auc']:.4f}"),
        ("MCC", f"{metrics['mcc']:.4f}"),
        ("Brier score (lower is better)", f"{metrics['brier_score']:.4f}"),
    ]
    if "training_metrics" in report:
        rows.insert(0, ("Training accuracy (in-sample)", f"{report['training_metrics']['accuracy']:.2%}"))
        rows.insert(2, ("Train minus validation gap", f"{100 * (report['training_metrics']['accuracy'] - metrics['accuracy']):+.2f} pp"))
    parameters = report["best_parameters"]
    settings = ", ".join(f"{name.removeprefix('svc__')}={value}" for name, value in parameters.items())
    lines = [
        f"\n{task.upper()} SVM: VALIDATION RESULTS",
        f"Evaluation split: {len(report['holdout_train_ids']):,} training / {total:,} validation peptides",
        f"Result: {correct:,} / {total:,} correct; {fp + fn:,} mistakes",
        f"Positive class: {positive}; negative class: non-{positive}",
        "",
        *[f"  {name:<33} {value:>9}" for name, value in rows],
        "",
        f"  Correct positives (TP)             {tp:>9,}",
        f"  Correct negatives (TN)             {tn:>9,}",
        f"  False alarms (FP)                  {fp:>9,}",
        f"  Missed positives (FN)              {fn:>9,}",
        "",
        f"Decision threshold: {report['threshold']:.3f}",
        f"Selected SVM: {settings}",
        f"Search profile: {report.get('search_profile', 'baseline')}",
        f"Threshold selection: {report.get('threshold_selection', 'Supplied before evaluation')}",
        f"Saved model fitting: {report['final_fit']}",
        "These are held-out validation results, not the final competition score.",
    ]
    return "\n".join(lines)


def search_svm(features, labels, folds, args):
    """Select settings exclusively on training folds, retaining baseline candidates."""
    pipeline = make_pipeline(StandardScaler(), SVC(random_state=args.seed))
    common = {"svc__C": [0.1, 1.0, 10.0], "svc__class_weight": [None, "balanced"]}
    grid = [{**common, "svc__kernel": ["linear"]},
            {**common, "svc__kernel": ["rbf"], "svc__gamma": ["scale", 0.01]}]
    baseline = GridSearchCV(pipeline, grid, scoring=args.scoring, cv=folds,
                            n_jobs=args.jobs, error_score="raise")
    print(f"Searching baseline SVM settings on {len(folds)} training folds...", flush=True)
    baseline.fit(features, labels)
    if getattr(args, "search_profile", "baseline") == "baseline":
        return baseline, {"baseline_cv_score": float(baseline.best_score_)}
    iterations = getattr(args, "iterations", 64)
    if iterations < 1:
        raise ValueError("Search iterations must be positive.")
    selectors = ["passthrough"]
    # Avoid selecting zero features on small feature tables.
    if features.shape[1] >= 4:
        selectors.extend([NonemptySelectPercentile(f_classif, percentile=50),
                          NonemptySelectPercentile(f_classif, percentile=75)])
    tuned_pipeline = Pipeline([("variance", VarianceThreshold()),
                               ("scaler", StandardScaler()), ("select", "passthrough"),
                               ("svc", SVC(cache_size=256, random_state=args.seed))])
    shared = {"scaler": [StandardScaler(), RobustScaler()], "select": selectors,
              "svc__C": loguniform(1e-2, 1e3), "svc__class_weight": [None, "balanced"]}
    distributions = [
        {**shared, "svc__kernel": ["linear"]},
        {**shared, "svc__kernel": ["rbf"], "svc__gamma": ["scale"]},
        {**shared, "svc__kernel": ["rbf"], "svc__gamma": loguniform(1e-5, 1.0)},
    ]
    expanded = RandomizedSearchCV(tuned_pipeline, distributions, n_iter=iterations,
                                  scoring=args.scoring, cv=folds, n_jobs=args.jobs,
                                  random_state=args.seed, error_score="raise")
    print(f"Searching {iterations} wider settings (scaling, feature selection, C and gamma)...", flush=True)
    expanded.fit(features, labels)
    # A wider search is not assumed to beat the original on training CV.
    selected = expanded if expanded.best_score_ > baseline.best_score_ else baseline
    return selected, {"baseline_cv_score": float(baseline.best_score_),
                      "expanded_cv_score": float(expanded.best_score_),
                      "expanded_candidates": iterations,
                      "selected_search": "expanded" if selected is expanded else "baseline"}


def tune_probability_threshold(estimator, features, labels, groups, folds, seed):
    """Cross-fit calibration inside training only; never inspect the main validation set."""
    probabilities = np.full(len(labels), np.nan)
    for fold_number, (fit, valid) in enumerate(folds, start=1):
        print(f"Threshold cross-validation: fold {fold_number}/{len(folds)}", flush=True)
        inner = group_folds(features.iloc[fit], labels.iloc[fit], groups.iloc[fit], 3, seed)
        model = CalibratedClassifierCV(estimator=clone(estimator), cv=inner,
                                       method="sigmoid", ensemble=False)
        model.fit(features.iloc[fit], labels.iloc[fit])
        probabilities[valid] = positive_probability(model, features.iloc[valid])
    if not np.isfinite(probabilities).all():
        raise ValueError("Threshold cross-validation did not cover all training rows.")
    candidates = np.linspace(0.20, 0.80, 61)
    # On ties, prefer a threshold closer to 0.5 rather than an extreme cut-off.
    threshold = max(candidates, key=lambda t: (accuracy_score(labels, probabilities >= t), -abs(t - .5)))
    return float(threshold), {
        "method": "Training-only cross-fitted calibrated probabilities; threshold grid 0.20 to 0.80.",
        "training_oof_accuracy_at_0_5": float(accuracy_score(labels, probabilities >= .5)),
        "training_oof_accuracy_at_selected": float(accuracy_score(labels, probabilities >= threshold)),
        "note": "Training tuning estimates; hyperparameters were selected on this training pool. Main validation excluded."}


def train(args):
    threshold = validate_threshold(args.threshold)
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
    search, search_details = search_svm(x_train, y_train, folds, args)
    threshold_details = None
    if getattr(args, "tune_threshold", False):
        threshold, threshold_details = tune_probability_threshold(
            search.best_estimator_, x_train, y_train, groups.iloc[train_rows], folds, args.seed)

    # Explicit grouped out-of-fold calibration avoids SVC's hidden random CV.
    evaluated = CalibratedClassifierCV(
        estimator=clone(search.best_estimator_), method="sigmoid", cv=folds, ensemble=False)
    evaluated.fit(x_train, y_train)
    probabilities = positive_probability(evaluated, features.iloc[valid_rows])
    training_probabilities = positive_probability(evaluated, x_train)
    predictions = (probabilities >= threshold).astype(int)
    truth = labels.iloc[valid_rows]
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
    report = {
        "task": args.task, "sklearn_version": sklearn.__version__,
        "selection_metric": args.scoring,
        "best_parameters": {k: v if isinstance(v, (str, int, float, bool, type(None))) else str(v)
                            for k, v in search.best_params_.items()},
        "search_profile": getattr(args, "search_profile", "baseline"),
        "search_details": search_details,
        "best_inner_cv_score": float(search.best_score_),
        "training_metrics": {
            "accuracy": float(accuracy_score(y_train, training_probabilities >= threshold)),
            "note": "In-sample diagnostic for the evaluation model; not an estimate of generalization."},
        "feature_count": len(features.columns),
        "holdout_metrics": {
            "accuracy": float(accuracy_score(truth, predictions)),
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
        "threshold": threshold,
        "threshold_selection": ("Selected using training-only cross-validation."
                                if threshold_details else "Supplied before evaluation; not tuned on this holdout."),
        "threshold_details": threshold_details,
        "final_fit": ("Selected settings refitted on all known-label rows after evaluation."
                      if getattr(args, "refit_all", True)
                      else "Training split only; validation rows excluded from saved model."),
        "schema": schema, "seed": args.seed,
        "training_csv_sha256": hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
    }
    final_model = evaluated
    if getattr(args, "refit_all", True):
        final_folds = group_folds(features, labels, groups, args.cv_folds, args.seed)
        final_model = CalibratedClassifierCV(
            estimator=clone(search.best_estimator_), method="sigmoid", cv=final_folds, ensemble=False)
        final_model.fit(features, labels)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "schema": schema, "task": args.task,
                 "threshold": threshold,
                 "sklearn_version": sklearn.__version__, "metadata_columns": metadata},
                output / f"{args.task}_svm.joblib")
    (output / f"{args.task}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame(search.cv_results_).to_csv(output / f"{args.task}_cv_search.csv", index=False)
    readable = format_validation_report(report)
    (output / f"{args.task}_report.txt").write_text(readable + "\n")
    pd.DataFrame({args.id_column: frame.iloc[valid_rows][args.id_column].to_numpy(),
                  "label": truth.to_numpy(), "probability": probabilities,
                  "prediction": predictions}).to_csv(output / f"{args.task}_validation.csv", index=False)
    print(readable)
    print(f"Reports and model saved in: {output.resolve()}\n", flush=True)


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


def build_submission(sequences, anticancer, hemolytic, anticancer_threshold, hemolytic_threshold):
    """Keep sequence strings unchanged and map the four binary outcomes exactly."""
    if sequences.empty or sequences.isna().any():
        raise ValueError("Submission needs nonempty sequences.")
    if not sequences.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+").all():
        raise ValueError("Sequences must use uppercase standard amino acids, unchanged from input.")
    scores = [np.asarray(p, dtype=float) for p in (anticancer, hemolytic)]
    for score in scores:
        if score.shape != (len(sequences),) or not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
            raise ValueError("Each sequence requires one finite probability between 0 and 1 per task.")
    ac = (scores[0] >= validate_threshold(anticancer_threshold)).astype(int)
    he = (scores[1] >= validate_threshold(hemolytic_threshold)).astype(int)
    result = pd.DataFrame({
        "sequence": sequences.to_numpy(), "anticancer_probability": scores[0],
        "anticancer_prediction": ac, "hemolytic_probability": scores[1],
        "hemolytic_prediction": he,
        "verdict": [VERDICTS[(int(a), int(h))] for a, h in zip(ac, he)]})
    return result.loc[:, SUBMISSION_COLUMNS]


def submit(args):
    """Score both saved SVMs using Thomas's feature export and assemble one CSV."""
    started = perf_counter()
    raw = read_table(args.sequences, "id")
    if "sequence" not in raw:
        raise ValueError("Final input needs id and sequence columns.")
    exported = read_table(args.features, "id")
    if set(raw["id"]) != set(exported["id"]):
        raise ValueError("Feature export IDs must exactly cover the final input IDs.")
    # Use identifiers, never positional joins: exports may be sorted differently.
    exported = exported.set_index("id").loc[raw["id"]].reset_index()
    if "sequence" in exported and exported["sequence"].tolist() != raw["sequence"].tolist():
        raise ValueError("Feature export sequences disagree with original input IDs.")
    schema = read_schema(args.schema)
    probabilities, thresholds = {}, {}
    for task, path in (("anticancer", args.anticancer_model), ("hemolytic", args.hemolytic_model)):
        artifact = joblib.load(path)
        if artifact["task"] != task:
            raise ValueError(f"Wrong model supplied for {task}.")
        if artifact["schema"] != schema or artifact["sklearn_version"] != sklearn.__version__:
            raise ValueError("Model feature contract or scikit-learn version differs from this run.")
        features = feature_matrix(exported, schema, artifact["metadata_columns"] + ["id", "sequence"])
        probabilities[task] = positive_probability(artifact["model"], features)
        thresholds[task] = artifact.get("threshold", 0.5)
    result = build_submission(raw["sequence"], probabilities["anticancer"], probabilities["hemolytic"],
                              thresholds["anticancer"], thresholds["hemolytic"])
    if args.template:
        template_columns = list(pd.read_csv(args.template, nrows=0).columns)
        if template_columns != SUBMISSION_COLUMNS:
            raise ValueError("Template headers differ from the six-column challenge specification; resolve before submission.")
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    print(f"Wrote {len(result)} rows to {destination} in {perf_counter() - started:.2f}s (excludes feature extraction).")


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
    training.add_argument("--threshold", type=float, default=0.5,
                          help="Task-specific threshold chosen using training-only validation")
    training.add_argument("--jobs", type=int, default=1)
    training.add_argument("--scoring", choices=["accuracy", "balanced_accuracy", "roc_auc"],
                          default="accuracy")
    training.set_defaults(handler=train)
    prediction = commands.add_parser("predict")
    prediction.add_argument("--model", required=True)
    prediction.add_argument("--probability-column", required=True)
    prediction.add_argument("--output", required=True)
    prediction.set_defaults(handler=predict)
    submission = commands.add_parser("submit", help="Assemble the specified six-column CSV; no upload")
    submission.add_argument("--sequences", required=True, help="Original final_test_sequences.csv")
    submission.add_argument("--features", required=True, help="Thomas's export for every final sequence")
    submission.add_argument("--schema", required=True)
    submission.add_argument("--anticancer-model", required=True)
    submission.add_argument("--hemolytic-model", required=True)
    submission.add_argument("--template", help="Optional official CSV template for exact header verification")
    submission.add_argument("--output", required=True)
    submission.set_defaults(handler=submit)
    for command in (training, prediction):
        command.add_argument("--input", required=True)
        command.add_argument("--schema", required=True)
        command.add_argument("--id-column", required=True)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
