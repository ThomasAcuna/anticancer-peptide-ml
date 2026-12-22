"""Use the team's saved splits and shared feature function with the SVM workflow."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn

import svm_workflow as workflow
import peptide_features

TASKS = ("anticancer", "hemolytic")
ROOT = Path(__file__).resolve().parents[1]


def rooted(root, path):
    path = Path(path)
    return path if path.is_absolute() else root / path


def read_labeled(path):
    frame = pd.read_csv(path, dtype={"sequence": str}, keep_default_na=False, na_values=[""])
    if not {"sequence", "label"}.issubset(frame.columns) or frame.empty:
        raise ValueError(f"{path}: expected nonempty sequence,label CSV.")
    if frame[["sequence", "label"]].isna().any().any():
        raise ValueError(f"{path}: missing sequences or labels.")
    if not frame.sequence.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+").all():
        raise ValueError(f"{path}: sequences must be uppercase standard amino acids.")
    frame = frame[["sequence", "label"]].copy()
    frame["label"] = pd.to_numeric(frame.label, errors="raise")
    if set(frame.label.unique()) != {0, 1}:
        raise ValueError(f"{path}: both binary classes 0 and 1 are required.")
    frame["label"] = frame.label.astype(int)
    if frame.sequence.duplicated().any():
        raise ValueError(f"{path}: duplicate sequences need review with Thomas.")
    return frame


def load_shared_split(root, task, split_dir="data/splits"):
    split_root = rooted(root, split_dir)
    training = read_labeled(split_root / f"{task}_train.csv")
    validation = read_labeled(split_root / f"{task}_val.csv")
    if set(training.sequence) & set(validation.sequence):
        raise ValueError(f"{task}: the same sequence occurs in training and validation.")
    training["split"] = "train"
    validation["split"] = "validation"
    combined = pd.concat([training, validation], ignore_index=True)
    original_path = root / "data" / "initial" / f"{task}_train.csv"
    if original_path.exists():
        original = read_labeled(original_path)
        pairs = lambda f: Counter(zip(f.sequence, f.label))
        if pairs(original) != pairs(combined):
            raise ValueError(f"{task}: shared splits do not exactly cover data/initial/{task}_train.csv.")
    combined["id"] = [f"{task}_{hashlib.sha256(s.encode()).hexdigest()}" for s in combined.sequence]
    combined["sequence_group"] = combined.sequence
    return combined


def load_feature_function(root, module_name, function_name):
    path = root.joinpath(*module_name.split(".")).with_suffix(".py")
    if not path.is_file():
        raise ValueError(f"Shared module file not found: {path}")
    source = path.read_bytes()
    tree = ast.parse(source, filename=str(path))
    available = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    exported = set(available)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            exported.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Assign):
            exported.update(target.id for target in node.targets if isinstance(target, ast.Name))
    if function_name not in exported:
        raise ValueError(f"{path} does not define/export {function_name!r}. Functions found: {available}. "
                         "Set --feature-function to Thomas's actual function; splitting code is not an extractor.")
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module(module_name)
    finally:
        sys.path.pop(0)
    if Path(module.__file__).resolve() != path.resolve():
        raise ValueError("Python loaded a different shared module; restart the command in a fresh terminal process.")
    callback = getattr(module, function_name, None)
    if not callable(callback):
        raise ValueError(f"{function_name} is not callable.")
    digest = hashlib.sha256(source).hexdigest()
    return callback, digest


def extract(callback, sequences, mode):
    # Only sequences reach the extractor; labels and split assignments stay separate.
    values = sequences.reset_index(drop=True).copy()
    if mode == "matrix":
        features = callback(values)
    elif mode == "single":
        features = pd.DataFrame([callback(sequence) for sequence in values])
    elif mode == "dataframe":
        features = callback(pd.DataFrame({"sequence": values}))
    else:
        raise ValueError("Unknown feature mode.")
    if not isinstance(features, pd.DataFrame) or len(features) != len(values):
        raise ValueError("Extractor must return one DataFrame row per sequence in original input order.")
    if not features.index.equals(pd.RangeIndex(len(values))):
        raise ValueError("Extractor must preserve input order and return the default row index.")
    names = features.columns.tolist()
    reserved = {"id", "sequence", "label", "sequence_group", "split"}
    if (not names or len(names) != len(set(names)) or any(not isinstance(n, str) or not n for n in names)
            or set(names) & reserved):
        raise ValueError("Feature names must be unique strings and exclude metadata columns.")
    features = features.apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Extractor produced missing/infinite values; agree on handling with Thomas.")
    return features


def train_tasks(args):
    root = Path(args.root).resolve()
    tasks = TASKS if args.task == "both" else [args.task]
    frames = {task: load_shared_split(root, task, args.split_dir) for task in tasks}
    callback, digest = load_feature_function(root, args.feature_module, args.feature_function)
    out = rooted(root, args.output_dir)
    reports = []
    for task, frame in frames.items():
        started = perf_counter()
        features = extract(callback, frame.sequence, args.feature_mode)
        base_count = len(features.columns)
        if args.add_dipeptides:
            features = peptide_features.add_dipeptide_features(features, frame.sequence)
        schema = {"extractor_version": digest, "feature_columns": features.columns.tolist(),
                  "shared_function": {"module": args.feature_module, "function": args.feature_function,
                                      "mode": args.feature_mode,
                                      "augmentation": "dipeptide" if args.add_dipeptides else "none",
                                      "augmentation_hash": peptide_features.implementation_hash() if args.add_dipeptides else None}}
        task_dir = out / task
        task_dir.mkdir(parents=True, exist_ok=True)
        prepared_path, schema_path = task_dir / "features.csv", task_dir / "feature_schema.json"
        pd.concat([frame, features], axis=1).to_csv(prepared_path, index=False)
        schema_path.write_text(json.dumps(schema, indent=2) + "\n")
        print(f"{task}: {len(frame)} rows, {len(features.columns)} shared features; extraction {perf_counter() - started:.2f}s.")
        if args.add_dipeptides:
            print(f"Dipeptide experiment: {len(features.columns) - base_count} columns added to {base_count} base features.", flush=True)
        threshold = args.anticancer_threshold if task == "anticancer" else args.hemolytic_threshold
        workflow.train(argparse.Namespace(
            task=task, input=prepared_path, schema=schema_path, id_column="id", label_column="label",
            group_column="sequence_group", split_column="split", holdout_folds=5, cv_folds=args.cv_folds,
            seed=42, jobs=args.jobs, scoring="accuracy", threshold=threshold, refit_all=args.refit_all,
            search_profile=args.search_profile, iterations=args.iterations, tune_threshold=args.tune_threshold,
            output_dir=task_dir))
        report_path = task_dir / f"{task}_report.json"
        report = json.loads(report_path.read_text())
        report["shared_split_files"] = {
            name: hashlib.sha256(rooted(root, args.split_dir).joinpath(f"{task}_{name}.csv").read_bytes()).hexdigest()
            for name in ("train", "val")}
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        reports.append(report)
    print_comparison(reports)


def print_comparison(reports):
    if len(reports) < 2:
        return
    rows = []
    for report in reports:
        metrics = report["holdout_metrics"]
        (tn, fp), (fn, tp) = metrics["confusion_matrix_order_0_1"]
        rows.append({"Classifier": report["task"].capitalize(), "Correct": f"{tn + tp}/{tn + fp + fn + tp}",
                     "Accuracy": f"{metrics['accuracy']:.2%}", "Sensitivity": f"{metrics['positive_recall']:.2%}",
                     "Specificity": f"{metrics['negative_recall']:.2%}",
                     "AUC": f"{metrics['roc_auc']:.4f}", "MCC": f"{metrics['mcc']:.4f}"})
    print("\nSVM VALIDATION COMPARISON")
    print(pd.DataFrame(rows).to_string(index=False))
    mean = lambda key: sum(report["holdout_metrics"][key] for report in reports) / len(reports)
    print(f"\nMean validation accuracy: {mean('accuracy'):.2%}")
    print(f"Mean validation AUC:      {mean('roc_auc'):.4f}")
    print(f"Mean validation MCC:      {mean('mcc'):.4f}")
    print("The mean gives each classifier equal weight. These are validation estimates.\n")


def show_results(args):
    root = Path(args.root).resolve()
    tasks = TASKS if args.task == "both" else [args.task]
    model_dir = rooted(root, args.model_dir)
    reports = []
    for task in tasks:
        path = model_dir / task / f"{task}_report.json"
        if not path.is_file():
            print(f"\nNo saved {task} report found at {path}.")
            print(f"Train this task with: python svm_implementation/run_svm.py train --task {task}")
            continue
        report = json.loads(path.read_text())
        if report["task"] != task:
            raise ValueError(f"{path} contains a different task's report.")
        print(workflow.format_validation_report(report))
        print(f"Source: {path.resolve()}\n")
        reports.append(report)
    if not reports:
        raise SystemExit("No saved validation reports were available; no training was performed.")
    print_comparison(reports)


def predict_sequences(args):
    started = perf_counter()
    root = Path(args.root).resolve()
    raw = workflow.read_table(rooted(root, args.input), "id")
    if "sequence" not in raw or raw.sequence.isna().any() or not raw.sequence.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+").all():
        raise ValueError("Input must have id and unchanged uppercase standard sequence columns.")
    out = rooted(root, args.model_dir)
    scores, thresholds = {}, {}
    feature_cache = {}
    for task in TASKS:
        artifact = joblib.load(out / task / f"{task}_svm.joblib")
        if artifact["task"] != task or artifact["sklearn_version"] != sklearn.__version__:
            raise ValueError("Model task/environment mismatch.")
        schema = artifact["schema"]
        contract = schema.get("shared_function")
        if contract is None:
            raise ValueError("Models must first be trained with run_svm.py to record the shared extractor.")
        key = (contract["module"], contract["function"], contract["mode"], schema["extractor_version"],
               contract.get("augmentation", "none"), contract.get("augmentation_hash"))
        if key not in feature_cache:
            callback, digest = load_feature_function(root, key[0], key[1])
            if digest != key[3]:
                raise ValueError("Shared extractor source changed since training; restore the trained version or retrain.")
            features = extract(callback, raw.sequence, key[2])
            if key[4] == "dipeptide":
                if key[5] != peptide_features.implementation_hash():
                    raise ValueError("Dipeptide implementation changed since training; restore it or retrain.")
                features = peptide_features.add_dipeptide_features(features, raw.sequence)
            elif key[4] != "none":
                raise ValueError("Unknown saved feature augmentation.")
            feature_cache[key] = features
        features = feature_cache[key]
        if set(features.columns) != set(schema["feature_columns"]):
            raise ValueError("Extracted columns differ from training.")
        scores[task] = workflow.positive_probability(artifact["model"], features.loc[:, schema["feature_columns"]])
        thresholds[task] = artifact["threshold"]
    result = workflow.build_submission(raw.sequence, scores["anticancer"], scores["hemolytic"],
                                       thresholds["anticancer"], thresholds["hemolytic"])
    if args.template and list(pd.read_csv(rooted(root, args.template), nrows=0)) != workflow.SUBMISSION_COLUMNS:
        raise ValueError("Submission template header differs from the expected six columns.")
    destination = rooted(root, args.output)
    if destination.resolve() == rooted(root, args.input).resolve():
        raise ValueError("Submission must not overwrite the input sequences.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    print(f"Wrote {len(result)} rows in {perf_counter() - started:.2f}s, including extraction. No retraining or upload.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT), help="Project root; defaults to parent of svm_implementation")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check-data", help="Validate real shared splits without importing features or training")
    check.add_argument("--split-dir", default="data/splits")
    fit = sub.add_parser("train")
    fit.add_argument("--split-dir", default="data/splits")
    fit.add_argument("--task", choices=["both", *TASKS], default="both")
    fit.add_argument("--feature-module", default="src.features")
    fit.add_argument("--feature-function", default="build_feature_matrix")
    fit.add_argument("--feature-mode", choices=["matrix", "single", "dataframe"], default="matrix")
    fit.add_argument("--output-dir", default="models/svm")
    fit.add_argument("--cv-folds", type=int, default=3)
    fit.add_argument("--jobs", type=int, default=1)
    fit.add_argument("--anticancer-threshold", type=float, default=0.5)
    fit.add_argument("--hemolytic-threshold", type=float, default=0.5)
    fit.add_argument("--refit-all", action="store_true", help="For final fitting only, include validation after evaluation")
    fit.add_argument("--search-profile", choices=["baseline", "tuned"], default="baseline")
    fit.add_argument("--iterations", type=int, default=64, help="Randomized candidates in the tuned profile")
    fit.add_argument("--tune-threshold", action="store_true", help="Select threshold using training-only cross-validation")
    fit.add_argument("--add-dipeptides", action="store_true", help="Experiment: append a shared 400-pair frequency block")
    prediction = sub.add_parser("predict")
    prediction.add_argument("--input", required=True)
    prediction.add_argument("--model-dir", default="models/svm")
    prediction.add_argument("--output", default="submission_svm.csv")
    prediction.add_argument("--template")
    results = sub.add_parser("results", help="Display saved validation results without training")
    results.add_argument("--task", choices=["both", *TASKS], default="both")
    results.add_argument("--model-dir", default="models/svm")
    args = parser.parse_args()
    if args.command == "check-data":
        for task in TASKS:
            frame = load_shared_split(Path(args.root).resolve(), task, args.split_dir)
            print(f"{task}: {frame.split.eq('train').sum()} training, {frame.split.eq('validation').sum()} validation; "
                  f"label counts {frame.label.value_counts().sort_index().to_dict()}; no exact sequence overlap.")
    elif args.command == "train":
        train_tasks(args)
    elif args.command == "results":
        show_results(args)
    else:
        predict_sequences(args)


if __name__ == "__main__":
    main()
