# Luvuyo's SVM starter

Independent starter for Hack2TheFuture 2026. The upstream repository could not be
read without GitHub authentication. These files have NOT been integrated with,
committed to, or pushed to ThomasAcuna/anticancer-peptide-ml.

## Integration boundary

This component consumes **numerical features exported by Thomas's shared feature
extractor**. It does not extract or clean sequences and does not create substitute
biological features. No real peptide model has been trained here.

Thomas must supply an ordered feature schema and extractor version/commit. Example
shape (replace the illustrative feature names with his exact names):

```json
{
  "extractor_version": "THOMAS-EXTRACTOR-COMMIT-OR-VERSION",
  "feature_columns": ["feature_a", "feature_b"]
}
```

Save the real contract as `feature_schema.json`. The same contract is required at
prediction time. Column names are explicitly selected and ordered; neither IDs nor
labels are inferred as features. This check does not prove identical feature
semantics: both branches must use the same shared extractor source/configuration
and compare an example export numerically. If the extractor learns anything from
data, that learned transform must instead be fitted inside the CV pipeline; do
not export features fitted on all rows before splitting.

## Training input

Use CSV containing the explicitly named ID, label, group and feature columns.
Labels must be 0/1; missing task labels are excluded, not turned into negatives.
Train each task separately, using its own known-label examples.

The group column must identify the same normalized sequence, or preferably a
sequence-similarity cluster, across related rows. **An arbitrary row ID does not
prevent sequence leakage.** Groups are kept together in holdout, tuning and
probability-calibration splits. Enough groups from both classes must be available
for every requested fold. Missing/infinite features fail explicitly; resolve their
handling in the shared feature contract.

Agree on a shared split with Thomas. With `--split-column split`, each known-label
row must have `train` or `validation` in the `split` column. Without this option,
the first fold of a seeded five-fold StratifiedGroupKFold is held out. The report
saves the IDs so Thomas can reproduce the same split. Sharing a seed alone does
not guarantee identical splits across differently ordered datasets.

```bash
python svm_workflow.py train \
  --task anticancer \
  --input anticancer_features.csv \
  --schema feature_schema.json \
  --id-column id --label-column label --group-column sequence_group \
  --split-column split \
  --output-dir artifacts
```

Repeat with `--task hemolytic` and its feature/label file. Actual dataset column
names remain to be confirmed from the repository. Use `--help` for options.

The pipeline standardizes features within each fold and searches linear/RBF SVMs,
C values and class weights. Grouped out-of-fold sigmoid calibration supplies
positive-class probabilities. Explicit calibration keeps scaling inside each fold
and avoids SVC's internal ungrouped probability estimation.

Balanced accuracy is a provisional selection metric; `--scoring roc_auc` is also
available. Confirm the official competition metric before final model selection.
The report includes held-out balanced accuracy, positive/negative recall, MCC,
ROC AUC, Brier score and a confusion matrix. Predictions use a fixed probability
threshold of 0.5 for these classification metrics; probability outputs are retained.

For each task, training writes a `.joblib` bundle, JSON report and validation CSV.
After evaluation, the selected configuration is refitted on all supplied
known-label rows for final prediction. The report's holdout metrics describe the
earlier evaluation model, not the final full-data fit; inner-CV selection scores
are not an independent estimate. Keep the holdout results for reporting, and do
not repeatedly tune choices against them.

## Prediction without retraining

```bash
python svm_workflow.py predict \
  --input final_features.csv --schema feature_schema.json \
  --id-column id --model artifacts/anticancer_svm.joblib \
  --probability-column anticancer_probability \
  --output predictions/anticancer.csv
```

Repeat with the hemolytic model. Each output preserves input IDs (including leading
zeros) and row order. Feature columns may be arranged differently in the CSV;
the saved schema controls model order. The manifest itself must match training.

These are **intermediate per-task prediction files**, not a claim about the
competition's official CSV format. Once the sample submission is available,
integrate the two outputs by ID into its exact schema and check full ID coverage.
The script rejects duplicate IDs, missing/nonfinite features, incompatible feature
contracts and scikit-learn version mismatches. Load only trusted team model files,
since joblib deserialization executes Python objects.

## Local checks

Dependencies: numpy, pandas, scikit-learn and joblib. Use the repository's existing
environment/requirements when integrated. Tested with scikit-learn 1.8.0 and
pandas 2.2.3; the standalone requirements snapshot records the tested dependencies.

```bash
python -m unittest discover -s tests -v
```

Tests use temporary synthetic numerical data only. They exercise both task paths,
group separation, missing labels, feature order, malformed inputs, persistence,
prediction in fresh Python processes, ID preservation and schema mismatch rejection.
They establish code operation, not biological performance.

## Next integration steps

1. Inspect the authenticated upstream repository and its AGENTS.md instructions.
2. Reuse Thomas's actual export/interface and agree on shared split assignments.
3. Place these components in the existing structure on Luvuyo's SVM branch.
4. Train on real exports, compare metrics and confirm official output columns.
5. Rehearse predictions on demo data before the final dataset release.
