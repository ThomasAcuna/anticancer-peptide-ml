# Luvuyo's SVM starter

Independent starter for Hack2TheFuture 2026, updated against the supplied Biology
Track challenge description and event slides. The upstream repository returns
404 for the connected GitHub account. These files have NOT been integrated with,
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

The official primary score is the mean of anticancer accuracy and hemolytic
accuracy. The stated ranking then uses total true positives, average AUC, and
average MCC. The brief also describes probability/selectivity tie-breaking without
a complete formula. Default search scoring is now **accuracy**;
`--scoring balanced_accuracy` and `--scoring roc_auc` remain available for experiments.
The report includes held-out accuracy, balanced accuracy, positive/negative recall,
MCC, ROC AUC, Brier score and a confusion matrix.

Each task has its own `--threshold` (default 0.5), saved in its model bundle.
This starter does not automatically optimize thresholds. Choose any nondefault
threshold using training-only validation before independent evaluation, never the
final test or repeated examination of the evaluation holdout. Grid search uses the
SVM class decision for accuracy selection; report/submission binary predictions
use the calibrated probability and saved threshold. These are different selection
and decision stages, so compare the final held-out report before selecting a run.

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

The `predict` outputs above remain intermediate per-task files. To produce the
challenge's specified final format, run both saved SVMs together:

```bash
python svm_workflow.py submit \
  --sequences ../final_test_sequences.csv \
  --features final_features.csv --schema feature_schema.json \
  --anticancer-model artifacts/anticancer_svm.joblib \
  --hemolytic-model artifacts/hemolytic_svm.joblib \
  --template ../submission_template.csv \
  --output submission.csv
```

`final_features.csv` must first be exported by Thomas's extractor, retaining the
original `id` for every row. Feature rows are aligned by ID, so different export
ordering is safe; missing/extra IDs fail. The raw final input has `id,sequence`.
Original sequence strings and row order are preserved, including repeated
sequences under distinct IDs. The optional `--template` verifies its header exactly.
The output contains these six columns, with no added ID or pandas index:

```text
sequence,anticancer_probability,anticancer_prediction,hemolytic_probability,hemolytic_prediction,verdict
```

Both probabilities are unrounded model outputs in [0,1]. Each prediction is 0/1
using its task's saved threshold (`probability >= threshold` means 1). The verdict
mapping is exactly:

| Anticancer | Hemolytic | Verdict |
| --- | --- | --- |
| 1 | 0 | Selective |
| 1 | 1 | Works but toxic |
| 0 | 1 | Toxic and doesn't work |
| 0 | 0 | Does nothing |

The command writes a local CSV and reports elapsed scoring time; it does not
upload or retrain. Time Thomas's extraction separately and rehearse the complete
sequence-to-submission workflow once integrated. If either selected team model is
Thomas's alternative classifier, adapt this runner to its saved model interface;
the current runner expects these SVM bundles.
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
They also cover exact submission columns, all four verdicts, saved per-task
thresholds, reordered feature exports and missing final IDs.
They establish code operation, not biological performance.

## Next integration steps

1. Inspect the authenticated upstream repository and its AGENTS.md instructions.
2. Reuse Thomas's actual export/interface and agree on shared split assignments.
3. Place these components in the existing structure on Luvuyo's SVM branch.
4. Train on real exports and compare both task accuracies, sensitivity and specificity.
5. Rehearse predictions on demo data before the final dataset release.

## Event constraints confirmed from the PDFs

- Train anticancer only on the supplied real anticancer dataset, and hemolytic
  only on its own supplied real dataset. A peptide appearing in both is expected.
- Demo data are random/fake: use them to test plumbing, never for model training.
  The unit tests' synthetic numerical fixtures are also tests only, not peptide data.
- Final input is `final_test_sequences.csv`, approximately 650 unlabeled rows,
  released 30 minutes before the 4:00 PM deadline. Score every row with both models.
- Submit one CSV per team through the supplied Google Form before 4:00 PM;
  only the last submission before the deadline counts. Do not retrain at release.
- External pretrained anticancer/hemolytic prediction APIs cannot be passed through
  as your own predictions. Use models trained on the supplied datasets.
- You must be able to explain your code; possible winners will be questioned.
  The event slides restrict AI to programming, while the track brief also describes
  learning/debugging support. Keep assistance within programming and explanation
  of this implementation, and ask a mentor about any rule ambiguity.
