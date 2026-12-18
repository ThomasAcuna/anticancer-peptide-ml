# Luvuyo's SVM starter

## Apply the organizer's dipeptide hint

The runner now has an explicit optional feature experiment:

```bash
python svm_starter/run_svm.py train \
  --task anticancer \
  --add-dipeptides \
  --search-profile tuned \
  --iterations 64 --cv-folds 5 --tune-threshold --jobs 2 \
  --output-dir models/svm_dipeptides

python svm_starter/run_svm.py results \
  --task anticancer --model-dir models/svm_dipeptides
```

Copy the new `peptide_features.py` together with the updated runner and workflow.
`--add-dipeptides` preserves Thomas's feature columns and adds 400 adjacent-pair
frequencies. Pairs overlap: `KKK` has two `KK` pairs. Counts are divided by
`length - 1`; one-residue sequences receive zeros. The block is deterministic,
does not use labels and is available for Thomas to import too. Coordinate this
optional augmentation when comparing models that should use the same features.
The default continues to use only his original extractor. A complete existing
400-column `dpc_`, `dipeptide_` or `svm_dpc_` block is reused instead of adding
the same type of descriptor again.

The saved model schema records this feature option and the implementation hash.
Final prediction automatically recreates the option, with no prediction-time
flag required. Both raw extraction and this augmentation are checked for source
changes. In tuned candidates, constant features are removed inside each training
fold before scaling and feature selection. The selector always retains at least
one variable descriptor. The original baseline candidate grid remains available.

Reports now show in-sample training accuracy and the training-minus-validation
gap. This diagnoses possible overfitting; training accuracy itself is not the
score to maximize. Hyperparameters, scalers, selectors and the two task thresholds
are still chosen using training rows only. All evaluation-model accuracy numbers
use the same evaluation model before any optional full-data refit.

The included `dipeptide_probe_results.json` records a controlled check on the
supplied anticancer data using the organizer's **manual feature example**, not
Thomas's unseen extractor. The same seeded 771/193 stratified split was used.
Manual features: 70.47% validation accuracy, 73.80% training CV accuracy.
Manual plus dipeptides: 72.02% validation accuracy, 73.28% training CV accuracy.
Three more validation predictions were correct, but training CV did not improve;
this does not establish a dependable generalization gain or a 98% result.
The feature representations were predeclared, settings selected using three-fold
training CV, calibration fitted on training only, and threshold fixed at 0.5.
No automatic switch to other model families was added to your SVM branch.

## Controlled accuracy experiment: start with anticancer

Keep the baseline under `models/svm/` and write the new experiment separately.
From the repository root, with the existing virtual environment active:

```bash
python svm_starter/run_svm.py train \
  --task anticancer \
  --search-profile tuned \
  --iterations 64 \
  --cv-folds 5 \
  --tune-threshold \
  --jobs 2 \
  --output-dir models/svm_tuned

python svm_starter/run_svm.py results \
  --task anticancer --model-dir models/svm_tuned
```

The experiment retains the original baseline grid and compares it with a seeded
randomized search over linear/RBF kernels, C from 0.01 to 1000, numeric RBF gamma
from 0.00001 to 1 (plus the `scale` option), balanced/unweighted classes,
StandardScaler/RobustScaler, and all/top 50%/top 75% of extracted features. Feature
selection is enabled only for tables with at least four features. Scalers and
selectors are fitted inside each training fold. The original grid is retained if
the randomized search does not beat it on the same training CV folds. There are
18 baseline configurations plus the requested randomized candidates, each fitted
once per CV fold; runtime depends on the feature table and computer.

Thomas's raw feature extractor is unchanged. Each task still uses its own saved
split, and validation labels are excluded from hyperparameter, preprocessing and
threshold selection. For the selected settings, probability thresholds from 0.20
to 0.80 are compared using cross-fitted predictions of training rows. Within each
threshold fold, the probability calibrator is itself fitted with three grouped
inner folds. Ties prefer a threshold closer to 0.5. These threshold-tuning scores
are training estimates (hyperparameters were selected on the same training pool),
not independent generalization scores. The unchanged main validation split is
scored after these choices are fixed.

The JSON report records baseline/expanded CV scores and threshold details; a
`<task>_cv_search.csv` records the winning search object's candidate scores.
If baseline wins, that CSV contains baseline candidates; the expanded best score
remains recorded in JSON. Do not interpret the highest search score as the final
validation accuracy, and do not keep modifying the pipeline against validation
mistakes until a target percentage appears. Repeated inspection makes that
validation score increasingly optimistic; the hidden final test is still unseen.

This is an experiment toward better accuracy, not a guarantee of 98%. On 193
anticancer validation examples, at least 190 correct are needed to exceed 98%.
If the representation is inadequate, changing hyperparameters may not suffice;
coordinate any feature changes with Thomas to retain the same shared extractor.

To experiment with hemolysis, repeat with `--task hemolytic`. Predict using both
tuned models with `predict --model-dir models/svm_tuned`; this requires both task
artifacts in that directory. Keep your baseline models while evaluating this run.

## Read saved results clearly, without retraining

From the repository root:

```bash
python svm_starter/run_svm.py results --task anticancer
python svm_starter/run_svm.py results --task hemolytic
python svm_starter/run_svm.py results
```

These commands read the existing JSON reports, including reports saved by older
starter versions. They do not import the feature extractor, train models, or
change report/model files. Each report labels the task, evaluation sample counts,
correct predictions, sensitivity/specificity, AUC/MCC/Brier score, false alarms,
missed positives, decision threshold and SVM settings. Percentages use two decimal
places; AUC/MCC/Brier scores use four. When both reports are available, a comparison
and equally weighted mean validation accuracy are printed. This is a validation
estimate, not a final-test score. A missing report is reported explicitly.

Future training prints the same readable report and also saves it as
`models/svm/<task>/<task>_report.txt`. The original full JSON and per-peptide
validation CSV remain available. To train only the anticancer model:

```bash
python svm_starter/run_svm.py train --task anticancer
```

Use this only when training is needed; reading existing results requires no rerun.

## Start here: shared project runner

The new `run_svm.py` connects the workflow to the existing project layout without
editing any of Thomas's files. Keep this folder **inside** the cloned repository.
From the repository root, run:

```bash
source .venv/bin/activate
cd svm_starter
python -m unittest discover -s tests -v
cd ..
python svm_starter/run_svm.py check-data
```

The suite now has 13 tests. `check-data` reads `splits/anticancer_train.csv`,
`splits/anticancer_val.csv`, and the corresponding hemolytic files. It preserves
their row assignments, rejects exact-sequence overlap and duplicate/malformed
rows, and checks exact coverage against `initial/` when available. It performs no
feature extraction, splitting or training. Data preparation in `src/preprocessing.py`
is not called; its single shared manifest/output filenames therefore cannot
overwrite either task's data through this runner.

Train both tasks using Thomas's actual function:

```bash
python svm_starter/run_svm.py train
```

Default interface: `src.features.build_feature_matrix(sequences)` returning a
pandas DataFrame with the original row order and default index. That interface
is a configurable integration contract, **not a claim that the unseen extractor
already defines it**. If Thomas provides `extract_features(sequence)` returning a
feature dictionary instead, use:

```bash
python svm_starter/run_svm.py train \
  --feature-function extract_features --feature-mode single
```

Use `--feature-mode dataframe` if his batch function accepts a DataFrame containing
`sequence`. Use `--feature-module` if his module lives somewhere other than
`src.features`. No fallback feature formulas are included. If the file contains
only splitting code, the runner stops before importing/executing it and names
the missing feature function. The extractor must compute independent per-sequence
features; data-fitted transformations belong inside the training pipeline.

Both branch implementations must use the same shared function, source version,
configuration and dependency versions. A source hash and exact feature columns
are saved per task. Hash checking covers the selected module file, not any
helper modules or externally changed descriptor libraries; retain the same
shared code and Python environment for the final run.

Results are stored separately under `models/svm/anticancer/` and
`models/svm/hemolytic/`. Default training keeps validation out of the saved model,
so you can compare the reported holdout results with Thomas. Each report records
the actual split file hashes. Search/calibration use only training rows. Add
`--task anticancer` or `--task hemolytic` to run one task. After settings have been
selected, `train --refit-all` evaluates then refits the selected settings on both
splits for the final model. It must not be used to claim new validation scores
for that full-data model. Thresholds stay at 0.5 unless explicitly supplied per
task before evaluation.

Once both models are saved, generate the final CSV from raw sequences in one call:

```bash
python svm_starter/run_svm.py predict \
  --input final_test_sequences.csv \
  --template submission_template.csv \
  --output submission_svm.csv
```

This loads the saved extractor identity and models, builds features, writes the
six required columns, and times the whole run without retraining or uploading.
It caches a shared extraction across the two models where compatible. It preserves
original sequences and final row order, and rejects an extractor source change
instead of silently using different features. Use only trusted team source/model
files. The two SVM artifacts have their own saved thresholds.

The original export-based commands remain below for advanced/manual use. Unlike
the new project runner's default, their legacy training function refits on all
known-label rows after evaluation.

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
