# Anticancer Peptide Classification

A machine learning project for classifying peptide sequences based on potential anticancer and hemolytic activity.

The project compares Random Forest and Support Vector Machine (SVM) classifiers through feature engineering, cross-validation, hyperparameter experimentation, and model evaluation.

The Random Forest experiments achieved 73.06% validation accuracy on anticancer classification and 95.16% on hemolytic classification.

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- SciPy
- Joblib
- Git and GitHub

## Datasets

| Dataset | Training samples | Validation samples |
|---|---:|---:|
| Anticancer | 771 | 193 |
| Hemolytic | 494 | 124 |

An 80/20 split was used for model training and validation.

## Validation Results

| Model | Anticancer | Hemolytic |
|---|---:|---:|
| Random Forest | **73.06%** | **95.16%** |
| Support Vector Machine | 68.91% | 94.35% |

Results are based on the project's held-out validation datasets and different evaluated feature configurations. They do not establish clinical efficacy or safety.

## Project Features

- Peptide sequence preprocessing and numerical feature extraction
- Random Forest and SVM classifiers
- Hyperparameter experimentation and cross-validation
- Classification reports and confusion matrices
- Model serialization and persistence
- Automated tests for the SVM workflow

## Evaluation and Testing

Saved SVM validation reports can be viewed without retraining the models:

```bash
python svm_implementation/run_svm.py results
```

Verify the integrity of the training and validation datasets:

```bash
python svm_implementation/run_svm.py check-data
```

Run the automated unit tests:

```bash
cd svm_implementation
python -m unittest discover -s tests -v
cd ..
```

The test suite covers data validation, feature consistency,
model persistence, input validation, and output formatting.

## Repository Structure

```text
src/          Random Forest and feature processing
svm_starter/  SVM implementation and tests
initial/      Original training datasets
splits/       Training and validation splits
models/       Model artifacts and evaluation results
```

## Installation

Tested with Python 3.14.5.

Create a virtual environment, activate it, and install the dependencies.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Contributors

- **Thomas Acuna** — Data preprocessing, feature extraction, Random Forest implementation, experimental evaluation, and prediction pipeline.
- **Luvuyo Mobwano** — SVM workflow contributions

Developed during a machine learning hackathon.