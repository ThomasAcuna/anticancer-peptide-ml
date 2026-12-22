
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

from features import build_feature_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "splits"

# Load training data only
train_df = pd.read_csv(
    DATA_DIR / "hemolytic_train.csv"
)

# Use our 423-feature configuration
X_train = build_feature_matrix(
    train_df["sequence"],
    use_dipeptides=True
)

y_train = train_df["label"]

# Parameter combinations to test
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [5, 8, 12],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [2, 3, 5]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

rf = RandomForestClassifier(
    max_features="sqrt",
    random_state=42,
    n_jobs=1
)

grid = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1,
    refit=True
)

print("Starting hemolytic Random Forest tuning...")

grid.fit(X_train, y_train)

print("\nBEST PARAMETERS:")
print(grid.best_params_)

print("\nBEST CV ACCURACY:")
print(grid.best_score_)

print("\nBASELINE CV ACCURACY:")
print(0.9413316841888271)


from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load validation data
val_df = pd.read_csv(
    DATA_DIR / "hemolytic_val.csv"
)

X_val = build_feature_matrix(
    val_df["sequence"],
    use_dipeptides=True
)

y_val = val_df["label"]

# GridSearchCV automatically refits the best model
best_model = grid.best_estimator_

train_predictions = best_model.predict(X_train)
val_predictions = best_model.predict(X_val)

print("\nTUNED RANDOM FOREST RESULTS")
print("-" * 35)

print(
    "Training accuracy:",
    accuracy_score(y_train, train_predictions)
)

print(
    "Validation accuracy:",
    accuracy_score(y_val, val_predictions)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, val_predictions))

print("\nClassification Report:")
print(classification_report(y_val, val_predictions))
