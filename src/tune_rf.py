
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from features import build_feature_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "splits"

# Load training and validation sets
train_df = pd.read_csv(DATA_DIR / "anticancer_train.csv")
val_df = pd.read_csv(DATA_DIR / "anticancer_val.csv")

X_train = build_feature_matrix(train_df["sequence"])
y_train = train_df["label"]

X_val = build_feature_matrix(val_df["sequence"])
y_val = val_df["label"]

# Hyperparameter combinations
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [5, 8, 12],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [2, 3, 5]
}

rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

grid = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

print("Starting Random Forest tuning...")

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("\nBEST PARAMETERS:")
print(grid.best_params_)

print("\nCross-validation accuracy:", grid.best_score_)

print(
    "Training accuracy:",
    accuracy_score(y_train, best_model.predict(X_train))
)

print(
    "Validation accuracy:",
    accuracy_score(y_val, best_model.predict(X_val))
)
