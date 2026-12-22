
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from features import build_feature_matrix

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "splits"

# Load hemolytic datasets
train_df = pd.read_csv(DATA_DIR / "hemolytic_train.csv")
val_df = pd.read_csv(DATA_DIR / "hemolytic_val.csv")

y_train = train_df["label"]
y_val = val_df["label"]

# Cross-validation configuration
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

for use_dipeptides in [False, True]:

    # Extract features
    X_train = build_feature_matrix(
        train_df["sequence"],
        use_dipeptides=use_dipeptides
    )

    X_val = build_feature_matrix(
        val_df["sequence"],
        use_dipeptides=use_dipeptides
    )

    # Random Forest (restricted to reduce overfitting)
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    )

    # Cross-validation on training set only
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy",
        n_jobs=1
    )

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    print("\n" + "=" * 45)
    print("HEMOLYTIC RANDOM FOREST")
    print("Dipeptides:", use_dipeptides)
    print("=" * 45)

    print("Features:", X_train.shape[1])
    print("CV accuracy:", scores.mean())
    print("CV standard deviation:", scores.std())

    print("Training accuracy:",
          accuracy_score(y_train, train_pred))

    print("Validation accuracy:",
          accuracy_score(y_val, val_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, val_pred))

    print("\nClassification Report:")
    print(classification_report(y_val, val_pred))
