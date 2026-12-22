
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)
from sklearn.metrics import accuracy_score, confusion_matrix

from features import build_feature_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "splits"

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

thresholds = np.arange(0.30, 0.71, 0.05)


def tune_threshold(name, use_dipeptides, model):
    df = pd.read_csv(DATA_DIR / f"{name}_train.csv")

    X = build_feature_matrix(
        df["sequence"],
        use_dipeptides=use_dipeptides
    )
    y = df["label"]

    # Out-of-fold probability predictions
    probabilities = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    results = []

    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        accuracy = accuracy_score(y, predictions)

        results.append((float(threshold), accuracy))

    results.sort(key=lambda item: item[1], reverse=True)

    print(f"\n{name.upper()} THRESHOLD TUNING")
    print("-" * 40)

    for threshold, accuracy in sorted(results):
        print(
            f"Threshold: {threshold:.2f} | "
            f"Accuracy: {accuracy:.4f}"
        )

    # Prefer 0.50 when tied, otherwise nearest to 0.50
    best_threshold, best_accuracy = min(
        results,
        key=lambda item: (-item[1], abs(item[0] - 0.5))
    )

    best_predictions = (
        probabilities >= best_threshold
    ).astype(int)

    print("\nBEST THRESHOLD:", round(best_threshold, 2))
    print("BEST CV ACCURACY:", round(best_accuracy, 4))

    print("\nConfusion matrix:")
    print(confusion_matrix(y, best_predictions))

    return best_threshold


# Anticancer model: 23 features
anticancer_rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_split=5,
    min_samples_leaf=3,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

# Hemolytic model: 423 features
hemolytic_rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_split=2,
    min_samples_leaf=2,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

anticancer_threshold = tune_threshold(
    "anticancer",
    False,
    anticancer_rf
)

hemolytic_threshold = tune_threshold(
    "hemolytic",
    True,
    hemolytic_rf
)

print("\nFINAL THRESHOLDS")
print("Anticancer:", round(anticancer_threshold, 2))
print("Hemolytic:", round(hemolytic_threshold, 2))
