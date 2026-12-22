
from pathlib import Path
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from features import build_feature_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "initial"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)


def save_rf(name, use_dipeptides, parameters):
    # Load training data
    df = pd.read_csv(DATA_DIR / f"{name}_train.csv")

    # Extract features
    X = build_feature_matrix(
        df["sequence"],
        use_dipeptides=use_dipeptides
    )
    y = df["label"]

    # Train Random Forest
    model = RandomForestClassifier(
        **parameters,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y)

    # Save model and configuration together
    bundle = {
        "model": model,
        "use_dipeptides": use_dipeptides,
        "threshold": 0.50,
        "feature_columns": X.columns.tolist()
    }

    output = MODEL_DIR / f"{name}_rf.joblib"
    joblib.dump(bundle, output)

    print(f"Saved: {output}")
    print(f"Features: {X.shape[1]}")


# Anticancer: 23 features
save_rf(
    "anticancer",
    use_dipeptides=False,
    parameters={
        "n_estimators": 200,
        "max_depth": 8,
        "min_samples_split": 5,
        "min_samples_leaf": 3,
        "max_features": "sqrt"
    }
)

# Hemolytic: 423 features
save_rf(
    "hemolytic",
    use_dipeptides=True,
    parameters={
        "n_estimators": 100,
        "max_depth": 12,
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "max_features": "sqrt"
    }
)
