from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score

from features import build_feature_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "splits"

train_df = pd.read_csv(DATA_DIR / "anticancer_train.csv")
val_df = pd.read_csv(DATA_DIR / "anticancer_val.csv")

y_train = train_df["label"]
y_val = val_df["label"]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


def run_experiment(name, use_dipeptides):
    # Extract features
    X_train = build_feature_matrix(
        train_df["sequence"],
        use_dipeptides=use_dipeptides
    )

    X_val = build_feature_matrix(
        val_df["sequence"],
        use_dipeptides=use_dipeptides
    )

    # Restricted Random Forest
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    )

    # Cross-validation on training data
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy",
        n_jobs=1
    )

    # Train and evaluate
    model.fit(X_train, y_train)

    train_acc = accuracy_score(
        y_train, model.predict(X_train)
    )

    val_acc = accuracy_score(
        y_val, model.predict(X_val)
    )

    print(f"\n{name}")
    print("-" * 35)
    print("Features:", X_train.shape[1])
    print("Cross-validation accuracy:", scores.mean())
    print("Training accuracy:", train_acc)
    print("Validation accuracy:", val_acc)


run_experiment("RF BASIC", False)
run_experiment("RF DIPEPTIDES", True)

