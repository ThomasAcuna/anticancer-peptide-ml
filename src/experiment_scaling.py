
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score

from features import build_feature_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "splits"

train_df = pd.read_csv(DATA_DIR / "anticancer_train.csv")

X = build_feature_matrix(
    train_df["sequence"],
    use_dipeptides=True
)

y = train_df["label"]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

for scaling in [False, True]:

    steps = []

    if scaling:
        steps.append(("scaler", StandardScaler()))

    steps.append((
        "rf",
        RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=5,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1
        )
    ))

    model = Pipeline(steps)

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="accuracy",
        n_jobs=1
    )

    print("\nScaling:", scaling)
    print("CV accuracy:", scores.mean())
    print("CV std:", scores.std())
