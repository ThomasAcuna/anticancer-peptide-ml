
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score

from features import build_feature_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "splits"

train_df = pd.read_csv(DATA_DIR / "anticancer_train.csv")

X_train = build_feature_matrix(
    train_df["sequence"],
    use_dipeptides=True
)
y_train = train_df["label"]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Test different numbers of selected features
for k in [30, 50, 100, 200, 423]:

    model = Pipeline([
        ("selection", SelectKBest(
            score_func=f_classif,
            k=k
        )),
        ("rf", RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=5,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ))
    ])

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy",
        n_jobs=1
    )

    print(
        f"Features: {k} | "
        f"CV accuracy: {scores.mean():.4f} "
        f"(+/- {scores.std():.4f})"
    )
