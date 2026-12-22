
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from features import build_feature_matrix

# Project directories
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "splits"

# 1. Load training and validation data
train_df = pd.read_csv(DATA_DIR / "anticancer_train.csv")
val_df = pd.read_csv(DATA_DIR / "anticancer_val.csv")

# 2. Extract numerical features
X_train = build_feature_matrix(train_df["sequence"])
X_val = build_feature_matrix(val_df["sequence"])

# 3. Extract labels
y_train = train_df["label"]
y_val = val_df["label"]

# 4. Create Random Forest classifier

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_split=5,
    min_samples_leaf=3,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)


# 5. Train the model
model.fit(X_train, y_train)

# 6. Predict on validation data
y_pred = model.predict(X_val)

# 7. Evaluate performance
print("\nANTICANCER RANDOM FOREST RESULTS")
print("--------------------------------")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

print("\nTraining accuracy:",
      accuracy_score(y_train, model.predict(X_train)))

print("Validation accuracy:",
      accuracy_score(y_val, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

print("\nClassification Report:")
print(classification_report(y_val, y_pred))
