
from pathlib import Path
import sys
import joblib
import pandas as pd

from features import build_feature_matrix

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

COLUMNS = [
    "sequence",
    "anticancer_probability",
    "anticancer_prediction",
    "hemolytic_probability",
    "hemolytic_prediction",
    "verdict"
]


def predict_with_model(sequences, model_path):
    bundle = joblib.load(model_path)

    X = build_feature_matrix(
        sequences,
        use_dipeptides=bundle["use_dipeptides"]
    )

    X = X[bundle["feature_columns"]]

    model = bundle["model"]
    threshold = bundle["threshold"]

    positive_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(X)[:, positive_index]
    predictions = (probabilities >= threshold).astype(int)

    return probabilities, predictions


def get_verdict(anticancer, hemolytic):
    if anticancer == 1 and hemolytic == 0:
        return "Selective"
    if anticancer == 1 and hemolytic == 1:
        return "Works but toxic"
    if anticancer == 0 and hemolytic == 1:
        return "Toxic and doesn't work"
    return "Does nothing"


def generate_submission(input_path, output_path):
    df = pd.read_csv(input_path)

    if "sequence" not in df.columns:
        raise ValueError("Input CSV must contain 'sequence'.")

    if df.empty:
        raise ValueError("Input CSV has no peptides.")

    sequences = df["sequence"]

    anticancer_prob, anticancer_pred = predict_with_model(
        sequences,
        MODEL_DIR / "anticancer_rf.joblib"
    )

    hemolytic_prob, hemolytic_pred = predict_with_model(
        sequences,
        MODEL_DIR / "hemolytic_rf.joblib"
    )

    submission = pd.DataFrame({
        "sequence": sequences,
        "anticancer_probability": anticancer_prob,
        "anticancer_prediction": anticancer_pred,
        "hemolytic_probability": hemolytic_prob,
        "hemolytic_prediction": hemolytic_pred,
        "verdict": [
            get_verdict(a, h)
            for a, h in zip(anticancer_pred, hemolytic_pred)
        ]
    })

    submission = submission[COLUMNS]
    submission.to_csv(output_path, index=False)

    print(f"Submission saved: {output_path}")
    print(f"Peptides processed: {len(submission)}")
    print("\nVerdict counts:")
    print(submission["verdict"].value_counts())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(
            "Usage: python src/predict_final.py "
            "input.csv output.csv"
        )
        sys.exit(1)

    generate_submission(sys.argv[1], sys.argv[2])
