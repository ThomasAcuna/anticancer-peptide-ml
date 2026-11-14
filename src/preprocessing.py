from pathlib import Path
import argparse
import hashlib
import json

import pandas as pd
from sklearn.model_selection import train_test_split


def create_split(
    input_file,
    sequence_col="sequence",
    label_col="label",
    test_size=0.20,
    random_state=42,
):
    # Read the original training dataset
    input_file = Path(input_file)
    df = pd.read_csv(input_file)

    # Verify the required columns exist
    for col in (sequence_col, label_col):
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    # Check for missing sequences and labels
    if df[[sequence_col, label_col]].isna().any().any():
        raise ValueError("Dataset contains missing sequences or labels.")

    # Normalize peptide sequences
    df[sequence_col] = (
        df[sequence_col].astype(str).str.strip().str.upper()
    )

    if (df[sequence_col] == "").any():
        raise ValueError("Dataset contains empty sequences.")

    # Avoid identical sequences appearing in both sets
    if df[sequence_col].duplicated().any():
        raise ValueError(
            "Duplicate peptide sequences found. "
            "Review duplicates before splitting to avoid data leakage."
        )

    # Verify that a stratified split is possible
    if df[label_col].nunique() != 2:
        raise ValueError("Expected exactly two classification labels.")

    if df[label_col].value_counts().min() < 2:
        raise ValueError("Each class needs at least two samples.")

    # Fingerprint the original dataset
    file_hash = hashlib.sha256(input_file.read_bytes()).hexdigest()

    # Save shared split information here
    split_file = Path("split_indices.json")

    if split_file.exists():
        # Reuse an existing shared split
        split_info = json.loads(split_file.read_text())

        if split_info["sha256"] != file_hash:
            raise ValueError(
                "Dataset differs from the one used for the shared split."
            )

        if (
            split_info["sequence_col"] != sequence_col
            or split_info["label_col"] != label_col
        ):
            raise ValueError("Column settings differ from the shared split.")

        train_idx = split_info["train_indices"]
        val_idx = split_info["val_indices"]

    else:
        # Create a new stratified 80/20 split
        indices = list(range(len(df)))

        train_idx, val_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=df[label_col],
        )

        split_info = {
            "sha256": file_hash,
            "sequence_col": sequence_col,
            "label_col": label_col,
            "train_indices": [int(i) for i in train_idx],
            "val_indices": [int(i) for i in val_idx],
        }

        split_file.write_text(json.dumps(split_info, indent=2))

    # Extract the training and validation rows
    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()

    # Save the resulting datasets
    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "validation.csv", index=False)

    print(f"Total samples: {len(df)}")
    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print("Saved data/train.csv and data/validation.csv")

    return train_df, val_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--sequence-col", default="sequence")
    parser.add_argument("--label-col", default="label")
    args = parser.parse_args()

    create_split(
        input_file=args.input,
        sequence_col=args.sequence_col,
        label_col=args.label_col,
    )
