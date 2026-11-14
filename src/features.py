
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "participant_datasets" / "initial"
OUTPUT_DIR = ROOT / "participant_datasets" / "splits"

def split_dataset(name):
    file_path = INPUT_DIR / f"{name}_train.csv"
    df = pd.read_csv(file_path)

    train_df, val_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["label"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(OUTPUT_DIR / f"{name}_train.csv", index=False)
    val_df.to_csv(OUTPUT_DIR / f"{name}_val.csv", index=False)

    print(f"{name}:")
    print(f"  Training: {len(train_df)} peptides")
    print(f"  Validation: {len(val_df)} peptides")

split_dataset("anticancer")
split_dataset("hemolytic")
