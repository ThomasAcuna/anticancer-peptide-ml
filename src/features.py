import pandas as pd
from itertools import product

# Standard 20 amino acids
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# Kyte-Doolittle hydrophobicity values
HYDROPHOBICITY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5,
    "F": 2.8, "G": -0.4, "H": -3.2, "I": 4.5,
    "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5,
    "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8,
    "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3
}


# All 400 possible amino acid pairs
DIPEPTIDES = [
    a + b for a, b in product(AMINO_ACIDS, repeat=2)
]


def extract_features(sequence, use_dipeptides=False):
    sequence = sequence.strip().upper()
    length = len(sequence)

    if length == 0:
        raise ValueError("Empty peptide sequence")

    invalid = set(sequence) - set(AMINO_ACIDS)
    if invalid:
        raise ValueError(f"Invalid amino acids: {invalid}")

    features = {}

    # 1. Length
    features["length"] = length

    # 2. Approximate net charge
    features["net_charge"] = (
        sequence.count("K")
        + sequence.count("R")
        - sequence.count("D")
        - sequence.count("E")
    )

    # 3. Amino acid composition
    for aa in AMINO_ACIDS:
        features[f"freq_{aa}"] = sequence.count(aa) / length

    # 4. Average hydrophobicity
    features["hydrophobicity"] = sum(
        HYDROPHOBICITY[aa] for aa in sequence
    ) / length

    # 5. Optional dipeptide composition
    if use_dipeptides:
        total_pairs = max(length - 1, 1)

        counts = {pair: 0 for pair in DIPEPTIDES}

        for i in range(length - 1):
            pair = sequence[i:i + 2]
            counts[pair] += 1

        for pair in DIPEPTIDES:
            features[f"dipep_{pair}"] = (
                counts[pair] / total_pairs
            )

    return features


def build_feature_matrix(sequences, use_dipeptides=False):
    return pd.DataFrame([
        extract_features(seq, use_dipeptides)
        for seq in sequences
    ])


if __name__ == "__main__":
    example = "KWKLFKKIGAVLKVL"

    basic = build_feature_matrix(
        [example], use_dipeptides=False
    )

    advanced = build_feature_matrix(
        [example], use_dipeptides=True
    )

    print("Basic features:", basic.shape[1])
    print("Advanced features:", advanced.shape[1])
