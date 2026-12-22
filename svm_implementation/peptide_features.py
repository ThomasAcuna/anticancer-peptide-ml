"""Optional, deterministic feature additions usable by either teammate."""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectPercentile

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PAIRS = tuple(a + b for a in AMINO_ACIDS for b in AMINO_ACIDS)


class NonemptySelectPercentile(SelectPercentile):
    """Keep at least one descriptor when few remain after variance filtering."""
    def _get_support_mask(self):
        mask = super()._get_support_mask()
        if len(mask) and not mask.any():
            scores = np.nan_to_num(self.scores_, nan=-np.inf)
            mask[np.argmax(scores)] = True
        return mask


def implementation_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def dipeptide_features(sequences):
    """400 adjacent-pair frequencies; overlaps count, denominator is length minus 1."""
    rows = []
    for sequence in sequences:
        if not isinstance(sequence, str) or not sequence or set(sequence) - set(AMINO_ACIDS):
            raise ValueError("Dipeptide input must be a nonempty uppercase standard amino-acid sequence.")
        denominator = max(len(sequence) - 1, 1)
        counts = Counter(sequence[i:i + 2] for i in range(len(sequence) - 1))
        rows.append([counts[pair] / denominator for pair in PAIRS])
    return pd.DataFrame(np.asarray(rows, dtype=float).reshape(-1, 400),
                        columns=[f"svm_dpc_{pair}" for pair in PAIRS])


def add_dipeptide_features(features, sequences):
    """Preserve Thomas's columns; append the optional shared pair-frequency block."""
    if len(features) != len(sequences):
        raise ValueError("Feature and sequence row counts differ.")
    # Standard organizer propy/Pfeature extractors may already supply all 400 pairs.
    names = {str(column).lower() for column in features.columns}
    if any({f"{prefix}{pair.lower()}" for pair in PAIRS}.issubset(names)
           for prefix in ("dpc_", "dipeptide_", "svm_dpc_")):
        return features.reset_index(drop=True).copy()
    addition = dipeptide_features(sequences)
    if set(addition.columns) & set(features.columns):
        raise ValueError("Partial svm_dpc column collision; resolve the shared feature names first.")
    return pd.concat([features.reset_index(drop=True), addition], axis=1)
