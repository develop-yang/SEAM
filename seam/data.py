"""Load the raw Dermatology example using SEAM's original field definitions."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder


DERMATOLOGY_FEATURES = (
    "erythema", "scaling", "definite-borders", "itching", "koebner-phenomenon",
    "polygonal-papules", "follicular-papules", "oral-mucosal-involvement",
    "knee-elbow-involvement", "scalp-involvement", "family-history",
    "melanin-incontinence", "eosinophils-infiltrate", "PNL-infiltrate",
    "fibrosis-papillary-dermis", "exocytosis", "acanthosis", "hyperkeratosis",
    "parakeratosis", "clubbing-rete-ridges", "elongation-rete-ridges",
    "thinning-suprapapillary-epidermis", "spongiform-pustule", "munro-microabcess",
    "focal-hypergranulosis", "disappearance-granular-layer", "vacuolisation-basal-layer",
    "spongiosis", "saw-tooth-rete-ridges", "band-like-infiltrate",
    "perifollicular-parakeratosis", "follicular-horn-plug",
    "inflammatory-monoluclear-infiltrate", "age",
)


def load_dermatology(path: str | Path) -> dict:
    """Read UCI ``dermatology.data`` and prepare description-compatible symbols.

    The original file has 34 feature columns followed by the class label. Rows
    containing ``?`` are removed. The first 33 features are categorical clinical
    scores; age is numerical and is represented by the fixed ranges ``0-20``,
    ``21-40``, ``41-60`` and ``61+`` in the semantic/statistical feature matrix.
    Neither range definitions nor feature values depend on evaluation labels.

    The returned ``target`` is reserved for scoring after clustering. The raw
    366-row dataset has 358 complete rows under this preprocessing.
    """
    path = Path(path).expanduser()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.reader(stream) if row]
    if not rows:
        raise ValueError("The Dermatology input file is empty")
    if any(len(row) != 35 for row in rows):
        raise ValueError("Dermatology input should contain 35 comma-separated columns without a header")
    complete = [row for row in rows if "?" not in row]
    if not complete:
        raise ValueError("No complete Dermatology rows remain after missing-value removal")

    # The reference loader infers integer clinical columns and an object age
    # column because its original file contains missing ages. Preserve those
    # values explicitly without requiring a dataframe dependency.
    original = np.empty((len(complete), 34), dtype=object)
    original[:, :33] = np.asarray([[int(value) for value in row[:33]] for row in complete])
    original[:, 33] = [row[33] for row in complete]
    # Keep object strings so assigning a five-character age range cannot be
    # truncated to the width of the raw one/two-digit feature values.
    features = original.astype(str).astype(object)
    age = np.asarray([float(row[33]) for row in complete])
    features[:, 33] = np.where(
        age <= 20,
        "0-20",
        np.where(age <= 40, "21-40", np.where(age <= 60, "41-60", "61+")),
    )
    target = LabelEncoder().fit_transform(np.asarray([int(row[34]) for row in complete]))
    return {
        "features_original": original,
        "features_for_sec": features,
        "feature_names": list(DERMATOLOGY_FEATURES),
        "categorical_indices": list(range(33)),
        "numerical_indices": [33],
        "target": target,
        "dataset_name": "Dermatology",
        "raw_rows": len(rows),
        "removed_incomplete_rows": len(rows) - len(complete),
    }
