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
    "spongiosis", "saw-tooth-rete-ridges", "follicular-horn-plug",
    "perifollicular-parakeratosis", "inflammatory-monoluclear-infiltrate",
    "band-like-infiltrate", "age",
)


def load_dermatology(path: str | Path) -> dict:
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

    original = np.empty((len(complete), 34), dtype=object)
    original[:, :33] = np.asarray([[int(value) for value in row[:33]] for row in complete])
    original[:, 33] = [row[33] for row in complete]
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
