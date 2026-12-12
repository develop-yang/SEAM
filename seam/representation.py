"""Build sample representations from frozen value-level semantic embeddings."""
from __future__ import annotations

import numpy as np


def normalize_rows(array: np.ndarray) -> np.ndarray:
    """L2-normalize the final axis with the framework's float32 convention."""
    array = np.asarray(array, dtype=np.float32)
    return array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), 1e-8)


def _standardize_view(array: np.ndarray, valid: np.ndarray) -> np.ndarray:
    output = np.asarray(array, dtype=np.float32).copy()
    if np.any(valid):
        active = output[valid]
        mean = active.mean(axis=0, dtype=np.float32)
        std = active.std(axis=0, dtype=np.float32)
        output[valid] = (active - mean) / np.maximum(std, 1e-8)
    output[~valid] = 0.0
    return normalize_rows(output)


def semantic_views(cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return four standardized sample views and their availability masks.

    ``cache['perspective']`` has shape ``(values, 4, dimension)``.
    ``cache['index_matrix']`` maps each sample/attribute to its value row.
    """
    value_views = np.asarray(cache["perspective"], dtype=np.float32)
    value_valid = np.asarray(cache["perspective_valid"], dtype=bool)
    index_matrix = np.asarray(cache["index_matrix"], dtype=np.int64)
    n_samples, n_attributes = index_matrix.shape
    dimension = value_views.shape[-1]
    output = np.zeros((n_samples, 4, dimension), dtype=np.float32)
    sample_valid = np.zeros((n_samples, 4), dtype=bool)
    for view in range(4):
        summed = np.zeros((n_samples, dimension), dtype=np.float32)
        counts = np.zeros(n_samples, dtype=np.float32)
        for attribute in range(n_attributes):
            chosen = index_matrix[:, attribute]
            valid = value_valid[chosen, view]
            summed[valid] += value_views[chosen[valid], view]
            counts[valid] += 1.0
        active = counts > 0
        summed[active] /= counts[active, None]
        output[:, view] = _standardize_view(summed, active)
        sample_valid[:, view] = active
    return output, sample_valid


def sample_representation(cache: dict) -> np.ndarray:
    """Concatenate full-description value embeddings by attribute and normalize.

    The resulting shape is ``(samples, attributes * dimension)``. Dataset-level
    centering/scaling follows the frozen semantic path used by SEAM.
    """
    values = np.asarray(cache["full"], dtype=np.float32)
    indices = np.asarray(cache["index_matrix"], dtype=np.int64)
    n_samples, n_attributes = indices.shape
    dimension = values.shape[-1]
    output = np.empty((n_samples, n_attributes * dimension), dtype=np.float32)
    for attribute in range(n_attributes):
        start = attribute * dimension
        output[:, start : start + dimension] = values[indices[:, attribute]]
    mean = output.mean(axis=0, dtype=np.float32)
    std = output.std(axis=0, dtype=np.float32)
    output -= mean
    output /= np.maximum(std, 1e-8)
    return normalize_rows(output)
