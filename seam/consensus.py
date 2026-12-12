"""Cluster-aware consensus calibration over four semantic views.

Views are the normalized sample-level representations produced by the semantic
input stage. Provisional labels guide calibration; reference labels are never
accepted by this module.
"""
from __future__ import annotations

import math

import numpy as np

_EPS = np.finfo(np.float64).eps


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(value, -50, 50)))


def _neighbor_terms(views: np.ndarray, valid: np.ndarray, tau: float) -> np.ndarray:
    n = len(views)
    diagonal = np.eye(n, dtype=bool)
    rank = min(10, n - 1)
    terms = []
    for view in range(4):
        similarity = views[:, view] @ views[:, view].T
        work = similarity.copy()
        work[diagonal] = -np.inf
        threshold = np.partition(work, -rank, axis=1)[:, -rank]
        score = 0.5 * (
            _sigmoid((similarity - threshold[:, None]) / tau)
            + _sigmoid((similarity - threshold[None, :]) / tau)
        )
        allowed = valid[:, view].astype(np.float32)
        score *= allowed[:, None] * allowed[None, :]
        score[diagonal] = 0
        terms.append(score.astype(np.float32))
    return np.stack(terms)


def _view_weights(terms: np.ndarray):
    fused = terms.mean(axis=0)
    off_diagonal = ~np.eye(terms.shape[1], dtype=bool)
    tolerance = math.sqrt(_EPS)
    for iteration in range(1, 10001):
        losses = np.asarray([
            np.mean((term[off_diagonal] - fused[off_diagonal]) ** 2, dtype=np.float64)
            for term in terms
        ])
        unnormalized = 1 / (2 * np.sqrt(losses + _EPS))
        weights = unnormalized / unnormalized.sum()
        new = np.tensordot(weights, terms, axes=(0, 0))
        relative_change = float(
            np.linalg.norm(new - fused) / max(np.linalg.norm(fused), 1e-12)
        )
        fused = new
        if relative_change <= tolerance:
            return weights, losses, iteration, True
    return weights, losses, 10000, False


def _mean(values: np.ndarray, mask: np.ndarray) -> float:
    return float(np.mean(values[mask], dtype=np.float64)) if np.any(mask) else 0.0


def _mean_align(values: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> np.ndarray:
    output = values.astype(np.float64, copy=True)
    denominator = _mean(output, mask)
    numerator = _mean(reference, mask)
    if abs(denominator) > 1e-15:
        output *= numerator / denominator
    return output.astype(np.float32)


def _degree_normalize(values, rows, columns, n):
    active = rows != columns
    degree = np.zeros(n, dtype=np.float64)
    np.add.at(degree, rows[active], values[active])
    output = values / np.sqrt(np.maximum(degree[rows] * degree[columns], _EPS))
    return _mean_align(output, values, active)


def _split_degree(values, rows, columns, labels, n):
    active = rows != columns
    same = labels[rows] == labels[columns]
    within_degree = np.zeros(n, dtype=np.float64)
    between_degree = np.zeros(n, dtype=np.float64)
    np.add.at(within_degree, rows[active & same], values[active & same])
    np.add.at(between_degree, rows[active & ~same], values[active & ~same])
    output = values.astype(np.float64, copy=True)
    for mask, degree in (
        (active & same, within_degree),
        (active & ~same, between_degree),
    ):
        if not np.any(mask):
            continue
        denominator = np.sqrt(
            np.maximum(degree[rows[mask]] * degree[columns[mask]], _EPS)
        )
        output[mask] = values[mask] / denominator
        candidate_mean = float(np.mean(output[mask]))
        original_mean = float(np.mean(values[mask]))
        if abs(candidate_mean) > 1e-15:
            output[mask] *= original_mean / candidate_mean
    return output.astype(np.float32)


def _cluster_purity(values, rows, columns, labels):
    unique = np.unique(labels)
    index = {int(value): position for position, value in enumerate(unique)}
    incident = np.zeros(len(unique), dtype=np.float64)
    internal = np.zeros(len(unique), dtype=np.float64)
    active = rows != columns
    for left, right, value in zip(rows[active], columns[active], values[active]):
        left_cluster = index[int(labels[left])]
        right_cluster = index[int(labels[right])]
        incident[left_cluster] += float(value)
        if left_cluster == right_cluster:
            internal[left_cluster] += float(value)
    purity = np.divide(
        internal, incident, out=np.zeros_like(internal), where=incident > 1e-15
    )
    return unique, purity


def build_consensus(
    views: np.ndarray,
    valid: np.ndarray,
    pseudo_labels: np.ndarray,
    tau: float = 0.05,
) -> tuple[np.ndarray, dict]:
    """Return the calibrated dense consensus matrix and compact diagnostics.

    ``views`` has shape ``(n_samples, 4, embedding_dimension)`` and contains the
    already normalized semantic views. ``valid`` has shape ``(n_samples, 4)``.
    ``pseudo_labels`` is the provisional clustering partition, not evaluation
    ground truth. The implementation retains the research precision, fixed-point
    view weighting, and mean-preserving calibration sequence.
    """
    views = np.asarray(views, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    labels = np.asarray(pseudo_labels, dtype=np.int64)
    if views.ndim != 3 or views.shape[1] != 4 or views.shape[0] < 2:
        raise ValueError("views should have shape (n >= 2, 4, embedding_dimension)")
    n = views.shape[0]
    if valid.shape != (n, 4) or labels.shape != (n,):
        raise ValueError("valid and pseudo_labels should match the sample/view axes")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau should be positive and finite")
    if not np.all(np.isfinite(views)):
        raise ValueError("views should contain finite values")

    terms = _neighbor_terms(views, valid, float(tau))
    weights, losses, iterations, converged = _view_weights(terms)
    rows = np.repeat(np.arange(n, dtype=np.int64), n)
    columns = np.tile(np.arange(n, dtype=np.int64), n)
    active = rows != columns
    raw = np.sum(weights[:, None] * terms.reshape(4, -1), axis=0).astype(np.float32)
    global_degree = _degree_normalize(raw, rows, columns, n)
    split_degree = _split_degree(raw, rows, columns, labels, n)
    unique, purity = _cluster_purity(raw, rows, columns, labels)
    lookup = {int(value): float(purity[i]) for i, value in enumerate(unique)}
    sample_purity = np.asarray([lookup[int(value)] for value in labels], dtype=np.float64)
    same = labels[rows] == labels[columns]
    factor = np.where(
        same,
        np.sqrt(sample_purity[rows] * sample_purity[columns]),
        np.sqrt((1.0 - sample_purity[rows]) * (1.0 - sample_purity[columns])),
    )
    consensus = _mean_align(
        (1.0 - factor) * global_degree + factor * split_degree,
        global_degree,
        active,
    ).reshape(n, n)
    diagnostics = {
        "view_weights": weights.tolist(),
        "view_losses": losses.tolist(),
        "weight_iterations": int(iterations),
        "weight_converged": bool(converged),
        "cluster_purity": lookup,
    }
    return consensus, diagnostics
