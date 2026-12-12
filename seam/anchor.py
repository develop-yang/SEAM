"""SEAM-A anchor readout for the learned SEAM metric.

The original D-squared selection, anchor-subgraph REQ rule, Gaussian
sample-to-anchor projection and SVD/KMeans readout are retained. This module
connects that readout to the full affinity learned by the dense SEAM estimator.
It does not replace upstream metric learning with an anchor-only computation.
"""
from __future__ import annotations

import numbers
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from .model import SEAM

__all__ = ["SEAMA"]

def _compute_anchor_req(adj_matrix, n_clusters):
    n = adj_matrix.shape[0]
    degree = np.maximum(np.sum(adj_matrix, axis=1), 1e-10)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(degree))
    L_sym = np.eye(n) - D_inv_sqrt @ adj_matrix @ D_inv_sqrt
    try:
        eigenvalues = np.sort(np.abs(eigh(L_sym, eigvals_only=True)))
        if n_clusters < len(eigenvalues):
            mean_first_k = np.mean(eigenvalues[:n_clusters])
            return (eigenvalues[n_clusters] - mean_first_k) / (mean_first_k + 1e-06)
    except:
        pass
    return 0.0

def _count_components(adj):
    n = adj.shape[0]
    visited = np.zeros(n, dtype=bool)
    n_components = 0
    for start in range(n):
        if visited[start]:
            continue
        queue = [start]
        visited[start] = True
        while queue:
            node = queue.pop(0)
            for nb in np.where(adj[node] > 0)[0]:
                if not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)
        n_components += 1
    return n_components

def _select_anchor_threshold(sim_matrix, n_clusters):
    n = sim_matrix.shape[0]
    sims = sim_matrix[np.triu_indices(n, k=1)]
    th_min, th_max = (np.percentile(sims, 2), np.percentile(sims, 98))
    n_candidates = max(20, int(np.sqrt(n)) * 2)
    candidates = []
    for th in np.linspace(th_min, th_max, n_candidates):
        adj = (sim_matrix > th).astype(float)
        np.fill_diagonal(adj, 1)
        if (adj.sum() - n) / 2 < n_clusters:
            continue
        n_comp = _count_components(adj)
        adj_no_diag = adj.copy()
        np.fill_diagonal(adj_no_diag, 0)
        req = _compute_anchor_req(adj_no_diag, n_clusters)
        candidates.append((th, n_comp, req))
    if not candidates:
        return (th_min + th_max) / 2
    candidates.sort(key=lambda x: (x[1], -x[2]))
    return candidates[0][0]

def _select_anchors(embeddings, n_anchors, seed=42):
    """D-squared sampling with incremental nearest-anchor distances."""
    rng = np.random.RandomState(seed)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    n = len(embeddings)
    n_anchors = int(min(max(1, n_anchors), n))
    indices = np.empty(n_anchors, dtype=np.int64)
    selected = np.zeros(n, dtype=bool)
    first = int(rng.randint(n))
    indices[0] = first
    selected[first] = True
    sq_norms = np.einsum('ij,ij->i', embeddings, embeddings, optimize=True)
    nearest_sq = sq_norms + sq_norms[first] - 2.0 * (embeddings @ embeddings[first])
    nearest_sq = np.maximum(nearest_sq, 0.0)
    nearest_sq[selected] = 0.0
    for t in range(1, n_anchors):
        total = float(nearest_sq.sum())
        if total <= 1e-12 or not np.isfinite(total):
            remaining = np.flatnonzero(~selected)
            if len(remaining) == 0:
                return indices[:t]
            idx = int(rng.choice(remaining))
        else:
            probs = nearest_sq / total
            idx = int(rng.choice(n, p=probs))
            if selected[idx]:
                remaining = np.flatnonzero(~selected)
                if len(remaining) == 0:
                    return indices[:t]
                idx = int(remaining[np.argmax(nearest_sq[remaining])])
        indices[t] = idx
        selected[idx] = True
        new_sq = sq_norms + sq_norms[idx] - 2.0 * (embeddings @ embeddings[idx])
        new_sq = np.maximum(new_sq, 0.0)
        nearest_sq = np.minimum(nearest_sq, new_sq)
        nearest_sq[selected] = 0.0
    return indices

def _anchor_spectral_clustering(semantic_emb, anchor_indices, anchor_sim, n_clusters, threshold, seed=42):
    """Gaussian sample-to-anchor projection followed by SVD and KMeans."""
    n, m = (len(semantic_emb), len(anchor_indices))
    anchor_emb = semantic_emb[anchor_indices]
    dists = cdist(semantic_emb, anchor_emb)
    sigma = np.median(dists) + 1e-08
    Z = np.exp(-dists ** 2 / (2 * sigma ** 2))
    adj = (anchor_sim > threshold).astype(float)
    weights = np.sum(adj, axis=1)
    weights = weights / (weights.sum() + 1e-08)
    Z = Z * (1 + weights)
    Z = Z / (Z.sum(axis=1, keepdims=True) + 1e-08)
    try:
        from scipy.sparse.linalg import svds
        k = min(n_clusters + 1, m - 1)
        U, S, _ = svds(Z.astype(np.float64), k=k)
        idx = np.argsort(S)[::-1]
        U, S = (U[:, idx], S[idx])
    except:
        U, S, _ = np.linalg.svd(Z, full_matrices=False)
        U, S = (U[:, :n_clusters + 1], S[:n_clusters + 1])
    emb = U * S
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-08)
    return KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(emb)


def _resolve_budget(requested, n, n_clusters):
    if n < n_clusters + 3:
        raise ValueError("Anchor readout requires n_samples >= n_clusters + 3")
    if isinstance(requested, str) and requested == "sqrt_n":
        nominal = int(np.ceil(np.sqrt(n)))
    elif isinstance(requested, numbers.Integral) and not isinstance(requested, (bool, np.bool_)):
        nominal = int(requested)
    else:
        raise ValueError("n_anchors should be a positive integer or 'sqrt_n'")
    if nominal < 1:
        raise ValueError("n_anchors should be positive")
    # The SVD retains K+1 components; its width needs at least K+2 anchors.
    return min(n - 1, max(n_clusters + 2, nominal))


def _validate_inputs(embedding, affinity, n_clusters):
    values = np.asarray(embedding)
    if values.ndim != 2 or len(values) < 3 or values.shape[1] < 1:
        raise ValueError("embedding should be a sample-by-feature matrix")
    if not np.isrealobj(values) or not np.issubdtype(values.dtype, np.number):
        raise ValueError("embedding should contain real numeric values")
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("embedding contains nonfinite values")
    n = len(values)
    if not 1 < n_clusters < n:
        raise ValueError("n_clusters should be between 2 and n_samples-1")
    if sparse.issparse(affinity):
        matrix = affinity.tocsr(copy=True)
        if matrix.shape != (n, n) or not np.isrealobj(matrix.data):
            raise ValueError("affinity and embedding should use the same sample order and shape")
        if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
            raise ValueError("affinity should contain finite nonnegative values")
        difference = matrix - matrix.T
        if difference.nnz and np.max(np.abs(difference.data)) > 1e-6:
            raise ValueError("affinity should be symmetric")
    else:
        matrix = np.asarray(affinity)
        if matrix.shape != (n, n) or not np.isrealobj(matrix):
            raise ValueError("affinity and embedding should use the same sample order and shape")
        if not np.issubdtype(matrix.dtype, np.number) or not np.isfinite(matrix).all() or np.any(matrix < 0):
            raise ValueError("affinity should contain finite nonnegative values")
        if not np.allclose(matrix, matrix.T, rtol=1e-6, atol=1e-6):
            raise ValueError("affinity should be symmetric")
        matrix = matrix.copy()
    return values, matrix


class SEAMA(SEAM):
    """SEAM metric learning with an anchor-based final partition.

    Parameters match :class:`SEAM`, with an additional ``n_anchors`` budget.
    The default requested budget is 30. An explicit ``'sqrt_n'`` requests
    ``ceil(sqrt(n_samples))``. The effective count is bounded to
    ``[n_clusters + 2, n_samples - 1]`` and recorded in ``n_anchors_``.

    ``fit(inputs)`` learns the same dense metric as SEAM before applying the
    anchor readout. ``fit_from_affinity(embedding, affinity)`` reuses an already
    learned representation and graph without refitting the encoder or metric.
    Neither interface accepts ground-truth labels.
    """

    def __init__(self, n_clusters, *, n_anchors=30, random_state=42, steps=30,
                 learning_rate=1e-3, device="cpu"):
        super().__init__(n_clusters, random_state=random_state, steps=steps,
                         learning_rate=learning_rate, device=device)
        self.n_anchors = n_anchors

    def _apply_anchor_readout(self, embedding, affinity):
        z, matrix = _validate_inputs(embedding, affinity, self.n_clusters)
        actual = _resolve_budget(self.n_anchors, len(z), self.n_clusters)
        if not 0 <= self.random_state < 2**32:
            raise ValueError("random_state should be in [0, 2**32)")
        state = np.random.get_state()
        np.random.seed(self.random_state)
        try:
            indices = _select_anchors(z, actual, self.random_state)
            if len(indices) != actual or len(np.unique(indices)) != actual:
                raise RuntimeError("Anchor selection returned an incomplete or duplicate budget")
            if sparse.issparse(matrix):
                anchor_affinity = matrix[indices][:, indices].toarray()
            else:
                anchor_affinity = matrix[np.ix_(indices, indices)].copy()
            threshold = float(_select_anchor_threshold(anchor_affinity, self.n_clusters))
            labels = _anchor_spectral_clustering(
                z, indices, anchor_affinity, self.n_clusters, threshold,
                self.random_state,
            )
        finally:
            # Preserve the caller's RNG state; the readout uses the supplied seed.
            np.random.set_state(state)
        self.embedding_ = z
        self.affinity_ = matrix
        self.requested_anchors_ = self.n_anchors
        self.n_anchors_ = actual
        self.anchor_indices_ = np.asarray(indices, dtype=np.int64)
        self.anchor_affinity_ = anchor_affinity
        self.anchor_threshold_ = threshold
        self.labels_ = np.asarray(labels, dtype=np.int64)
        return self

    def fit(self, inputs):
        """Fit the dense SEAM metric, then partition through the anchor graph."""
        inputs.validate()
        _resolve_budget(self.n_anchors, len(inputs.semantic), self.n_clusters)
        super().fit(inputs)
        self.full_labels_ = self.labels_.copy()
        return self._apply_anchor_readout(self.embedding_, self.affinity_)

    def fit_from_affinity(self, embedding, affinity):
        """Apply the anchor readout to existing learned arrays; return self.

        The class's ``n_clusters`` and ``random_state`` are retained. Arrays may
        come from a fitted ``SEAM`` instance. The graph can be dense or CSR, but
        upstream graph construction and learning are outside this readout.
        """
        if hasattr(self, "full_labels_"):
            del self.full_labels_
        return self._apply_anchor_readout(embedding, affinity)

    def fit_predict_from_affinity(self, embedding, affinity):
        """Return anchor labels from existing learned arrays without training."""
        return self.fit_from_affinity(embedding, affinity).labels_
