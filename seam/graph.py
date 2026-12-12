"""Dense graph construction and spectral readout for SEAM.

The neighborhood agreement, REQ selector, density guard, and spectral routines
retain the equations and numerical operations of the actual implementation.
This compact module is the dense reference path for small and medium data.
It does not include the historical large-data sparse specialization.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REQ_DENSITY_LOG_FACTOR = 24.0

__all__ = ["statistical_embedding", "build_base_affinity", "select_threshold", "partition", "clustering_accuracy"]

def _eigsh_v0(n):
    rng = np.random.default_rng(0)
    return rng.standard_normal(int(n)).astype(np.float32)

def clustering_accuracy(true_labels, pred_labels):
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    n_samples = len(true_labels)
    n_true_clusters = len(np.unique(true_labels))
    n_pred_clusters = len(np.unique(pred_labels))
    max_clusters = max(n_true_clusters, n_pred_clusters)
    cost_matrix = np.zeros((max_clusters, max_clusters), dtype=np.int64)
    for i in range(n_samples):
        cost_matrix[int(pred_labels[i]), int(true_labels[i])] += 1
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    return cost_matrix[row_ind, col_ind].sum() / n_samples

def _otsu_threshold(values):
    values = np.array(values).flatten()
    values = values[~np.isnan(values) & (values > 0)]
    if len(values) < 2:
        return 0.5
    n_bins = min(256, max(10, len(np.unique(values))))
    hist, bin_edges = np.histogram(values, bins=n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    weight1 = np.cumsum(hist).astype(float)
    weight2 = np.cumsum(hist[::-1])[::-1].astype(float)
    weight1 = np.maximum(weight1, 1)
    weight2 = np.maximum(weight2, 1)
    mean1 = np.cumsum(hist * bin_centers) / weight1
    mean2_rev = np.cumsum((hist * bin_centers)[::-1]) / np.maximum(np.cumsum(hist[::-1]), 1)
    mean2 = mean2_rev[::-1]
    if len(weight1) < 2 or len(weight2) < 2:
        return 0.5
    variance_between = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    if len(variance_between) == 0 or np.all(np.isnan(variance_between)):
        return 0.5
    idx = np.nanargmax(variance_between)
    return np.clip(bin_centers[idx], 0.1, 0.9)

def _compute_req(adj_matrix, n_clusters):
    n = adj_matrix.shape[0]
    if n > 800:
        adj_sparse = sparse.csr_matrix(adj_matrix).astype(np.float32)
        degree = np.asarray(adj_sparse.sum(axis=1)).ravel()
        degree = np.maximum(degree, 1e-10)
        inv_sqrt = sparse.diags(1.0 / np.sqrt(degree), dtype=np.float32)
        lap = sparse.eye(n, dtype=np.float32, format='csr') - inv_sqrt @ adj_sparse @ inv_sqrt
        try:
            eig_k = min(n - 1, max(int(n_clusters) + 1, 2))
            eigenvalues = np.sort(np.abs(eigsh(lap, k=eig_k, which='SM', return_eigenvectors=False, tol=0.001, maxiter=30000, v0=_eigsh_v0(n))))
            if n_clusters < len(eigenvalues):
                mean_first_k = np.mean(eigenvalues[:n_clusters])
                return float((eigenvalues[n_clusters] - mean_first_k) / (mean_first_k + 1e-06))
        except Exception:
            return 0.0
    degree = np.maximum(np.sum(adj_matrix, axis=1), 1e-10)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(degree))
    L_sym = np.eye(n) - D_inv_sqrt @ adj_matrix @ D_inv_sqrt
    try:
        eigenvalues = np.sort(np.abs(eigh(L_sym, eigvals_only=True)))
        if n_clusters < len(eigenvalues):
            mean_first_k = np.mean(eigenvalues[:n_clusters])
            return (eigenvalues[n_clusters] - mean_first_k) / (mean_first_k + 1e-06)
    except Exception:
        pass
    return 0.0

def _finalize_req_threshold(threshold, info, return_info):
    if return_info:
        return (threshold, info)
    return threshold

def _req_density_cap(n):
    return float(REQ_DENSITY_LOG_FACTOR * np.log2(max(int(n), 2)))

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

def _compute_onehot_embedding(features):
    oh_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    onehot = oh_encoder.fit_transform(features)
    onehot_scaled = StandardScaler().fit_transform(onehot)
    norms = np.linalg.norm(onehot_scaled, axis=1, keepdims=True)
    return onehot_scaled / (norms + 1e-08)

def _build_natural_neighbor_graph(sim_matrix):
    n = sim_matrix.shape[0]
    max_k = min(n - 1, int(np.sqrt(n) * 3))
    if max_k < 1:
        return np.zeros((n, n))
    sims_all = np.asarray(sim_matrix).copy()
    np.fill_diagonal(sims_all, -np.inf)
    sorted_neighbors = np.argsort(sims_all, axis=1)
    rows = np.arange(n)
    natural_neighbors = None
    for k in range(1, max_k + 1):
        knn_graph = np.zeros((n, n), dtype=bool)
        top_k_idx = sorted_neighbors[:, -k:]
        knn_graph[np.repeat(rows, k), top_k_idx.reshape(-1)] = True
        natural_neighbors = knn_graph & knn_graph.T
        if np.all(np.sum(natural_neighbors, axis=1) >= 1):
            return natural_neighbors.astype(float)
    return natural_neighbors.astype(float) if natural_neighbors is not None else np.zeros((n, n))

def _fuse_neighborhood_agreement(onehot_emb, semantic_emb, n_clusters):
    n = len(onehot_emb)
    sim_onehot = np.dot(onehot_emb, onehot_emb.T)
    sim_semantic = np.dot(semantic_emb, semantic_emb.T)
    nn_onehot = _build_natural_neighbor_graph(sim_onehot)
    nn_semantic = _build_natural_neighbor_graph(sim_semantic)
    consistency_scores = nn_onehot * nn_semantic
    upper_tri = consistency_scores[np.triu_indices(n, k=1)]
    nonzero = upper_tri[upper_tri > 0]
    if len(nonzero) == 0:
        return np.clip(sim_semantic, 0, 1)
    tau_c = _otsu_threshold(nonzero)
    discount = 1 - tau_c
    refined_sim = sim_semantic.copy()
    for i in range(n):
        for j in range(i + 1, n):
            c = consistency_scores[i, j]
            if c > tau_c:
                boost = 1.0 + c
            elif c > 0:
                boost = 1.0 + c * discount
            else:
                boost = 1.0
            refined_sim[i, j] *= boost
            refined_sim[j, i] *= boost
    return np.clip(refined_sim, 0, 1)

def _select_req_threshold(sim_matrix, n_clusters, return_info=False):
    n = sim_matrix.shape[0]
    sims = sim_matrix[np.triu_indices(n, k=1)]
    th_min, th_max = (np.percentile(sims, 2), np.percentile(sims, 98))
    n_candidates = max(20, int(np.sqrt(n)) * 2)
    degree_cap = _req_density_cap(n)
    candidates = []
    for th in np.linspace(th_min, th_max, n_candidates):
        adj = (sim_matrix > th).astype(float)
        np.fill_diagonal(adj, 1)
        if (adj.sum() - n) / 2 < n_clusters:
            continue
        if n > 800:
            n_comp, _ = connected_components(sparse.csr_matrix(adj), directed=False, return_labels=True)
        else:
            n_comp = _count_components(adj)
        adj_no_diag = adj.copy()
        np.fill_diagonal(adj_no_diag, 0)
        req = _compute_req(adj_no_diag, n_clusters)
        avg_degree = float((adj.sum() - n) / n)
        candidates.append((float(th), int(n_comp), float(req), avg_degree, int((adj.sum() - n) / 2)))
    if not candidates:
        positive_edges = int(np.count_nonzero(sims > 0))
        info = {'n': int(n), 'n_clusters': int(n_clusters), 'threshold': 0.0, 'selected_avg_degree': float(2.0 * positive_edges / n), 'selected_components': 0, 'selected_req': 0.0, 'selected_edges': positive_edges, 'degree_cap': float(degree_cap), 'guard_active': True, 'direct_fallback': True, 'guard_reason': 'no_req_candidates', 'admissible_candidates': 0}
        return _finalize_req_threshold(0.0, info, return_info)
    candidates.sort(key=lambda x: (x[1], -x[2]))
    unconstrained = candidates[0]
    admissible = [item for item in candidates if item[1] == 1 and item[3] <= degree_cap]
    if admissible:
        admissible.sort(key=lambda x: (-x[2], x[0]))
        th, n_comp, req, avg_degree, edge_count = admissible[0]
        guard_active = th != unconstrained[0]
        direct_fallback = False
        guard_reason = 'density_guard_selected' if guard_active else 'not_active'
    else:
        positive_edges = int(np.count_nonzero(sims > 0))
        th = 0.0
        n_comp = 1
        req = 0.0
        avg_degree = float(2.0 * positive_edges / n)
        edge_count = positive_edges
        guard_active = True
        direct_fallback = True
        guard_reason = 'no_connected_candidate_under_density_cap'
    info = {'n': int(n), 'n_clusters': int(n_clusters), 'threshold': float(th), 'selected_components': int(n_comp), 'selected_req': float(req), 'selected_avg_degree': float(avg_degree), 'selected_edges': int(edge_count), 'degree_cap': float(degree_cap), 'guard_active': bool(guard_active), 'direct_fallback': bool(direct_fallback), 'guard_reason': guard_reason, 'admissible_candidates': int(len(admissible)), 'unconstrained_threshold': float(unconstrained[0]), 'unconstrained_components': int(unconstrained[1]), 'unconstrained_req': float(unconstrained[2]), 'unconstrained_avg_degree': float(unconstrained[3])}
    return _finalize_req_threshold(float(th), info, return_info)

def _spectral_cluster(sim_matrix, threshold, n_clusters, random_state=42):
    n = sim_matrix.shape[0]
    adj = (sim_matrix > threshold).astype(float)
    np.fill_diagonal(adj, 1)
    if (adj.sum() - n) / 2 < n_clusters:
        adj = sim_matrix.copy()
        np.fill_diagonal(adj, 1)
    sc = SpectralClustering(n_clusters=n_clusters, affinity='precomputed', assign_labels='kmeans', random_state=random_state, n_init=10)
    return sc.fit_predict(adj)

def _spectral_cluster_with_fallback(sim_matrix, threshold, n_clusters, random_state=42, direct_fallback=False):
    if direct_fallback:
        affinity = np.asarray(sim_matrix, dtype=float).copy()
        affinity = np.clip(affinity, 0.0, 1.0)
        np.fill_diagonal(affinity, 1.0)
        sc = SpectralClustering(n_clusters=n_clusters, affinity='precomputed', assign_labels='kmeans', random_state=random_state, n_init=10)
        return sc.fit_predict(affinity)
    return _spectral_cluster(sim_matrix, threshold, n_clusters, random_state=random_state)


def _validate_cluster_count(n_clusters, n):
    if isinstance(n_clusters, (bool, np.bool_)) or not isinstance(n_clusters, (int, np.integer)):
        raise ValueError("n_clusters must be an integer")
    if not 1 <= int(n_clusters) < n:
        raise ValueError("n_clusters must be positive and smaller than the sample count")


def _check_embedding(value, name):
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 1:
        raise ValueError(f"{name} must have shape (n_samples, n_features), with at least two samples")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numeric values")
    return array


def _check_affinity(affinity, n_clusters):
    array = np.asarray(affinity)
    if array.ndim != 2 or array.shape[0] != array.shape[1] or len(array) < 2:
        raise ValueError("affinity must be a square matrix with at least two samples")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all() or np.any(array < 0):
        raise ValueError("affinity must contain finite nonnegative numeric values")
    if not np.allclose(array, array.T, rtol=1e-6, atol=1e-6):
        raise ValueError("affinity must be symmetric")
    _validate_cluster_count(n_clusters, len(array))
    return array


def statistical_embedding(features):
    """Encode the SEC-ready feature symbols by the original one-hot rule.

    Numerical bins or ranges should be prepared before this function, using the
    same field definitions as their value descriptions. Raw numerical scales
    are not silently discretized here.
    """
    array = np.asarray(features)
    if array.ndim != 2 or len(array) < 2 or array.shape[1] < 1:
        raise ValueError("features must be a nonempty two-dimensional feature matrix")
    return _compute_onehot_embedding(array)


def build_base_affinity(statistical_features, semantic_features, n_clusters):
    """Return ``(affinity, neighborhood_agreement, threshold, selection_info)``.

    Both inputs are already normalized sample embeddings. Statistical features
    can be produced by :func:`statistical_embedding`. Semantic features are the
    frozen sample representation assembled from the value descriptions.

    Eq. (4) boosts semantic affinity on agreed statistical/semantic natural
    neighborhoods. A zero semantic affinity stays zero under this product.
    """
    statistical = _check_embedding(statistical_features, "statistical_features")
    semantic = _check_embedding(semantic_features, "semantic_features")
    if len(statistical) != len(semantic):
        raise ValueError("the statistical and semantic embeddings must use the same sample order")
    _validate_cluster_count(n_clusters, len(semantic))
    base = _fuse_neighborhood_agreement(statistical, semantic, int(n_clusters))
    statistical_neighbors = _build_natural_neighbor_graph(statistical @ statistical.T).astype(bool)
    semantic_neighbors = _build_natural_neighbor_graph(semantic @ semantic.T).astype(bool)
    agreement = statistical_neighbors & semantic_neighbors
    threshold, info = _select_req_threshold(base, int(n_clusters), return_info=True)
    return base, agreement, float(threshold), info


def select_threshold(affinity, n_clusters, *, return_info=False):
    """Select a graph threshold using the original unsupervised REQ rule.

    Set ``return_info=True`` to obtain ``(threshold, diagnostics)``. The
    diagnostics include the density-guard and explicit fallback status.
    """
    matrix = _check_affinity(affinity, n_clusters)
    return _select_req_threshold(matrix, int(n_clusters), return_info=return_info)


def partition(affinity, n_clusters, threshold=None, seed=42, *, direct_fallback=False):
    """Cluster an affinity using the original dense spectral implementation.

    A supplied threshold is retained. If omitted, REQ selects a threshold from
    this matrix. As in the historical dense readout, too few retained edges
    trigger its continuous-affinity fallback. The separate ``direct_fallback``
    flag explicitly requests the selector's direct fallback when desired; that
    flag is not silently inferred for the historical fixed-threshold protocol.
    """
    matrix = _check_affinity(affinity, n_clusters)
    if threshold is None:
        threshold = _select_req_threshold(matrix, int(n_clusters))
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    return _spectral_cluster_with_fallback(
        matrix, float(threshold), int(n_clusters), random_state=int(seed),
        direct_fallback=bool(direct_fallback),
    )
