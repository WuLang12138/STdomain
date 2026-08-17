"""Label-free diagnostics for every sparse APPNP propagation step."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score


def _effective_rank(values: np.ndarray) -> float:
    singular = np.linalg.svd(values - values.mean(0, keepdims=True), compute_uv=False)
    probability = singular / max(float(singular.sum()), 1e-12)
    probability = probability[probability > 0]
    return float(np.exp(-(probability * np.log(probability)).sum()))


def _local_smoothness(values: np.ndarray, adjacency: sp.spmatrix) -> tuple[float, float]:
    coo = adjacency.tocoo()
    keep = coo.row != coo.col
    row, col = coo.row[keep], coo.col[keep]
    if len(row) == 0:
        return float("nan"), float("nan")
    normalized = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    difference = values[row] - values[col]
    energy = float(np.mean(np.sum(difference * difference, axis=1)))
    similarity = float(np.mean(np.sum(normalized[row] * normalized[col], axis=1)))
    return energy, similarity


def embedding_diagnostics(
    values: np.ndarray,
    adjacency: sp.spmatrix,
    *,
    n_clusters: int,
    clustering_seed: int,
    random_seed: int = 20260813,
) -> dict[str, float]:
    """Compute auditable, label-free representation and cluster diagnostics."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(random_seed)
    normalized = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    n_pairs = min(20000, max(1000, 5 * len(values)))
    first = rng.integers(0, len(values), size=n_pairs)
    second = rng.integers(0, len(values), size=n_pairs)
    global_similarity = float(np.mean(np.sum(normalized[first] * normalized[second], axis=1)))
    energy, local_similarity = _local_smoothness(values, adjacency)
    labels = KMeans(n_clusters=n_clusters, random_state=clustering_seed, n_init=10).fit_predict(values)
    centroids = np.vstack([values[labels == group].mean(0) for group in range(n_clusters)])
    within = float(np.mean(np.sum((values - centroids[labels]) ** 2, axis=1)))
    center = values.mean(0)
    between = float(np.mean(np.sum((centroids - center) ** 2, axis=1)))
    sample_size = min(2000, len(values))
    sc = float(silhouette_score(values, labels, sample_size=sample_size, random_state=random_seed))
    db = float(davies_bouldin_score(values, labels))
    return {
        "representation_norm": float(np.linalg.norm(values, axis=1).mean()),
        "embedding_variance": float(np.var(values, axis=0).mean()),
        "effective_rank": _effective_rank(values),
        "local_graph_smoothness": energy,
        "edge_local_similarity": local_similarity,
        "global_similarity": global_similarity,
        "clusterability_proxy_between_within": between / max(within, 1e-12),
        "SC": sc,
        "DB": db,
    }
