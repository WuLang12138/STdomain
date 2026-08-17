"""Label-free measurement-quality, gene-coverage, and graph profiles."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors


def _safe_cv(values: np.ndarray) -> float:
    mean = float(np.mean(values))
    return float(np.std(values) / mean) if mean != 0 else float("nan")


def _entropy_nonnegative(values: np.ndarray) -> float:
    positive = np.asarray(values, dtype=np.float64)
    positive = positive[positive > 0]
    if positive.size == 0:
        return 0.0
    probabilities = positive / positive.sum()
    return float(-(probabilities * np.log(probabilities)).sum() / math.log(max(2, positive.size)))


def _graph_features(adjacency: sp.spmatrix, suffix: str) -> dict[str, float | int]:
    csr = adjacency.tocsr().astype(np.float64)
    degrees = np.diff(csr.indptr).astype(float)
    components = connected_components(csr, directed=False, return_labels=False)
    nodes = int(csr.shape[0])
    undirected_edges = int(csr.nnz // 2)
    density = float(csr.nnz / max(1, nodes * (nodes - 1)))
    return {
        f"n_nodes_{suffix}": nodes,
        f"n_edges_{suffix}": undirected_edges,
        f"mean_degree_{suffix}": float(np.mean(degrees)),
        f"median_degree_{suffix}": float(np.median(degrees)),
        f"degree_cv_{suffix}": _safe_cv(degrees),
        f"isolated_fraction_{suffix}": float(np.mean(degrees == 0)),
        f"connected_components_{suffix}": int(components),
        f"graph_density_{suffix}": density,
    }


def build_dataset_profile(
    *,
    raw_counts: sp.spmatrix | np.ndarray,
    filtered_expression: np.ndarray,
    n_genes_raw: int,
    n_hvg: int,
    pathway_activity: np.ndarray,
    spatial_adjacency: sp.spmatrix,
    signal_adjacency: sp.spmatrix,
    coordinates: np.ndarray,
    platform: str,
    organism: str,
    tissue: str,
    genes_mapped_to_pathways: int | None = None,
    spatial_resolution_if_known: str | float | None = None,
) -> dict[str, Any]:
    counts = raw_counts.tocsr() if sp.issparse(raw_counts) else sp.csr_matrix(raw_counts)
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(float)
    genes_per_cell = np.diff(counts.indptr).astype(float)
    gene_detection = np.asarray((counts > 0).sum(axis=0)).ravel().astype(float) / counts.shape[0]
    total_values = counts.shape[0] * counts.shape[1]
    nonzero_fraction = float(counts.nnz / max(1, total_values))
    dense_filtered = np.asarray(filtered_expression, dtype=np.float64)
    gene_variances = np.var(dense_filtered, axis=0)
    gene_means = np.mean(dense_filtered, axis=0)
    dispersion = gene_variances / np.maximum(gene_means, 1e-12)
    pathway_variances = np.var(np.asarray(pathway_activity, dtype=float), axis=0)
    nearest = NearestNeighbors(n_neighbors=2).fit(coordinates).kneighbors(return_distance=True)[0][:, 1]
    signal_values = signal_adjacency.data.astype(float)
    mapped = n_hvg if genes_mapped_to_pathways is None else int(genes_mapped_to_pathways)
    profile: dict[str, Any] = {
        "n_cells": int(counts.shape[0]),
        "n_spots": int(counts.shape[0]),
        "n_genes_raw": int(n_genes_raw),
        "n_genes_after_filter": int(filtered_expression.shape[1]),
        "n_HVG": int(n_hvg),
        "n_pathways": int(pathway_activity.shape[1]),
        "median_genes_per_cell": float(np.median(genes_per_cell)),
        "mean_genes_per_cell": float(np.mean(genes_per_cell)),
        "median_counts_per_cell": float(np.median(totals)),
        "mean_counts_per_cell": float(np.mean(totals)),
        "counts_std": float(np.std(totals)),
        "counts_cv": _safe_cv(totals),
        "genes_per_cell_cv": _safe_cv(genes_per_cell),
        "zero_fraction": 1.0 - nonzero_fraction,
        "nonzero_fraction": nonzero_fraction,
        "gene_detection_rate": float(np.mean(gene_detection)),
        "low_count_fraction": float(np.mean(totals < 500.0)),
        "low_count_threshold": 500.0,
        "mean_gene_variance": float(np.mean(gene_variances)),
        "median_gene_variance": float(np.median(gene_variances)),
        "mean_dispersion": float(np.mean(dispersion)),
        "median_dispersion": float(np.median(dispersion)),
        "HVG_fraction": float(n_hvg / max(1, n_genes_raw)),
        "expression_sparsity": 1.0 - nonzero_fraction,
        "expression_entropy": _entropy_nonnegative(counts.data),
        "pathway_count": int(pathway_activity.shape[1]),
        "genes_mapped_to_pathways": mapped,
        "pathway_gene_coverage": float(mapped / max(1, n_genes_raw)),
        "mean_pathway_activity_variance": float(np.mean(pathway_variances)),
        "median_pathway_activity_variance": float(np.median(pathway_variances)),
        "median_neighbor_distance": float(np.median(nearest)),
        "neighbor_distance_cv": _safe_cv(nearest),
        "mean_edge_weight_signal": float(np.mean(signal_values)),
        "std_edge_weight_signal": float(np.std(signal_values)),
        "median_edge_weight_signal": float(np.median(signal_values)),
        "platform": platform,
        "organism": organism,
        "tissue": tissue,
        "spatial_resolution_if_known": spatial_resolution_if_known,
    }
    profile.update(_graph_features(spatial_adjacency, "spatial"))
    profile.update(_graph_features(signal_adjacency, "signal"))
    return profile
