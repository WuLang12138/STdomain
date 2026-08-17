"""Clustering, metrics, plots, and biological reconstruction diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from .runtime import patch_threadpoolctl

patch_threadpoolctl()

import scanpy as sc  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors  # noqa: E402


def kmeans_cluster(embedding: np.ndarray, n_clusters: int, seed: int | None = None) -> np.ndarray:
    kwargs: dict[str, Any] = {"n_clusters": n_clusters}
    if seed is not None:
        kwargs.update(random_state=seed, n_init=10)
    return KMeans(**kwargs).fit(embedding).labels_.astype(str)


def leiden_cluster(
    embedding: np.ndarray,
    *,
    resolution: float,
    seed: int,
    n_neighbors: int = 15,
) -> tuple[np.ndarray, Any]:
    holder = sc.AnnData(X=np.zeros((embedding.shape[0], 1), dtype=np.float32))
    holder.obsm["embedding"] = embedding.astype(np.float32)
    sc.pp.neighbors(holder, n_neighbors=n_neighbors, use_rep="embedding", random_state=seed)
    sc.tl.leiden(
        holder,
        resolution=resolution,
        random_state=seed,
        key_added="domain",
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    return holder.obs["domain"].astype(str).to_numpy(), holder


def refine_labels(coords: np.ndarray, labels: np.ndarray, n_neighbors: int) -> np.ndarray:
    if n_neighbors <= 0:
        return labels.astype(str).copy()
    n_neighbors = min(n_neighbors, coords.shape[0] - 1)
    indices = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean").fit(coords).kneighbors(coords, return_distance=False)
    old = labels.astype(str)
    new: list[str] = []
    for cell_idx, row in enumerate(indices):
        neighbors = [idx for idx in row if idx != cell_idx][:n_neighbors]
        values, counts = np.unique(old[neighbors], return_counts=True)
        new.append(str(values[np.argmax(counts)]))
    return np.asarray(new)


def map_clusters(truth: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, dict[str, str]]:
    truth = truth.astype(str)
    predicted = predicted.astype(str)
    truth_levels = np.unique(truth)
    pred_levels = np.unique(predicted)
    table = np.zeros((len(pred_levels), len(truth_levels)), dtype=int)
    for i, pred in enumerate(pred_levels):
        for j, actual in enumerate(truth_levels):
            table[i, j] = int(np.sum((predicted == pred) & (truth == actual)))
    rows, cols = linear_sum_assignment(-table)
    mapping = {pred_levels[i]: truth_levels[j] for i, j in zip(rows, cols)}
    for i, pred in enumerate(pred_levels):
        if pred not in mapping:
            mapping[pred] = truth_levels[int(np.argmax(table[i]))]
    mapped = np.asarray([mapping[value] for value in predicted])
    return mapped, mapping


def metric_bundle(
    truth: np.ndarray,
    predicted: np.ndarray,
    embedding: np.ndarray,
    spatial_adj: sp.spmatrix,
) -> dict[str, Any]:
    truth = truth.astype(str)
    predicted = predicted.astype(str)
    mapped, mapping = map_clusters(truth, predicted)
    unique_pred = np.unique(predicted)
    sc_value = float("nan")
    db_value = float("nan")
    if 1 < len(unique_pred) < len(predicted):
        sc_value = float(silhouette_score(embedding, predicted, metric="euclidean"))
        db_value = float(davies_bouldin_score(embedding, predicted))
    csr = spatial_adj.tocsr().astype(bool)
    isolated = 0
    for idx in range(csr.shape[0]):
        neighbors = csr.indices[csr.indptr[idx] : csr.indptr[idx + 1]]
        if len(neighbors) == 0 or not np.any(predicted[neighbors] == predicted[idx]):
            isolated += 1
    return {
        "ARI": float(adjusted_rand_score(truth, predicted)),
        "NMI": float(normalized_mutual_info_score(truth, predicted)),
        "F1_macro_hungarian": float(f1_score(truth, mapped, average="macro")),
        "accuracy_hungarian": float(accuracy_score(truth, mapped)),
        "SC": sc_value,
        "DB": db_value,
        "n_clusters": int(len(unique_pred)),
        "isolated_domain_nodes": isolated,
        "isolated_domain_ratio": isolated / len(predicted),
        "mapping": mapping,
    }


def _categorical_colors(values: np.ndarray) -> tuple[np.ndarray, list[Any], list[str]]:
    categories = sorted(np.unique(values.astype(str)))
    palette = plt.get_cmap("tab20")
    mapping = {value: palette(i % 20) for i, value in enumerate(categories)}
    return np.asarray([mapping[str(value)] for value in values]), [mapping[v] for v in categories], categories


def spatial_plot(coords: np.ndarray, panels: list[tuple[str, np.ndarray]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5), squeeze=False)
    for axis, (title, values) in zip(axes[0], panels):
        colors, handles, categories = _categorical_colors(values)
        axis.scatter(coords[:, 0], -coords[:, 1], c=colors, s=7, linewidths=0)
        axis.set_title(title)
        axis.set_aspect("equal")
        axis.axis("off")
        legend = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=6) for color in handles]
        axis.legend(legend, categories, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def confusion_plot(truth: np.ndarray, predicted: np.ndarray, output: Path) -> None:
    mapped, _ = map_clusters(truth.astype(str), predicted.astype(str))
    labels = sorted(np.unique(truth.astype(str)))
    matrix = confusion_matrix(truth.astype(str), mapped, labels=labels)
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Mapped prediction")
    axis.set_ylabel("Ground truth")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axis, fraction=0.046)
    fig.tight_layout()
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def training_plot(history: list[dict[str, Any]], output: Path) -> None:
    frame = pd.DataFrame(history)
    fig, left = plt.subplots(figsize=(7, 4))
    left.plot(frame["epoch"], frame["total_loss"], color="#1f77b4", label="total loss")
    left.set_xlabel("Epoch")
    left.set_ylabel("Loss", color="#1f77b4")
    if frame["ari"].notna().any():
        right = left.twinx()
        right.plot(frame["epoch"], frame["ari"], color="#d62728", alpha=0.8, label="ARI")
        right.set_ylabel("ARI", color="#d62728")
    fig.tight_layout()
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def embedding_plot(embedding: np.ndarray, truth: np.ndarray, predicted: np.ndarray, output: Path, seed: int) -> np.ndarray:
    holder = sc.AnnData(X=np.zeros((embedding.shape[0], 1), dtype=np.float32))
    holder.obsm["embedding"] = embedding.astype(np.float32)
    sc.pp.neighbors(holder, n_neighbors=15, use_rep="embedding", random_state=seed)
    try:
        sc.tl.umap(holder, random_state=seed)
        coords = holder.obsm["X_umap"]
        label = "UMAP"
    except Exception:
        centered = embedding - embedding.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        coords = centered @ vt[:2].T
        label = "PCA fallback"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, title, values in zip(axes, ["Ground truth", "Prediction"], [truth, predicted]):
        colors, handles, categories = _categorical_colors(values)
        axis.scatter(coords[:, 0], coords[:, 1], c=colors, s=5, linewidths=0)
        axis.set_title(title)
        axis.set_xlabel(f"{label} 1")
        axis.set_ylabel(f"{label} 2")
        legend = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=5) for color in handles]
        axis.legend(legend, categories, loc="best", frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return coords


def attention_plot(coords: np.ndarray, attention: np.ndarray, output: Path) -> None:
    att = np.squeeze(attention)
    if att.ndim == 1:
        att = np.column_stack([att, 1 - att])
    fig, axes = plt.subplots(1, att.shape[1], figsize=(5 * att.shape[1], 4), squeeze=False)
    names = ["Spatial attention", "Signal attention"]
    for idx, axis in enumerate(axes[0]):
        points = axis.scatter(coords[:, 0], -coords[:, 1], c=att[:, idx], cmap="viridis", s=7, linewidths=0)
        axis.set_title(names[idx] if idx < len(names) else f"Attention {idx + 1}")
        axis.set_aspect("equal")
        axis.axis("off")
        fig.colorbar(points, ax=axis, fraction=0.046)
    fig.tight_layout()
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def morans_i(values: np.ndarray, adjacency: sp.spmatrix) -> float:
    z = np.asarray(values, dtype=float) - float(np.mean(values))
    denom = float(z @ z)
    weights = adjacency.tocsr().astype(float)
    s0 = float(weights.sum())
    if denom == 0 or s0 == 0:
        return float("nan")
    return float(len(z) / s0 * (z @ weights.dot(z)) / denom)


def marker_diagnostics(
    adata: Any,
    reconstructed: np.ndarray,
    spatial_adj: sp.spmatrix,
    output_tsv: Path,
    output_plot: Path,
) -> list[dict[str, Any]]:
    markers = ["ATP2B4", "FKBP1A", "CRYM", "NEFH", "RXFP1", "B3GALT2"]
    raw_matrix = adata.layers["counts"].toarray() if sp.issparse(adata.layers["counts"]) else np.asarray(adata.layers["counts"])
    rows: list[dict[str, Any]] = []
    present = [marker for marker in markers if marker in adata.var_names]
    fig, axes = plt.subplots(2, max(1, len(present)), figsize=(3 * max(1, len(present)), 6), squeeze=False)
    coords = adata.obsm["spatial"]
    for col, marker in enumerate(present):
        idx = int(adata.var_names.get_loc(marker))
        raw = np.asarray(raw_matrix[:, idx]).ravel().astype(float)
        recon = np.asarray(reconstructed[:, idx]).ravel().astype(float)
        corr = float(np.corrcoef(raw, recon)[0, 1]) if np.std(raw) > 0 and np.std(recon) > 0 else float("nan")
        rows.append(
            {
                "marker": marker,
                "present": True,
                "pearson_raw_reconstructed": corr,
                "raw_zero_fraction": float((raw == 0).mean()),
                "reconstructed_near_zero_fraction": float((recon < 1e-4).mean()),
                "raw_morans_i": morans_i(raw, spatial_adj),
                "reconstructed_morans_i": morans_i(recon, spatial_adj),
                "variance_ratio_reconstructed_to_raw": float(np.var(recon) / np.var(raw)) if np.var(raw) > 0 else float("nan"),
            }
        )
        for row_idx, (title, values) in enumerate((("raw", raw), ("reconstructed", recon))):
            points = axes[row_idx, col].scatter(coords[:, 0], -coords[:, 1], c=values, cmap="viridis", s=5, linewidths=0)
            axes[row_idx, col].set_title(f"{marker} {title}", fontsize=9)
            axes[row_idx, col].set_aspect("equal")
            axes[row_idx, col].axis("off")
            fig.colorbar(points, ax=axes[row_idx, col], fraction=0.046)
    for marker in markers:
        if marker not in present:
            rows.append({"marker": marker, "present": False})
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_tsv, sep="\t", index=False)
    fig.tight_layout()
    fig.savefig(output_plot, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return rows


def save_metrics(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {key: json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value for key, value in row.items()}
    pd.DataFrame([serializable]).to_csv(path, index=False)
