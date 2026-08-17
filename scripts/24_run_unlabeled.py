"""Label-free SiDMGF tracks and resource-aware Stereo-seq evaluation."""

from __future__ import annotations

import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sidmgf_repro.data import (  # noqa: E402
    compute_r_gsva, compute_ssgsea, counts_x, dense_x, preprocess,
    row_normalize, signal_graph, spatial_graph,
)
from sidmgf_repro.evaluation import leiden_cluster, spatial_plot  # noqa: E402
from sidmgf_repro.experiment import _base_history_row, append_search_history  # noqa: E402
from sidmgf_repro.modeling import train  # noqa: E402
from sidmgf_repro.runtime import patch_threadpoolctl, seed_everything  # noqa: E402

patch_threadpoolctl()
import scanpy as sc  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "unlabeled_datasets.yaml"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def load_visium_without_images(folder: Path) -> Any:
    """Read expression and coordinates without decoding multi-megabyte tissue images."""
    adata = sc.read_10x_h5(folder / "filtered_feature_bc_matrix.h5")
    adata.var_names_make_unique()
    positions = folder / "spatial" / "tissue_positions_list.csv"
    table = pd.read_csv(
        positions, header=None,
        names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
    ).set_index("barcode")
    missing = adata.obs_names.difference(table.index)
    if len(missing):
        raise ValueError(f"{folder.name}: {len(missing)} barcodes lack spatial positions")
    table = table.loc[adata.obs_names]
    adata.obsm["spatial"] = table[["pxl_col", "pxl_row"]].to_numpy(dtype=float)
    for column in table:
        adata.obs[column] = table[column].to_numpy()
    return adata


def load_dataset(spec: dict[str, Any]) -> Any:
    if spec["kind"] == "visium_raw":
        adata = load_visium_without_images(ROOT / "data" / spec["source"])
    else:
        adata = sc.read_h5ad(ROOT / "data" / spec["source"])
        adata.var_names_make_unique()
    if "spatial" not in adata.obsm:
        raise ValueError(f"{spec['name']} has no spatial coordinates")
    if adata.n_obs != int(spec["expected_spots"]):
        raise ValueError(f"{spec['name']} spots={adata.n_obs}, expected={spec['expected_spots']}")
    if len(adata.obs.columns) and any(x.lower() in {"label", "ground_truth", "region", "annotation"} for x in adata.obs.columns):
        raise ValueError(f"{spec['name']} unexpectedly contains a candidate label column")
    return adata


def choose_radius(coords: np.ndarray, spec: dict[str, Any]) -> float:
    if "spatial_radius" in spec:
        return float(spec["spatial_radius"])
    k = int(spec["adaptive_spatial_neighbors"])
    distances = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(return_distance=True)[0][:, -1]
    return float(np.quantile(distances, 0.90) * 1.001)


def gene_sets(spec: dict[str, Any]) -> Path:
    name = "gene_sets.gmt" if spec["species"] == "human" else "gene_sets_mmu.gmt"
    return ROOT / "data" / "kegg" / name


def unlabeled_metrics(embedding: np.ndarray, labels: np.ndarray, spatial: sp.spmatrix) -> dict[str, Any]:
    labels = labels.astype(str)
    levels = np.unique(labels)
    sc_value = float("nan")
    db_value = float("nan")
    if 1 < len(levels) < len(labels):
        sample = min(5000, len(labels))
        sc_value = float(silhouette_score(embedding, labels, sample_size=sample, random_state=42))
        db_value = float(davies_bouldin_score(embedding, labels))
    csr = spatial.tocsr().astype(bool)
    isolated = 0
    same_edges = 0
    total_edges = int(csr.nnz)
    for idx in range(csr.shape[0]):
        neighbors = csr.indices[csr.indptr[idx]:csr.indptr[idx + 1]]
        matches = labels[neighbors] == labels[idx]
        same_edges += int(matches.sum())
        if len(neighbors) == 0 or not np.any(matches):
            isolated += 1
    return {
        "SC": sc_value, "DB": db_value, "n_clusters": int(len(levels)),
        "isolated_domain_nodes": isolated, "isolated_domain_ratio": isolated / len(labels),
        "spatial_same_label_edge_ratio": same_edges / total_edges if total_edges else float("nan"),
    }


def train_visium(spec: dict[str, Any], cfg: dict[str, Any], track: str) -> dict[str, Any]:
    name = spec["name"]
    run_id = f"{track}_{name}_seed42"
    run_dir = ROOT / "runs" / track / name / run_id
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    raw = load_dataset(spec)
    adata = preprocess(raw, log1p=track == "paper_description", n_top_genes=min(3000, raw.n_vars))
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    radius = choose_radius(coords, spec)
    spatial_binary = spatial_graph(coords, radius)
    minimum = int(spec["pathway_min_size"])
    cache = ROOT / "processed" / "pathway_activity" / track / name
    if track == "repo_unlabeled_adaptation":
        activity = compute_ssgsea(adata, cache.with_suffix(".csv"), 10, gene_sets=gene_sets(spec), min_size=minimum)
    else:
        activity = compute_r_gsva(adata, cache.with_suffix(".h5"), int(cfg["gsva_threads"]), gene_sets=gene_sets(spec), min_size=minimum)
    spatial_norm = row_normalize(spatial_binary + sp.eye(adata.n_obs, dtype=np.float32))
    signal_norm = row_normalize(signal_graph(activity, int(cfg["signal_k"])) + sp.eye(adata.n_obs, dtype=np.float32))
    features = dense_x(adata)
    target = features if track == "repo_unlabeled_adaptation" else counts_x(adata)
    training = {
        "hidden1": cfg["hidden1"], "hidden2": cfg["hidden2"], "dropout": cfg["dropout"],
        "epochs": cfg["epochs"], "learning_rate": cfg["learning_rate"], "weight_decay": cfg["weight_decay"],
        "zinb_weight": cfg["zinb_weight"], "structure_weight": cfg["structure_weight"], "seed": cfg["seed"],
        "selection": "loss", "reset_seed_each_epoch": False,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", {"dataset": spec, "training": training, "label_use": "none"})
    seed_everything(int(cfg["seed"]))
    result = train(
        features_np=features, target_np=target, spatial_adj=spatial_norm, signal_adj=signal_norm,
        spatial_binary=spatial_binary, labels=None, config=training,
        checkpoint_path=ROOT / "checkpoints" / track / name / "latest.pt",
        history_path=run_dir / "training_history.csv",
    )
    prediction, _ = leiden_cluster(
        result["embedding"], resolution=float(cfg["fixed_leiden_resolution"]), seed=int(cfg["seed"]), n_neighbors=15,
    )
    bundle = unlabeled_metrics(result["embedding"], prediction, spatial_binary)
    metrics = {
        "dataset": name, "track": track, "n_spots": adata.n_obs, "n_genes": adata.n_vars,
        "ARI": None, "NMI": None, "F1": None, **bundle, "seed": cfg["seed"],
        "label_use": "none", "training_selection": "loss", "ARI_guided": False,
        "best_epoch": result["best_epoch"], "runtime_seconds": result["runtime_seconds"],
        "peak_RAM_bytes": result["peak_rss_bytes"], "peak_VRAM_bytes": result["peak_vram_bytes"],
        "spatial_radius": radius, "pathway_count": int(activity.shape[1]), "pathway_min_size": minimum,
    }
    write_json(metrics_path, metrics)
    pd.DataFrame({"barcode": adata.obs_names, "prediction": prediction}).to_csv(run_dir / "predictions.tsv", sep="\t", index=False)
    np.savez(ROOT / "embeddings" / f"{track}_{name}.npz", embedding=result["embedding"], barcodes=np.asarray(adata.obs_names), clusters=prediction)
    spatial_plot(coords, [(f"{name}: {track}", prediction)], ROOT / "figures" / track / name / "spatial.png")
    append_search_history({
        **_base_history_row(track, run_id, CONFIG_PATH, int(cfg["seed"])), "dataset": name, "sample": name,
        "changed_parameters": json.dumps({"resolution": cfg["fixed_leiden_resolution"], "selection": "loss"}),
        "change_reason": "predeclared label-free track", "ARI": "", "NMI": "", "F1": "", "SC": bundle["SC"], "DB": bundle["DB"],
        "runtime": result["runtime_seconds"], "peak_RAM": result["peak_rss_bytes"], "peak_VRAM": result["peak_vram_bytes"],
        "selected": True, "selection_reason": "fixed label-free track", "ARI_guided": False, "failure": "",
        "notes": "no labels exist or enter training/evaluation; repository adaptation uses loss because author default ARI selection is undefined",
    })
    del result, adata, raw, features, target, activity
    gc.collect(); torch.cuda.empty_cache()
    return metrics


def target_visium(spec: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    name = spec["name"]
    run_id = f"paper_target_{name}_label_free"
    run_dir = ROOT / "runs" / "paper_target" / name / run_id
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    raw = load_dataset(spec)
    coords = np.asarray(raw.obsm["spatial"], dtype=float)
    spatial_binary = spatial_graph(coords, choose_radius(coords, spec))
    trials: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}
    for source in ("repo_unlabeled_adaptation", "paper_description"):
        archive = np.load(ROOT / "embeddings" / f"{source}_{name}.npz")
        embedding = archive["embedding"]
        for resolution in cfg["target_resolutions"]:
            prediction, _ = leiden_cluster(embedding, resolution=float(resolution), seed=int(cfg["seed"]), n_neighbors=15)
            bundle = unlabeled_metrics(embedding, prediction, spatial_binary)
            admissible = 3 <= bundle["n_clusters"] <= 30 and math.isfinite(bundle["SC"]) and math.isfinite(bundle["DB"])
            score = bundle["SC"] - 0.05 * math.log1p(bundle["DB"]) - 0.5 * bundle["isolated_domain_ratio"] if admissible else -math.inf
            trial_id = f"{run_id}_{len(trials):02d}"
            trials.append({"trial_id": trial_id, "source": source, "resolution": resolution, "internal_score": score, **bundle})
            predictions[trial_id] = prediction
    frame = pd.DataFrame(trials).sort_values(["internal_score", "SC"], ascending=False).reset_index(drop=True)
    selected = frame.iloc[0].to_dict()
    selected_id = str(selected["trial_id"])
    frame["selected"] = frame["trial_id"] == selected_id
    run_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(run_dir / "parameter_trials.csv", index=False)
    prediction = predictions[selected_id]
    embedding = np.load(ROOT / "embeddings" / f"{selected['source']}_{name}.npz")["embedding"]
    bundle = unlabeled_metrics(embedding, prediction, spatial_binary)
    metrics = {
        "dataset": name, "track": "paper_target", "n_spots": raw.n_obs, "ARI": None, "NMI": None, "F1": None,
        **bundle, "seed": cfg["seed"], "label_use": "none", "ARI_guided": False,
        "candidate_count": len(frame), "selection_criterion": "predeclared internal score: SC - 0.05*log1p(DB) - 0.5*isolated_ratio",
        "selected_trial": selected,
    }
    write_json(metrics_path, metrics)
    pd.DataFrame({"barcode": raw.obs_names, "prediction": prediction}).to_csv(run_dir / "predictions.tsv", sep="\t", index=False)
    spatial_plot(coords, [(f"{name}: label-free target", prediction)], ROOT / "figures" / "paper_target" / name / "spatial.png")
    for row in trials:
        append_search_history({
            **_base_history_row("paper_target", row["trial_id"], CONFIG_PATH, int(cfg["seed"])), "dataset": name, "sample": name,
            "changed_parameters": json.dumps({"source": row["source"], "resolution": row["resolution"]}),
            "change_reason": "predeclared label-free internal-metric search", "ARI": "", "NMI": "", "F1": "", "SC": row["SC"], "DB": row["DB"],
            "selected": row["trial_id"] == selected_id, "selection_reason": "best internal score" if row["trial_id"] == selected_id else "not selected",
            "ARI_guided": False, "failure": "", "notes": "no cell-level annotation; no ARI constructed",
        })
    return metrics


def stereo_scalable(spec: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    run_dir = ROOT / "runs" / "resource_aware" / "Stereo_seq"
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    raw = load_dataset(spec)
    adata = preprocess(raw, log1p=True, n_top_genes=3000)
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    radius = choose_radius(coords, spec)
    graph = spatial_graph(coords, radius)
    matrix = dense_x(adata)
    embedding = PCA(n_components=64, random_state=int(cfg["seed"])).fit_transform(matrix)
    prediction, _ = leiden_cluster(embedding, resolution=1.0, seed=int(cfg["seed"]), n_neighbors=15)
    bundle = unlabeled_metrics(embedding, prediction, graph)
    n = adata.n_obs
    dense_one = n * n * 4
    metrics = {
        "dataset": "Stereo_seq", "track": "resource_aware_scalable_proxy", "n_spots": n, "n_genes": adata.n_vars,
        "ARI": None, "NMI": None, "F1": None, **bundle, "seed": cfg["seed"], "label_use": "none",
        "spatial_radius": radius, "method": "PCA64 + Leiden1.0 on all 19,109 cells",
        "sidmgf_status": "not_run_resource_blocked",
        "resource_reason": "author decoder materializes multiple dense N-by-N tensors",
        "single_dense_float32_bytes": dense_one,
        "conservative_minimum_six_dense_tensors_bytes": dense_one * 6,
        "gpu_budget_bytes": 12227 * 1024 * 1024,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(metrics_path, metrics)
    pd.DataFrame({"barcode": adata.obs_names, "prediction": prediction}).to_csv(run_dir / "predictions.tsv", sep="\t", index=False)
    spatial_plot(coords, [("Stereo-seq scalable proxy", prediction)], ROOT / "figures" / "resource_aware" / "Stereo_seq" / "spatial.png")
    markers = ["Mobp", "Nrgn", "Pcp4", "Gabra1", "Slc6a11", "Cck", "Apod"]
    raw_counts = adata.layers["counts"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), squeeze=False)
    marker_rows = []
    for axis, marker in zip(axes.flat, markers):
        present = marker in adata.var_names
        marker_rows.append({"marker": marker, "present_after_HVG": present})
        if present:
            idx = int(adata.var_names.get_loc(marker)); values = raw_counts[:, idx].toarray().ravel() if sp.issparse(raw_counts) else np.asarray(raw_counts[:, idx]).ravel()
            pts = axis.scatter(coords[:, 0], -coords[:, 1], c=values, s=2, cmap="viridis", linewidths=0)
            fig.colorbar(pts, ax=axis, fraction=0.04)
        axis.set_title(marker); axis.axis("off"); axis.set_aspect("equal")
    axes.flat[-1].axis("off")
    fig.tight_layout(); marker_path = ROOT / "figures" / "resource_aware" / "Stereo_seq" / "markers.png"; marker_path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(marker_path, dpi=220); plt.close(fig)
    pd.DataFrame(marker_rows).to_csv(run_dir / "marker_availability.tsv", sep="\t", index=False)
    append_search_history({
        **_base_history_row("resource_aware_scalable_proxy", "stereo_seq_full_proxy", CONFIG_PATH, int(cfg["seed"])),
        "dataset": "Stereo_seq", "sample": "Stereo_seq", "changed_parameters": json.dumps({"PCA": 64, "Leiden": 1.0}),
        "change_reason": "dense structure decoder exceeds conservative GPU budget", "ARI": "", "NMI": "", "F1": "", "SC": bundle["SC"], "DB": bundle["DB"],
        "selected": True, "selection_reason": "full-data scalable fallback", "ARI_guided": False, "failure": "SiDMGF not run: resource budget",
        "notes": "all 19109 cells retained; no pseudo-labels and no ARI",
    })
    return metrics


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    rows = []
    for spec in cfg["datasets"]:
        if spec.get("scalable_only"):
            rows.append(stereo_scalable(spec, cfg))
            continue
        rows.append(train_visium(spec, cfg, "repo_unlabeled_adaptation"))
        rows.append(train_visium(spec, cfg, "paper_description"))
        rows.append(target_visium(spec, cfg))
    frame = pd.DataFrame(rows)
    (ROOT / "metrics").mkdir(exist_ok=True)
    frame.to_csv(ROOT / "metrics" / "unlabeled_metrics.csv", index=False)
    print(frame[["dataset", "track", "SC", "DB", "n_clusters", "isolated_domain_ratio"]].to_string(index=False))


if __name__ == "__main__":
    main()
