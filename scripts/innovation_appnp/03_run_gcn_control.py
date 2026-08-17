"""Loss-only GCN control for a fair checkpoint-selection comparison."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import scanpy as sc

from src.sidmgf_repro.data import compute_ssgsea, dense_x, preprocess, row_normalize, signal_graph, spatial_graph
from src.sidmgf_repro.evaluation import kmeans_cluster, metric_bundle, refine_labels
from src.sidmgf_repro.modeling import train
from src.sidmgf_repro.runtime import ROOT, seed_everything

def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def load_dlpfc_without_labels(sample: str):
    sample_dir = ROOT / "data" / "DLPFC" / sample
    adata = sc.read_visium(sample_dir, count_file="filtered_feature_bc_matrix.h5", load_images=True)
    adata.var_names_make_unique()
    barcode_path = ROOT / "provenance" / "innovation_appnp" / "evaluation_barcodes" / f"DLPFC__{sample}.txt"
    allowed = pd.read_csv(barcode_path, header=None, names=["barcode"])["barcode"].astype(str)
    if not allowed.isin(adata.obs_names).all():
        raise ValueError("frozen evaluation barcode missing from expression")
    return adata[allowed.to_numpy()].copy()


def load_dlpfc_truth_after_training(sample: str, barcodes: pd.Index) -> np.ndarray:
    metadata = pd.read_csv(ROOT / "data" / "DLPFC" / sample / "metadata.tsv", sep="\t")
    metadata = metadata.set_index(metadata["barcode"].astype(str), drop=False)
    return metadata.loc[barcodes, "layer_guess_reordered"].astype(str).to_numpy()


def main() -> None:
    sample = "151507"
    run_id = "gcn_loss_only_151507_formal_seed42"
    run_dir = ROOT / "runs" / "innovation_appnp" / "DLPFC" / sample / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    seed_everything(42)
    adata = preprocess(load_dlpfc_without_labels(sample), log1p=False, n_top_genes=3000)
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    activity = compute_ssgsea(adata, ROOT / "processed" / "pathway_activity" / "repo_default" / "151507.csv", 10)
    spatial_binary = spatial_graph(coords, 300.0)
    signal_binary = signal_graph(activity, 15)
    spatial_norm = row_normalize(spatial_binary + sp.eye(adata.n_obs, dtype=np.float32))
    signal_norm = row_normalize(signal_binary + sp.eye(adata.n_obs, dtype=np.float32))
    config = {
        "hidden1": 128, "hidden2": 64, "dropout": 0.1, "epochs": 500,
        "learning_rate": 0.001, "weight_decay": 0.0005, "zinb_weight": 1.0,
        "structure_weight": 0.1, "target": "scaled_expression", "seed": 42,
        "selection": "loss", "reset_seed_each_epoch": True,
    }
    write_json(run_dir / "config.json", {"method": "GCN_LOSS_ONLY_CONTROL", **config})
    checkpoint = run_dir / "model.pt"
    result = train(
        features_np=dense_x(adata), target_np=dense_x(adata), spatial_adj=spatial_norm,
        signal_adj=signal_norm, spatial_binary=spatial_binary, labels=None, config=config,
        checkpoint_path=checkpoint, history_path=run_dir / "training_log.csv",
    )
    raw = kmeans_cluster(result["embedding"], 7, seed=2020)
    prediction = refine_labels(coords, raw, 20)
    truth = load_dlpfc_truth_after_training(sample, adata.obs_names)
    metrics = metric_bundle(truth, prediction, result["embedding"], spatial_binary)
    lock = json.loads((ROOT / "provenance" / "innovation_appnp" / "baseline_lock.json").read_text(encoding="utf-8"))
    baseline = next(item for item in lock["entries"] if item["dataset"] == "DLPFC" and item["sample"] == sample)
    metrics.update(
        {
            "dataset": "DLPFC", "sample": sample, "platform": "10x_Visium",
            "method": "GCN_LOSS_ONLY_CONTROL", "seed": 42,
            "baseline_ARI": baseline["baseline_ARI"],
            "absolute_ARI_gain": metrics["ARI"] - baseline["baseline_ARI"],
            "training_selection": "loss", "labels_available_to_training": False,
            "best_epoch": result["best_epoch"], "best_loss": result["best_score"],
            "runtime_seconds": result["runtime_seconds"], "peak_RAM_bytes": result["peak_rss_bytes"],
            "peak_VRAM_bytes": result["peak_vram_bytes"], "device": result["device"],
        }
    )
    write_json(run_dir / "metrics.json", metrics)
    pd.DataFrame({"barcode": adata.obs_names, "ground_truth": truth, "prediction_raw": raw, "prediction_primary": prediction}).to_csv(run_dir / "predictions.csv", index=False)
    write_json(run_dir / "resource_usage.json", {"wall_seconds_total": time.perf_counter() - started, **{key: metrics[key] for key in ("runtime_seconds", "peak_RAM_bytes", "peak_VRAM_bytes", "device")}})
    write_json(run_dir / "completion.json", {"status": "completed", "completed_utc": datetime.now(timezone.utc).isoformat(), "label_isolation": "PASS"})
    output = ROOT / "metrics" / "innovation_appnp" / "gcn_loss_only_controls.csv"
    pd.DataFrame([metrics]).to_csv(output, index=False)
    print(json.dumps({"ARI": metrics["ARI"], "gain": metrics["absolute_ARI_gain"], "best_epoch": result["best_epoch"]}))


if __name__ == "__main__":
    main()
