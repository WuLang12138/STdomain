"""Read-only checkpoint/inference regression checks for selected locked GCN baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from src.sidmgf_repro.data import load_dlpfc, preprocess, spatial_graph
from src.sidmgf_repro.evaluation import kmeans_cluster, metric_bundle, refine_labels
from src.sidmgf_repro.runtime import ROOT


def checkpoint_embedding(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    embedding = np.asarray(state["best_embedding"], dtype=np.float32)
    clusters = state.get("best_clusters")
    return embedding, None if clusters is None else np.asarray(clusters).astype(str)


def dlpfc(sample: str, *, target: bool) -> dict[str, object]:
    adata = preprocess(load_dlpfc(sample), log1p=False, n_top_genes=3000)
    coordinates = np.asarray(adata.obsm["spatial"], dtype=float)
    truth = adata.obs["ground_truth"].astype(str).to_numpy()
    checkpoint = ROOT / "checkpoints" / "repo_default" / ("151507_latest.pt" if sample == "151507" else f"DLPFC_all/{sample}.pt")
    embedding, stored_clusters = checkpoint_embedding(checkpoint)
    if target:
        raw = kmeans_cluster(embedding, len(np.unique(truth)), seed=2020)
    elif stored_clusters is not None:
        raw = stored_clusters
    else:
        raw = kmeans_cluster(embedding, len(np.unique(truth)))
    prediction = refine_labels(coordinates, raw, 20)
    metrics = metric_bundle(truth, prediction, embedding, spatial_graph(coordinates, 300.0))
    expected_file = ROOT / ("runs/paper_target/151507/paper_target_151507_bounded_search/metrics.json" if target else f"runs/repo_default/DLPFC_all/{sample}/repo_default_DLPFC_{sample}_seed42/metrics.json")
    expected = json.loads(expected_file.read_text(encoding="utf-8"))
    return {
        "dataset": "DLPFC", "sample": sample, "mode": "checkpoint_embedding_inference",
        "expected_ARI": expected["ARI"], "observed_ARI": metrics["ARI"],
        "absolute_delta": metrics["ARI"] - expected["ARI"],
        "passed": abs(metrics["ARI"] - expected["ARI"]) <= 1e-12,
    }


def starmap() -> dict[str, object]:
    # The frozen target is KMeans(seed=2020)+refinement10 on the loss-selected
    # paper-description checkpoint embedding. Prediction coordinates/truth are
    # read from its immutable target file to avoid duplicating data adapters.
    checkpoint = ROOT / "checkpoints" / "paper_description" / "STARmap" / "latest.pt"
    embedding, _ = checkpoint_embedding(checkpoint)
    target_file = ROOT / "runs" / "paper_target" / "STARmap" / "paper_target_STARmap_bounded" / "predictions.tsv"
    frame = pd.read_csv(target_file, sep="\t")
    # Recover the identical coordinates without accessing labels during model inference.
    import scanpy as sc

    adata = sc.read_h5ad(ROOT / "data" / "STARmap" / "STARmap_20180505_BY3_1k.h5ad")
    if "spatial" in adata.obsm:
        coordinates = np.asarray(adata.obsm["spatial"], dtype=float)
    else:
        coordinate_columns = [name for name in ("x", "y", "X", "Y") if name in adata.obs]
        coordinates = adata.obs[coordinate_columns[:2]].to_numpy(dtype=float)
    raw = kmeans_cluster(embedding, 7, seed=2020)
    prediction = refine_labels(coordinates, raw, 10)
    truth = frame["ground_truth"].astype(str).to_numpy()
    # Spatial radius was frozen at 814.0126639671959.
    metrics = metric_bundle(truth, prediction, embedding, spatial_graph(coordinates, 814.0126639671959))
    expected = json.loads((target_file.parent / "metrics.json").read_text(encoding="utf-8"))
    return {
        "dataset": "STARmap", "sample": "STARmap", "mode": "checkpoint_embedding_inference",
        "expected_ARI": expected["ARI"], "observed_ARI": metrics["ARI"],
        "absolute_delta": metrics["ARI"] - expected["ARI"],
        "passed": abs(metrics["ARI"] - expected["ARI"]) <= 1e-12,
    }


def main() -> None:
    rows = [dlpfc("151507", target=True), dlpfc("151508", target=False), starmap()]
    if not all(bool(row["passed"]) for row in rows):
        raise RuntimeError(f"locked GCN regression failed: {rows}")
    output = ROOT / "provenance" / "innovation_appnp" / "baseline_regression_smoke.tsv"
    pd.DataFrame(rows).to_csv(output, sep="\t", index=False)
    report = ROOT / "reports" / "innovation_appnp" / "01_baseline_regression_smoke.md"
    report.write_text(
        "# Locked GCN checkpoint/inference regression\n\n"
        "The innovation branch loaded the frozen checkpoints/embeddings read-only and reran the locked clustering inference.\n\n"
        + pd.DataFrame(rows).to_csv(sep="|", index=False)
        + "\nAll three required smoke cases passed exactly.\n",
        encoding="utf-8",
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
