"""Label-isolated adapters that reproduce each locked encoder input pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.sidmgf_repro.runtime import ROOT, patch_threadpoolctl

patch_threadpoolctl()
import scanpy as sc  # noqa: E402

from src.sidmgf_repro.data import (  # noqa: E402
    compute_r_gsva,
    compute_ssgsea,
    counts_x,
    dense_x,
    preprocess,
    row_normalize,
    signal_graph,
    spatial_graph,
)


@dataclass
class PreparedDataset:
    dataset: str
    sample: str
    platform: str
    source_track: str
    barcodes: pd.Index
    coordinates: np.ndarray
    features: np.ndarray
    target: np.ndarray
    activity: np.ndarray
    spatial_binary: sp.spmatrix
    signal_binary: sp.spmatrix
    spatial_normalized: sp.spmatrix
    signal_normalized: sp.spmatrix
    baseline: dict[str, Any]


def baseline_lock() -> dict[str, Any]:
    return json.loads((ROOT / "provenance" / "innovation_appnp" / "baseline_lock.json").read_text(encoding="utf-8"))


def baseline_entry(dataset: str, sample: str) -> dict[str, Any]:
    return next(item for item in baseline_lock()["entries"] if item["dataset"] == dataset and item["sample"] == sample)


def frozen_barcodes(dataset: str, sample: str) -> pd.Series:
    path = ROOT / "provenance" / "innovation_appnp" / "evaluation_barcodes" / f"{dataset}__{sample}.txt"
    return pd.read_csv(path, header=None, names=["barcode"])["barcode"].astype(str)


def standard_specs() -> dict[str, dict[str, Any]]:
    import yaml

    value = yaml.safe_load((ROOT / "configs" / "standard_datasets.yaml").read_text(encoding="utf-8"))
    return {item["name"]: item for item in value["datasets"]}


def _raw_label_free(dataset: str, sample: str):
    barcodes = frozen_barcodes(dataset, sample)
    if dataset == "DLPFC":
        path = ROOT / "data" / "DLPFC" / sample
        adata = sc.read_visium(path, count_file="filtered_feature_bc_matrix.h5", load_images=True)
    else:
        spec = standard_specs()[dataset]
        if spec["kind"] == "visium":
            path = ROOT / "data" / spec["source"]
            adata = sc.read_visium(path, count_file="filtered_feature_bc_matrix.h5", load_images=True)
        else:
            adata = sc.read_h5ad(ROOT / "data" / spec["source"])
    adata.var_names_make_unique()
    missing = barcodes[~barcodes.isin(adata.obs_names)]
    if len(missing):
        raise ValueError(f"{dataset}/{sample}: {len(missing)} frozen barcodes absent")
    adata = adata[barcodes.to_numpy()].copy()
    # Strip every observation column, including annotations, before returning
    # anything to preprocessing, graph construction, or model training.
    adata.obs = pd.DataFrame(index=adata.obs_names.copy())
    return adata


def prepare_dataset(dataset: str, sample: str) -> PreparedDataset:
    baseline = baseline_entry(dataset, sample)
    source = str(baseline["source_encoder_track"])
    raw = _raw_label_free(dataset, sample)
    log1p = bool(baseline["preprocessing_config"].get("log1p", source == "paper_description"))
    adata = preprocess(raw, log1p=log1p, n_top_genes=min(3000, raw.n_vars))
    if dataset == "DLPFC":
        minimum = int(baseline["pathway_config"].get("min_size", 10))
        gene_sets = None
    else:
        spec = standard_specs()[dataset]
        minimum = int(spec["pathway_min_size"])
        gene_sets = ROOT / "data" / "kegg" / ("gene_sets.gmt" if spec["species"] == "human" else "gene_sets_mmu.gmt")
    cache = ROOT / "processed" / "pathway_activity" / source / sample
    if source == "paper_description":
        activity = compute_r_gsva(adata, cache.with_suffix(".h5"), 1, gene_sets=gene_sets, min_size=minimum)
    else:
        activity = compute_ssgsea(adata, cache.with_suffix(".csv"), 10, gene_sets=gene_sets, min_size=minimum)
    coordinates = np.asarray(adata.obsm["spatial"], dtype=float)
    graph_config = baseline["graph_config"]
    spatial_binary = spatial_graph(coordinates, float(graph_config["spatial_radius"]))
    signal_binary = signal_graph(activity, min(int(graph_config["signal_k"]), adata.n_obs - 1))
    spatial_normalized = row_normalize(spatial_binary + sp.eye(adata.n_obs, dtype=np.float32))
    signal_normalized = row_normalize(signal_binary + sp.eye(adata.n_obs, dtype=np.float32))
    features = dense_x(adata)
    target = counts_x(adata) if source == "paper_description" else features
    return PreparedDataset(
        dataset=dataset, sample=sample, platform=str(baseline["platform"]), source_track=source,
        barcodes=adata.obs_names.copy(), coordinates=coordinates, features=features, target=target,
        activity=activity, spatial_binary=spatial_binary, signal_binary=signal_binary,
        spatial_normalized=spatial_normalized, signal_normalized=signal_normalized, baseline=baseline,
    )


def labels_after_training(dataset: str, sample: str, barcodes: pd.Index) -> np.ndarray:
    if dataset == "DLPFC":
        frame = pd.read_csv(ROOT / "data" / "DLPFC" / sample / "metadata.tsv", sep="\t")
        frame = frame.set_index(frame["barcode"].astype(str), drop=False)
        return frame.loc[barcodes, "layer_guess_reordered"].astype(str).to_numpy()
    spec = standard_specs()[dataset]
    if spec["kind"] == "visium":
        frame = pd.read_csv(ROOT / "data" / spec["source"] / "metadata.tsv", sep="\t").set_index("ID")
        return frame.loc[barcodes, spec["label_column"]].astype(str).to_numpy()
    adata = sc.read_h5ad(ROOT / "data" / spec["source"])
    return adata.obs.loc[barcodes, spec["label_column"]].astype(str).to_numpy()
