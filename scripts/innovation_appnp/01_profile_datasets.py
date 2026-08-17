"""Generate label-free quality/topology profiles for every locked labeled sample."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import yaml
from sklearn.neighbors import NearestNeighbors

from src.innovation_appnp.dataset_profile import build_dataset_profile
from src.sidmgf_repro.data import dense_x, preprocess, signal_graph, spatial_graph
from src.sidmgf_repro.runtime import ROOT


def frozen_barcodes(dataset: str, sample: str) -> pd.Series:
    path = ROOT / "provenance" / "innovation_appnp" / "evaluation_barcodes" / f"{dataset}__{sample}.txt"
    return pd.read_csv(path, header=None, names=["barcode"])["barcode"].astype(str)


def load_dlpfc(sample: str):
    path = ROOT / "data" / "DLPFC" / sample
    adata = sc.read_visium(path, count_file="filtered_feature_bc_matrix.h5", load_images=True)
    adata.var_names_make_unique()
    return adata[frozen_barcodes("DLPFC", sample).to_numpy()].copy()


def load_standard(spec: dict[str, Any]):
    if spec["kind"] == "visium":
        path = ROOT / "data" / spec["source"]
        adata = sc.read_visium(path, count_file="filtered_feature_bc_matrix.h5", load_images=True)
    else:
        adata = sc.read_h5ad(ROOT / "data" / spec["source"])
    adata.var_names_make_unique()
    return adata[frozen_barcodes(spec["name"], spec["name"]).to_numpy()].copy()


def radius(coordinates: np.ndarray, spec: dict[str, Any] | None) -> float:
    if spec is None or "spatial_radius" in spec:
        return float(300 if spec is None else spec["spatial_radius"])
    k = int(spec["adaptive_spatial_neighbors"])
    distances = NearestNeighbors(n_neighbors=k + 1).fit(coordinates).kneighbors(return_distance=True)[0][:, -1]
    return float(np.quantile(distances, 0.90) * 1.001)


def profile_one(dataset: str, sample: str, platform: str, organism: str, tissue: str, raw, spec=None) -> dict[str, Any]:
    n_genes_raw = int(raw.n_vars)
    raw_counts = raw.X.copy()
    adata = preprocess(raw, log1p=False, n_top_genes=min(3000, raw.n_vars))
    activity_path = ROOT / "processed" / "pathway_activity" / "repo_default" / f"{sample}.csv"
    activity_frame = pd.read_csv(activity_path, index_col=0).loc[adata.obs_names]
    activity = activity_frame.to_numpy(dtype=np.float32)
    coordinates = np.asarray(adata.obsm["spatial"], dtype=float)
    spatial = spatial_graph(coordinates, radius(coordinates, spec))
    signal = signal_graph(activity, 15)
    result = build_dataset_profile(
        raw_counts=raw_counts, filtered_expression=dense_x(adata), n_genes_raw=n_genes_raw,
        n_hvg=adata.n_vars, pathway_activity=activity, spatial_adjacency=spatial,
        signal_adjacency=signal, coordinates=coordinates, platform=platform,
        organism=organism, tissue=tissue,
        spatial_resolution_if_known="55_um_spot" if platform == "10x_Visium" else None,
    )
    result.update({"dataset": dataset, "sample": sample, "labels_accessed": False, "signal_graph_weighted": True})
    output = ROOT / "provenance" / "innovation_appnp" / "dataset_profiles" / dataset / sample / "dataset_quality_profile.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"profiled {dataset}/{sample}: spots={result['n_spots']} genes_raw={result['n_genes_raw']} pathways={result['n_pathways']}", flush=True)
    return result


def main() -> None:
    profiles = []
    for sample in ["151507", "151508", "151509", "151510", "151669", "151670", "151671", "151672", "151673", "151674", "151675", "151676"]:
        profiles.append(profile_one("DLPFC", sample, "10x_Visium", "human", "dorsolateral_prefrontal_cortex", load_dlpfc(sample)))
    common = yaml.safe_load((ROOT / "configs" / "standard_datasets.yaml").read_text(encoding="utf-8"))
    metadata = {
        "human_breast_cancer": ("10x_Visium", "human", "breast_cancer"),
        "STARmap": ("STARmap", "mouse", "mouse_visual_cortex"),
        "osmFISH": ("osmFISH", "mouse", "mouse_somatosensory_cortex"),
    }
    for spec in common["datasets"]:
        platform, organism, tissue = metadata[spec["name"]]
        profiles.append(profile_one(spec["name"], spec["name"], platform, organism, tissue, load_standard(spec), spec))
    output = ROOT / "metrics" / "innovation_appnp" / "dataset_quality_features.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(profiles).to_csv(output, index=False)
    print(f"wrote {len(profiles)} label-free profiles to {output}")


if __name__ == "__main__":
    main()
