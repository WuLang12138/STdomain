"""Data loading, preprocessing, pathway activity and graph construction."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .runtime import ROOT, patch_threadpoolctl

patch_threadpoolctl()

import scanpy as sc  # noqa: E402
from sklearn.neighbors import NearestNeighbors, kneighbors_graph  # noqa: E402


def load_dlpfc(sample: str = "151507") -> Any:
    sample_dir = ROOT / "data" / "DLPFC" / str(sample)
    adata = sc.read_visium(
        path=sample_dir,
        count_file="filtered_feature_bc_matrix.h5",
        load_images=True,
    )
    adata.var_names_make_unique()
    metadata = pd.read_csv(sample_dir / "metadata.tsv", sep="\t")
    if "barcode" not in metadata:
        raise ValueError("metadata.tsv does not contain barcode")
    metadata = metadata.set_index(metadata["barcode"].astype(str), drop=False)
    missing = adata.obs_names.difference(metadata.index)
    if len(missing):
        raise ValueError(f"metadata missing {len(missing)} expression barcodes")
    metadata = metadata.loc[adata.obs_names]
    adata.obs["ground_truth"] = metadata["layer_guess_reordered"].astype(object).values
    adata.obs["sample"] = str(sample)
    adata.obs["annotated"] = adata.obs["ground_truth"].notna().values
    adata = adata[adata.obs["annotated"]].copy()
    adata.obs["ground_truth"] = adata.obs["ground_truth"].astype("category")
    return adata


def load_dlpfc_151507() -> Any:
    return load_dlpfc("151507")


def preprocess(adata: Any, *, log1p: bool, n_top_genes: int = 3000) -> Any:
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=n_top_genes)
    adata = adata[:, adata.var["highly_variable"]].copy()
    adata.layers["counts"] = adata.X.copy()
    counts = np.asarray(adata.layers["counts"].sum(axis=1)).ravel().astype(np.float64)
    median = float(np.median(counts[counts > 0]))
    adata.obs["size_factor"] = counts / median
    sc.pp.normalize_total(adata, target_sum=1e4)
    if log1p:
        sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=False, max_value=10)
    if sp.issparse(adata.X):
        adata.X = adata.X.astype(np.float32)
    else:
        adata.X = np.asarray(adata.X, dtype=np.float32)
    return adata


def dense_x(adata: Any) -> np.ndarray:
    value = adata.X.toarray() if sp.issparse(adata.X) else adata.X
    return np.asarray(value, dtype=np.float32)


def counts_x(adata: Any) -> np.ndarray:
    value = adata.layers["counts"].toarray() if sp.issparse(adata.layers["counts"]) else adata.layers["counts"]
    return np.asarray(value, dtype=np.float32)


def compute_ssgsea(
    adata: Any,
    output: Path,
    threads: int = 10,
    *,
    gene_sets: Path | None = None,
    min_size: int = 10,
    max_size: int = 500,
) -> np.ndarray:
    output.parent.mkdir(parents=True, exist_ok=True)
    meta_path = output.with_suffix(".meta.json")
    if output.exists() and meta_path.exists():
        cached = pd.read_csv(output, index_col=0)
        cached = cached.loc[adata.obs_names]
        return cached.to_numpy(dtype=np.float32)

    import gseapy as gp

    expr = pd.DataFrame(
        dense_x(adata).T,
        index=adata.var_names.astype(str),
        columns=adata.obs_names.astype(str),
    )
    gene_sets = gene_sets or (ROOT / "data" / "kegg" / "gene_sets.gmt")
    result = gp.ssgsea(
        data=expr,
        gene_sets=str(gene_sets),
        outdir=None,
        sample_norm_method="rank",
        min_size=min_size,
        max_size=max_size,
        processes=threads,
        no_plot=True,
        seed=42,
        verbose=True,
    )
    activity = result.res2d.pivot(index="Name", columns="Term", values="NES")
    activity = activity.loc[adata.obs_names].astype("float32")
    activity.to_csv(output)
    meta_path.write_text(
        json.dumps(
            {
                "method": "gseapy.ssgsea",
                "sample_norm_method": "rank",
                "gene_sets": str(gene_sets),
                "min_size": min_size,
                "max_size": max_size,
                "spots": activity.shape[0],
                "pathways": activity.shape[1],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return activity.to_numpy(dtype=np.float32)


def _r_environment(prefix: Path) -> dict[str, str]:
    env = os.environ.copy()
    r_temp = ROOT / "tmp" / "r_temp"
    r_temp.mkdir(parents=True, exist_ok=True)
    paths = [
        prefix / "Library" / "bin",
        prefix / "Lib" / "R" / "bin" / "x64",
        prefix / "Lib" / "R" / "bin",
        prefix / "Scripts",
        prefix,
    ]
    env["PATH"] = os.pathsep.join(map(str, paths)) + os.pathsep + env.get("PATH", "")
    env["R_HOME"] = str(prefix / "Lib" / "R")
    env["R_USER"] = str(r_temp)
    env["TMPDIR"] = str(r_temp)
    env["TEMP"] = str(r_temp)
    env["TMP"] = str(r_temp)
    return env


def compute_r_gsva(
    adata: Any,
    output: Path,
    threads: int = 1,
    *,
    gene_sets: Path | None = None,
    min_size: int = 10,
    max_size: int = 500,
) -> np.ndarray:
    """Run paper-described R/GSVA Poisson activity with an HDF5 bridge."""

    output.parent.mkdir(parents=True, exist_ok=True)
    meta_path = output.with_suffix(".meta.json")
    if output.exists() and meta_path.exists():
        with h5py.File(output, "r") as handle:
            scores = handle["scores"][:]
            spots = [x.decode() if isinstance(x, bytes) else str(x) for x in handle["spots"][:]]
            pathways = [x.decode() if isinstance(x, bytes) else str(x) for x in handle["pathways"][:]]
        if scores.shape == (len(spots), len(pathways)):
            spot_by_pathway = scores
        elif scores.shape == (len(pathways), len(spots)):
            spot_by_pathway = scores.T
        else:
            raise ValueError(f"cached GSVA shape {scores.shape} is inconsistent with {len(spots)} spots and {len(pathways)} pathways")
        frame = pd.DataFrame(spot_by_pathway, index=spots, columns=pathways)
        return frame.loc[adata.obs_names].to_numpy(dtype=np.float32)

    input_path = output.with_name(output.stem + "_input.h5")
    with h5py.File(input_path, "w") as handle:
        handle.create_dataset("expression", data=dense_x(adata).T, compression="gzip", compression_opts=1)
        handle.create_dataset("genes", data=np.asarray(adata.var_names.astype(str), dtype="S"))
        handle.create_dataset("spots", data=np.asarray(adata.obs_names.astype(str), dtype="S"))

    prefix = Path(sys.prefix)
    rscript = prefix / "Lib" / "R" / "bin" / "Rscript.exe"
    log_path = output.with_suffix(".log")
    gene_sets = gene_sets or (ROOT / "data" / "kegg" / "gene_sets.gmt")
    cmd = [
        str(rscript),
        str(ROOT / "scripts" / "07_compute_gsva.R"),
        str(input_path),
        str(gene_sets),
        str(output),
        str(log_path),
        str(threads),
        str(min_size),
        str(max_size),
    ]
    completed = subprocess.run(
        cmd,
        env=_r_environment(prefix),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=7200,
        check=False,
    )
    if completed.returncode != 0 or not output.exists():
        raise RuntimeError(
            f"R/GSVA failed with code {completed.returncode}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    with h5py.File(output, "r") as handle:
        scores = handle["scores"][:]
        spots = [x.decode() if isinstance(x, bytes) else str(x) for x in handle["spots"][:]]
        pathways = [x.decode() if isinstance(x, bytes) else str(x) for x in handle["pathways"][:]]
    meta_path.write_text(
        json.dumps(
            {
                "method": "R GSVA",
                "kcdf": "Poisson",
                "gene_sets": str(gene_sets),
                "min_size": min_size,
                "max_size": max_size,
                "spots": len(spots),
                "pathways": len(pathways),
                "r_stdout": completed.stdout,
                "r_stderr": completed.stderr,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if scores.shape == (len(spots), len(pathways)):
        spot_by_pathway = scores
    elif scores.shape == (len(pathways), len(spots)):
        spot_by_pathway = scores.T
    else:
        raise ValueError(f"GSVA shape {scores.shape} is inconsistent with {len(spots)} spots and {len(pathways)} pathways")
    frame = pd.DataFrame(spot_by_pathway, index=spots, columns=pathways)
    return frame.loc[adata.obs_names].to_numpy(dtype=np.float32)


def spatial_graph(coords: np.ndarray, radius: float) -> sp.coo_matrix:
    neighbors = NearestNeighbors(radius=radius, metric="euclidean").fit(coords)
    _, indices = neighbors.radius_neighbors(coords, return_distance=True)
    row = np.repeat(np.arange(coords.shape[0]), [len(x) for x in indices])
    col = np.concatenate(indices)
    keep = row != col
    adj = sp.coo_matrix(
        (np.ones(int(keep.sum()), dtype=np.float32), (row[keep], col[keep])),
        shape=(coords.shape[0], coords.shape[0]),
    )
    adj = adj.maximum(adj.T).tocoo()
    adj.setdiag(0)
    adj.eliminate_zeros()
    return adj.astype(np.float32)


def signal_graph(activity: np.ndarray, k: int) -> sp.coo_matrix:
    adj = kneighbors_graph(activity, k, mode="distance", metric="cosine", include_self=False).tocoo()
    adj.data = 1.0 - adj.data
    adj = adj.maximum(adj.T).tocoo()
    adj.setdiag(0)
    adj.eliminate_zeros()
    return adj.astype(np.float32)


def row_normalize(adj: sp.spmatrix) -> sp.coo_matrix:
    rowsum = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.zeros_like(rowsum, dtype=np.float32)
    nonzero = rowsum != 0
    inv[nonzero] = 1.0 / rowsum[nonzero]
    return sp.diags(inv).dot(adj).tocoo().astype(np.float32)


def graph_stats(adj: sp.spmatrix) -> dict[str, float | int]:
    degree = np.asarray(adj.astype(bool).sum(axis=1)).ravel()
    return {
        "nodes": int(adj.shape[0]),
        "directed_nnz": int(adj.nnz),
        "undirected_edges": int(adj.nnz // 2),
        "mean_degree": float(degree.mean()),
        "median_degree": float(np.median(degree)),
        "min_degree": int(degree.min()),
        "max_degree": int(degree.max()),
        "isolated_nodes": int((degree == 0).sum()),
        "isolated_ratio": float((degree == 0).mean()),
    }
