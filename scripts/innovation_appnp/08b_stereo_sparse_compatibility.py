"""Full-cell Stereo-seq sparse-APPNP compatibility check without dense decoder."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
import torch
from sklearn.neighbors import NearestNeighbors

from src.innovation_appnp.appnp_encoder import SparseAPPNPPropagation
from src.sidmgf_repro.modeling import to_torch_sparse
from src.sidmgf_repro.runtime import ROOT, seed_everything


def main() -> None:
    seed_everything(42)
    base = ROOT / "data" / "Stereo_seq"
    barcodes = pd.read_csv(base / "used_barcodes_normalized_19109.txt", header=None, names=["label"], dtype=str)
    positions = pd.read_csv(base / "position.tsv", sep="\t", dtype={"label": str}).set_index("label")
    coordinates = positions.loc[barcodes.label, ["x", "y"]].to_numpy(dtype=np.float32)
    neighbors = NearestNeighbors(n_neighbors=16).fit(coordinates).kneighbors(return_distance=False)
    row = np.repeat(np.arange(len(coordinates)), 15)
    col = neighbors[:, 1:16].reshape(-1)
    graph = sp.csr_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(len(row) // 15, len(row) // 15))
    graph = graph.maximum(graph.T)
    normalized = graph + sp.eye(graph.shape[0], dtype=np.float32)
    normalized = sp.diags(1.0 / np.asarray(normalized.sum(1)).ravel()).dot(normalized).tocsr()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    initial = torch.randn(len(coordinates), 64, device=device)
    adjacency = to_torch_sparse(normalized, device)
    started = time.perf_counter()
    with torch.no_grad():
        output = SparseAPPNPPropagation(K=16, alpha=0.1).to(device)(initial, adjacency)
        torch.cuda.synchronize(device) if device.type == "cuda" else None
    elapsed = time.perf_counter() - started
    result = {
        "dataset": "Stereo_seq", "n_cells": len(coordinates), "embedding_dimensions": 64,
        "graph_edges_undirected_storage": int(graph.nnz), "K": 16, "alpha": 0.1,
        "device": str(device), "runtime_seconds": elapsed,
        "peak_VRAM_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "RAM_bytes_after": int(psutil.Process().memory_info().rss), "output_finite": bool(torch.isfinite(output).all()),
        "propagation_adjacency_layout": str(adjacency.layout), "propagation_adjacency_densified": False,
        "dense_decoder_executed": False,
        "interpretation": "Full 19,109-cell sparse propagation is compatible; known dense decoder remains out of scope and was not executed.",
    }
    output_dir = ROOT / "provenance" / "innovation_appnp"
    (output_dir / "stereo_sparse_compatibility.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame([result]).to_csv(ROOT / "metrics" / "innovation_appnp" / "stereo_sparse_compatibility.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
