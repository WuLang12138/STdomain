"""Author-model training with auditable compatibility fixes and checkpoints."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import scipy.sparse as sp
import torch
import torch.nn as nn

from .runtime import ROOT, patch_threadpoolctl, seed_everything

patch_threadpoolctl()

from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402


VENDOR = ROOT / "vendor" / "SIDMGF"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
from model import SiDMGF as author_sidmgf  # noqa: E402


class NoAttentionSiDMGF(author_sidmgf.SiDMGF):
    """Ablation with a fixed equal-weight mean replacing learned attention."""

    def forward(self, x: torch.Tensor, adj_s: torch.Tensor, adj_f: torch.Tensor):
        h_s = self.GCN_S(x, adj_s)
        h_f = self.GCN_F(x, adj_f)
        h = (h_s + h_f) / 2.0
        h = self.dropout(h)
        h = self.MLP(h)
        recon_adj = self.structure_decoder(h)
        pi, disp, mean = self.omics_decoder(h, adj_s)
        attention = torch.full((x.shape[0], 2, 1), 0.5, dtype=h.dtype, device=h.device)
        return h, recon_adj, pi, disp, mean, attention


def to_torch_sparse(matrix: sp.spmatrix, device: torch.device) -> torch.Tensor:
    coo = matrix.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    values = torch.from_numpy(coo.data)
    return torch.sparse_coo_tensor(indices, values, coo.shape, device=device).coalesce()


def zinb_loss(target: torch.Tensor, mean: torch.Tensor, disp: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
    """Device-safe equivalent of the vendor ZINB implementation."""

    eps = 1e-10
    theta = torch.clamp(disp, max=1e6)
    mean = torch.clamp(mean, min=1e-5, max=1e6)
    t1 = torch.lgamma(theta + eps) + torch.lgamma(target + 1.0) - torch.lgamma(target + theta + eps)
    t2 = (theta + target) * torch.log1p(mean / (theta + eps)) + target * (
        torch.log(theta + eps) - torch.log(mean + eps)
    )
    nb_case = t1 + t2 - torch.log(1.0 - pi + eps)
    zero_nb = torch.pow(theta / (theta + mean + eps), theta)
    zero_case = -torch.log(pi + (1.0 - pi) * zero_nb + eps)
    result = torch.where(target < 1e-8, zero_case, nb_case)
    result = torch.nan_to_num(result, nan=1e6, posinf=1e6, neginf=1e6)
    return result.mean()


def structure_loss(reconstructed: torch.Tensor, graph_nei: torch.Tensor) -> torch.Tensor:
    n = graph_nei.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=graph_nei.device)
    positives = graph_nei[mask].sum()
    total = mask.sum()
    negatives = total - positives
    pos_weight = torch.clamp(negatives / (positives + 1e-8), max=100.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    return criterion(reconstructed, graph_nei.float())[mask].mean()


def _config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def train(
    *,
    features_np: np.ndarray,
    target_np: np.ndarray,
    spatial_adj: sp.spmatrix,
    signal_adj: sp.spmatrix,
    spatial_binary: sp.spmatrix,
    labels: np.ndarray | None,
    config: dict[str, Any],
    checkpoint_path: Path,
    history_path: Path,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(config["seed"])
    seed_everything(seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    features = torch.from_numpy(features_np.astype(np.float32, copy=False)).to(device)
    target = torch.from_numpy(target_np.astype(np.float32, copy=False)).to(device)
    spatial = to_torch_sparse(spatial_adj, device)
    signal = to_torch_sparse(signal_adj, device)
    graph_nei = torch.from_numpy(spatial_binary.toarray().astype(np.float32)).to(device)

    model_class = NoAttentionSiDMGF if config.get("variant") == "no_attention" else author_sidmgf.SiDMGF
    model = model_class(
        nfeat=features.shape[1],
        nhid1=int(config["hidden1"]),
        nhid2=int(config["hidden2"]),
        dropout=float(config["dropout"]),
    ).to(device)
    optimizer = torch.optim.NAdam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    epochs = int(config["epochs"])
    start_epoch = 1
    best_score = -math.inf if config["selection"] == "ari" else math.inf
    best_epoch = 0
    best_embedding: np.ndarray | None = None
    best_mean: np.ndarray | None = None
    best_attention: np.ndarray | None = None
    best_clusters: np.ndarray | None = None
    history: list[dict[str, Any]] = []
    config_hash = _config_hash(config)

    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if state.get("config_hash") == config_hash:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start_epoch = int(state["epoch"]) + 1
            best_score = float(state["best_score"])
            best_epoch = int(state["best_epoch"])
            best_embedding = state.get("best_embedding")
            best_mean = state.get("best_mean")
            best_attention = state.get("best_attention")
            best_clusters = state.get("best_clusters")
            history = state.get("history", [])
            print(f"resuming checkpoint at epoch {start_epoch}", flush=True)

    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        if config.get("reset_seed_each_epoch", False):
            seed_everything(seed)
        epoch_start = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        embedding, reconstructed, pi, disp, mean, attention = model(features, spatial, signal)
        loss_zinb = zinb_loss(target, mean, disp, pi)
        loss_structure = structure_loss(reconstructed, graph_nei)
        total = float(config["zinb_weight"]) * loss_zinb + float(config["structure_weight"]) * loss_structure
        total.backward()
        optimizer.step()

        emb_cpu = embedding.detach().cpu().numpy()
        ari = math.nan
        clusters: np.ndarray | None = None
        if config["selection"] == "ari":
            if labels is None:
                raise ValueError("ARI selection requires evaluation labels")
            clusters = KMeans(n_clusters=len(np.unique(labels))).fit(emb_cpu).labels_
            ari = float(adjusted_rand_score(labels, clusters))
            selected = ari > best_score
            score = ari
        else:
            score = float(total.detach().cpu())
            selected = score < best_score

        if selected:
            best_score = score
            best_epoch = epoch
            best_embedding = emb_cpu.copy()
            best_mean = mean.detach().cpu().numpy().copy()
            best_attention = attention.detach().cpu().numpy().copy()
            best_clusters = None if clusters is None else clusters.copy()

        peak_rss = max(peak_rss, process.memory_info().rss)
        row = {
            "epoch": epoch,
            "total_loss": float(total.detach().cpu()),
            "zinb_loss": float(loss_zinb.detach().cpu()),
            "structure_loss": float(loss_structure.detach().cpu()),
            "ari": ari,
            "selected": selected,
            "epoch_seconds": time.perf_counter() - epoch_start,
            "rss_bytes": process.memory_info().rss,
            "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0,
        }
        history.append(row)
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(
                f"epoch={epoch:03d}/{epochs} loss={row['total_loss']:.5f} "
                f"ari={ari:.5f} best_epoch={best_epoch}",
                flush=True,
            )
            _write_history(history_path, history)

        if epoch % 25 == 0 or epoch == epochs:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            # Write checkpoints atomically so an external timeout cannot leave a
            # partially serialized file that prevents the next resume.
            checkpoint_tmp = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
            torch.save(
                {
                    "config_hash": config_hash,
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "best_embedding": best_embedding,
                    "best_mean": best_mean,
                    "best_attention": best_attention,
                    "best_clusters": best_clusters,
                    "history": history,
                },
                checkpoint_tmp,
            )
            checkpoint_tmp.replace(checkpoint_path)

    if best_embedding is None or best_mean is None or best_attention is None:
        raise RuntimeError("training did not produce a valid selected state")
    current_runtime = time.perf_counter() - started
    prior_runtime = float(sum(float(row.get("epoch_seconds", 0.0)) for row in history[: max(0, start_epoch - 1)]))
    runtime = prior_runtime + current_runtime
    return {
        "embedding": best_embedding,
        "mean": best_mean,
        "attention": best_attention,
        "clusters": best_clusters,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "runtime_seconds": runtime,
        "peak_rss_bytes": int(peak_rss),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "device": str(device),
        "history": history,
    }
