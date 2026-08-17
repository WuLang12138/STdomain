"""SRT_di-aligned APPNP/GCN models and explicitly separated selection modes.

This module reproduces the implementation choices in ``SRT_di`` without
changing the frozen innovation implementation.  In particular, APPNP uses
``nn.Linear`` predictors, no epoch-wise seed reset by default, and raw KMeans
with ``n_init=20`` for the diagnostic ARI-selected protocol.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import psutil
import scipy.sparse as sp
import torch
import torch.nn as nn

from src.sidmgf_repro.modeling import structure_loss, to_torch_sparse, zinb_loss
from src.sidmgf_repro.runtime import ROOT, patch_threadpoolctl, seed_everything

patch_threadpoolctl()
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score  # noqa: E402

from .appnp_encoder import SparseAPPNPEncoder

VENDOR = ROOT / "vendor" / "SIDMGF"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from model.decoders import CosineDecoder, OmicsDecoder  # noqa: E402
from model.encoder import GCNEncoder  # noqa: E402
from model.layers import Attention  # noqa: E402


SelectionMode = Literal["ari_oracle", "loss"]
EncoderType = Literal["appnp", "gcn"]


class SRTAlignedSiDMGF(nn.Module):
    """SiDMGF with either the original GCN or SRT_di-style sparse APPNP."""

    def __init__(
        self,
        nfeat: int,
        nhid1: int,
        nhid2: int,
        dropout: float,
        *,
        encoder_type: EncoderType,
        K_spatial: int = 20,
        alpha_spatial: float = 0.1,
        K_signal: int = 20,
        alpha_signal: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder_type = encoder_type
        if encoder_type == "appnp":
            self.encoder_spatial = SparseAPPNPEncoder(
                nfeat,
                nhid1,
                nhid2,
                dropout,
                K_spatial,
                alpha_spatial,
                linear_style="torch",
            )
            self.encoder_signal = SparseAPPNPEncoder(
                nfeat,
                nhid1,
                nhid2,
                dropout,
                K_signal,
                alpha_signal,
                linear_style="torch",
            )
        elif encoder_type == "gcn":
            self.encoder_spatial = GCNEncoder(nfeat, nhid1, nhid2, dropout)
            self.encoder_signal = GCNEncoder(nfeat, nhid1, nhid2, dropout)
        else:
            raise ValueError("encoder_type must be 'appnp' or 'gcn'")

        self.ATT = Attention(nhid2)
        self.MLP = nn.Sequential(nn.Linear(nhid2, nhid2))
        self.omics_decoder = OmicsDecoder(nfeat, nhid1, nhid2)
        self.structure_decoder = CosineDecoder()
        self.dropout = nn.Dropout(p=dropout)
        self.last_h_spatial: torch.Tensor | None = None
        self.last_h_signal: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, adj_s: torch.Tensor, adj_f: torch.Tensor):
        h_s = self.encoder_spatial(x, adj_s)
        h_f = self.encoder_signal(x, adj_f)
        self.last_h_spatial = h_s
        self.last_h_signal = h_f
        fused, attention = self.ATT(torch.stack((h_s, h_f), dim=1))
        fused = self.MLP(self.dropout(fused))
        reconstructed = self.structure_decoder(fused)
        pi, disp, mean = self.omics_decoder(fused, adj_s)
        return fused, reconstructed, pi, disp, mean, attention


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def _cluster_quality(embedding: np.ndarray, prediction: np.ndarray) -> tuple[float, float]:
    unique = np.unique(prediction)
    if unique.size < 2 or unique.size >= embedding.shape[0]:
        return math.nan, math.nan
    try:
        sc_score = float(silhouette_score(embedding, prediction))
    except Exception:
        sc_score = math.nan
    try:
        db_score = float(davies_bouldin_score(embedding, prediction))
    except Exception:
        db_score = math.nan
    return sc_score, db_score


def train_srt_aligned(
    *,
    features_np: np.ndarray,
    target_np: np.ndarray,
    spatial_adj: sp.spmatrix,
    signal_adj: sp.spmatrix,
    spatial_binary: sp.spmatrix,
    config: dict[str, Any],
    history_path: Path,
    checkpoint_path: Path,
    labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train an SRT-aligned model.

    ``ari_oracle`` deliberately accepts labels and is never a label-free result.
    ``loss`` rejects labels during fitting and leaves them for post-training
    evaluation in the runner.
    """

    selection: SelectionMode = str(config["selection"])  # type: ignore[assignment]
    encoder_type: EncoderType = str(config["encoder_type"])  # type: ignore[assignment]
    if selection not in {"ari_oracle", "loss"}:
        raise ValueError("selection must be 'ari_oracle' or 'loss'")
    if selection == "ari_oracle" and labels is None:
        raise ValueError("ari_oracle selection requires labels")
    if selection == "loss" and labels is not None:
        raise ValueError("loss-selected training must not receive labels")

    seed = int(config["seed"])
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    features = torch.from_numpy(features_np.astype(np.float32, copy=False)).to(device)
    target = torch.from_numpy(target_np.astype(np.float32, copy=False)).to(device)
    spatial = to_torch_sparse(spatial_adj, device)
    signal = to_torch_sparse(signal_adj, device)
    graph_nei = torch.from_numpy(spatial_binary.toarray().astype(np.float32)).to(device)
    model = SRTAlignedSiDMGF(
        nfeat=features.shape[1],
        nhid1=int(config["hidden1"]),
        nhid2=int(config["hidden2"]),
        dropout=float(config["dropout"]),
        encoder_type=encoder_type,
        K_spatial=int(config.get("K_spatial", 20)),
        alpha_spatial=float(config.get("alpha_spatial", 0.1)),
        K_signal=int(config.get("K_signal", 20)),
        alpha_signal=float(config.get("alpha_signal", 0.1)),
    ).to(device)
    optimizer = torch.optim.NAdam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    best_score = -math.inf if selection == "ari_oracle" else math.inf
    best: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    start_epoch = 1
    config_hash = _config_hash(config)
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if saved.get("config_hash") == config_hash:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            best = saved.get("best")
            best_score = float(saved["best_score"])
            history = saved.get("history", [])
            start_epoch = int(saved["epoch"]) + 1
            print(f"resuming SRT-aligned checkpoint at epoch {start_epoch}", flush=True)

    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()
    epochs = int(config["epochs"])
    n_clusters = int(config["n_clusters"])
    kmeans_seed = int(config.get("kmeans_seed", seed))
    kmeans_n_init = int(config.get("kmeans_n_init", 20))
    compute_epoch_quality = bool(config.get("compute_epoch_quality", False))

    for epoch in range(start_epoch, epochs + 1):
        if bool(config.get("reset_seed_each_epoch", False)):
            seed_everything(seed)
        epoch_started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        fused, reconstructed, pi, disp, mean, attention = model(features, spatial, signal)
        loss_zinb = zinb_loss(target, mean, disp, pi)
        loss_structure = structure_loss(reconstructed, graph_nei)
        total = float(config["zinb_weight"]) * loss_zinb + float(config["structure_weight"]) * loss_structure
        total.backward()
        optimizer.step()

        embedding = fused.detach().cpu().numpy()
        loss_value = float(total.detach().cpu())
        prediction: np.ndarray | None = None
        ari = math.nan
        sc_score = math.nan
        db_score = math.nan
        if selection == "ari_oracle":
            prediction = KMeans(
                n_clusters=n_clusters,
                n_init=kmeans_n_init,
                random_state=kmeans_seed,
            ).fit_predict(embedding)
            ari = float(adjusted_rand_score(labels, prediction))
            if compute_epoch_quality:
                sc_score, db_score = _cluster_quality(embedding, prediction)
            score = ari
            selected = score > best_score
        else:
            score = loss_value
            selected = score < best_score

        if selected:
            best_score = score
            best = {
                "score": score,
                "epoch": epoch,
                "loss": loss_value,
                "zinb_loss": float(loss_zinb.detach().cpu()),
                "structure_loss": float(loss_structure.detach().cpu()),
                "ARI": ari,
                "SC": sc_score,
                "DB": db_score,
                "prediction": None if prediction is None else prediction.copy(),
                # Clone on the current device.  Moving every newly improved
                # loss checkpoint to host memory serialized the GPU hundreds
                # of times and changed no scientific result.  Conversion to
                # portable CPU tensors happens once after training.
                "H_spatial": model.last_h_spatial.detach().clone(),
                "H_signal": model.last_h_signal.detach().clone(),
                "H_fused": fused.detach().clone(),
                "attention": attention.detach().clone(),
                "mean": mean.detach().clone(),
                "model_state": {name: value.detach().clone() for name, value in model.state_dict().items()},
            }

        peak_rss = max(peak_rss, process.memory_info().rss)
        row = {
            "epoch": epoch,
            "loss": loss_value,
            "zinb_loss": float(loss_zinb.detach().cpu()),
            "structure_loss": float(loss_structure.detach().cpu()),
            "ARI": ari,
            "SC": sc_score,
            "DB": db_score,
            "selected": selected,
            "selection": selection,
            "epoch_seconds": time.perf_counter() - epoch_started,
            "rss_bytes": process.memory_info().rss,
            "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0,
        }
        history.append(row)
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(
                f"epoch={epoch:03d}/{epochs} encoder={encoder_type} loss={loss_value:.6f} "
                f"ari={ari:.6f} best_epoch={best['epoch'] if best else 0}",
                flush=True,
            )
            _write_csv(history_path, history)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
            torch.save(
                {
                    "config_hash": config_hash,
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_score": best_score,
                    "best": best,
                    "history": history,
                },
                tmp,
            )
            tmp.replace(checkpoint_path)

    if best is None:
        raise RuntimeError("SRT-aligned training produced no selected checkpoint")
    prior_runtime = sum(float(row.get("epoch_seconds", 0.0)) for row in history[: max(0, start_epoch - 1)])
    runtime = prior_runtime + time.perf_counter() - started
    portable_best = dict(best)
    for name in ("H_spatial", "H_signal", "H_fused", "attention", "mean"):
        portable_best[name] = best[name].detach().cpu()
    portable_best["model_state"] = {
        name: value.detach().cpu() for name, value in best["model_state"].items()
    }
    return {
        **portable_best,
        "history": history,
        "runtime_seconds": runtime,
        "peak_rss_bytes": int(peak_rss),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "device": str(device),
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "adjacency_layouts": {"spatial": str(spatial.layout), "signal": str(signal.layout)},
    }
