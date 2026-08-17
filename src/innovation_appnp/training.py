"""Label-isolated APPNP-SiDMGF training and artifact capture."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import scipy.sparse as sp
import torch

from src.sidmgf_repro.modeling import structure_loss, to_torch_sparse, zinb_loss
from src.sidmgf_repro.runtime import seed_everything

from .model import APPNPSiDMGF


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def train_appnp(
    *,
    features_np: np.ndarray,
    target_np: np.ndarray,
    spatial_adj: sp.spmatrix,
    signal_adj: sp.spmatrix,
    spatial_binary: sp.spmatrix,
    config: dict[str, Any],
    training_log_path: Path,
    propagation_log_path: Path,
) -> dict[str, Any]:
    """Train without accepting labels, annotations, ARI, or a label callback."""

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
    model = APPNPSiDMGF(
        nfeat=features.shape[1],
        nhid1=int(config["hidden1"]),
        nhid2=int(config["hidden2"]),
        dropout=float(config["dropout"]),
        K_spatial=int(config["K_spatial"]),
        alpha_spatial=float(config["alpha_spatial"]),
        K_signal=int(config["K_signal"]),
        alpha_signal=float(config["alpha_signal"]),
        propagation_dropout=float(config.get("propagation_dropout", 0.0)),
    ).to(device)
    optimizer = torch.optim.NAdam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_arrays: dict[str, np.ndarray] | None = None
    history: list[dict[str, Any]] = []
    dynamics: list[dict[str, Any]] = []
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()
    for epoch in range(1, int(config["epochs"]) + 1):
        if bool(config.get("reset_seed_each_epoch", True)):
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
        loss_value = float(total.detach().cpu())
        selected = loss_value < best_loss
        if selected:
            best_loss = loss_value
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_arrays = {
                "H_spatial": model.last_h_spatial.detach().cpu().clone(),
                "H_signal": model.last_h_signal.detach().cpu().clone(),
                "H_fused": fused.detach().cpu().clone(),
                "attention": attention.detach().cpu().clone(),
            }
        peak_rss = max(peak_rss, process.memory_info().rss)
        history.append(
            {
                "epoch": epoch,
                "total_loss": loss_value,
                "zinb_loss": float(loss_zinb.detach().cpu()),
                "structure_loss": float(loss_structure.detach().cpu()),
                "selected_by_loss": selected,
                "epoch_seconds": time.perf_counter() - epoch_started,
                "rss_bytes": process.memory_info().rss,
                "vram_allocated_bytes": int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0,
            }
        )
        for graph, encoder in (("spatial", model.APPNP_S), ("signal", model.APPNP_F)):
            for item in encoder.propagation.last_diagnostics:
                dynamics.append({"epoch": epoch, "graph": graph, **item.__dict__})
        if epoch == 1 or epoch % 25 == 0 or epoch == int(config["epochs"]):
            print(f"epoch={epoch:03d}/{config['epochs']} loss={loss_value:.6f} best_epoch={best_epoch}", flush=True)
            _write_csv(training_log_path, history)
            _write_csv(propagation_log_path, dynamics)

    if best_state is None or best_arrays is None:
        raise RuntimeError("APPNP training produced no finite loss-selected state")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        fused, _, _, _, _, attention = model(features, spatial, signal)
        best_arrays = {
            "H_spatial": model.last_h_spatial.detach().cpu().clone(),
            "H_signal": model.last_h_signal.detach().cpu().clone(),
            "H_fused": fused.detach().cpu().clone(),
            "attention": attention.detach().cpu().clone(),
        }
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    return {
        "model_state": best_state,
        **best_arrays,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "history": history,
        "propagation_dynamics": dynamics,
        "runtime_seconds": time.perf_counter() - started,
        "peak_rss_bytes": int(peak_rss),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "device": str(device),
        "parameter_count": int(parameter_count),
        "adjacency_layouts": {"spatial": str(spatial.layout), "signal": str(signal.layout)},
    }
