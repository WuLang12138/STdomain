"""Replay held-out checkpoints and quantify each sparse propagation step."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.innovation_appnp.data_adapter import prepare_dataset
from src.innovation_appnp.model import APPNPSiDMGF
from src.innovation_appnp.propagation_diagnostics import embedding_diagnostics
from src.sidmgf_repro.modeling import to_torch_sparse
from src.sidmgf_repro.runtime import ROOT


def main() -> None:
    primary = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "heldout_primary_results.csv")
    rows: list[dict[str, object]] = []
    for selected in primary.itertuples(index=False):
        candidates = list((ROOT / "runs" / "innovation_appnp" / selected.dataset / str(selected.sample)).glob(
            f"adaptive_appnp_{selected.sample}_heldout_frozen_controller_*_seed42"
        ))
        if len(candidates) != 1:
            raise RuntimeError(f"expected one primary run for {selected.dataset}/{selected.sample}, found {len(candidates)}")
        run_dir = candidates[0]
        config = __import__("yaml").safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        prepared = prepare_dataset(selected.dataset, str(selected.sample))
        training = config["training"]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = APPNPSiDMGF(
            nfeat=prepared.features.shape[1], nhid1=training["hidden1"], nhid2=training["hidden2"],
            dropout=training["dropout"], K_spatial=training["K_spatial"], alpha_spatial=training["alpha_spatial"],
            K_signal=training["K_signal"], alpha_signal=training["alpha_signal"], propagation_dropout=0.0,
        ).to(device)
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device, weights_only=True))
        model.eval()
        features = torch.from_numpy(prepared.features.astype(np.float32, copy=False)).to(device)
        logs = pd.read_csv(run_dir / "training_log.csv")
        metric = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        best = logs.iloc[int(metric["best_epoch"]) - 1]
        with torch.no_grad():
            for graph_name, encoder, scipy_adj, binary_adj, K, alpha in [
                ("spatial", model.APPNP_S, prepared.spatial_normalized, prepared.spatial_binary, training["K_spatial"], training["alpha_spatial"]),
                ("signal", model.APPNP_F, prepared.signal_normalized, prepared.signal_binary, training["K_signal"], training["alpha_signal"]),
            ]:
                adjacency = to_torch_sparse(scipy_adj, device)
                h0 = encoder.fc2(torch.relu(encoder.fc1(features)))
                current = h0
                for step in range(int(K) + 1):
                    array = current.detach().cpu().numpy()
                    diagnostic = embedding_diagnostics(
                        array, binary_adj, n_clusters=int(config["clustering"]["n_clusters"]),
                        clustering_seed=int(config["clustering"].get("seed", 42)),
                    )
                    rows.append({
                        "dataset": selected.dataset, "sample": str(selected.sample), "run_id": run_dir.name,
                        "graph": graph_name, "step": step, "K_selected": K, "alpha_selected": alpha,
                        **diagnostic,
                        "reconstruction_metric_scope": "final_loss_selected_fused_checkpoint",
                        "final_total_loss": float(best.total_loss), "final_zinb_loss": float(best.zinb_loss),
                        "final_structure_loss": float(best.structure_loss),
                        "labels_used_for_diagnostics": False,
                    })
                    if step < int(K):
                        current = (1.0 - float(alpha)) * torch.sparse.mm(adjacency, current) + float(alpha) * h0
        print(f"diagnosed {selected.dataset}/{selected.sample}", flush=True)
    output = ROOT / "metrics" / "innovation_appnp" / "propagation_dynamics.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
