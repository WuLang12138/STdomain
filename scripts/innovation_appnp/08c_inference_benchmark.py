"""Benchmark final held-out APPNP inference and sparse propagation separately."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch

from src.innovation_appnp.data_adapter import prepare_dataset
from src.innovation_appnp.model import APPNPSiDMGF
from src.sidmgf_repro.modeling import to_torch_sparse
from src.sidmgf_repro.runtime import ROOT


def main() -> None:
    held = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "heldout_primary_results.csv")
    rows = []
    for selected in held.itertuples(index=False):
        run_dir = next((ROOT / "runs" / "innovation_appnp" / selected.dataset / str(selected.sample)).glob(f"adaptive_appnp_{selected.sample}_heldout_frozen_controller_*_seed42"))
        import yaml
        config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        training = config["training"]
        prepared = prepare_dataset(selected.dataset, str(selected.sample))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = APPNPSiDMGF(
            nfeat=prepared.features.shape[1], nhid1=training["hidden1"], nhid2=training["hidden2"], dropout=training["dropout"],
            K_spatial=training["K_spatial"], alpha_spatial=training["alpha_spatial"],
            K_signal=training["K_signal"], alpha_signal=training["alpha_signal"], propagation_dropout=0.0,
        ).to(device)
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device, weights_only=True))
        model.eval()
        x = torch.from_numpy(prepared.features.astype(np.float32, copy=False)).to(device)
        spatial = to_torch_sparse(prepared.spatial_normalized, device)
        signal = to_torch_sparse(prepared.signal_normalized, device)
        torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
        with torch.no_grad():
            _ = model(x, spatial, signal)
            torch.cuda.synchronize(device) if device.type == "cuda" else None
            started = time.perf_counter()
            for _ in range(5):
                _ = model(x, spatial, signal)
            torch.cuda.synchronize(device) if device.type == "cuda" else None
            inference_seconds = (time.perf_counter() - started) / 5
            h0s = model.APPNP_S.fc2(torch.relu(model.APPNP_S.fc1(x)))
            h0f = model.APPNP_F.fc2(torch.relu(model.APPNP_F.fc1(x)))
            started = time.perf_counter()
            for _ in range(20):
                _ = model.APPNP_S.propagation(h0s, spatial)
                _ = model.APPNP_F.propagation(h0f, signal)
            torch.cuda.synchronize(device) if device.type == "cuda" else None
            propagation_seconds = (time.perf_counter() - started) / 20
        resources = json.loads((run_dir / "resource_usage.json").read_text(encoding="utf-8"))
        resources.update({"inference_seconds_mean_5": inference_seconds, "dual_sparse_propagation_seconds_mean_20": propagation_seconds, "inference_peak_VRAM_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0})
        (run_dir / "resource_usage.json").write_text(json.dumps(resources, indent=2), encoding="utf-8")
        rows.append({"dataset": selected.dataset, "sample": str(selected.sample), "inference_seconds": inference_seconds, "dual_sparse_propagation_seconds": propagation_seconds, "inference_peak_VRAM_bytes": resources["inference_peak_VRAM_bytes"], "device": str(device)})
        print(f"benchmarked {selected.dataset}/{selected.sample}", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "metrics" / "innovation_appnp" / "inference_propagation_benchmark.csv", index=False)


if __name__ == "__main__":
    main()
