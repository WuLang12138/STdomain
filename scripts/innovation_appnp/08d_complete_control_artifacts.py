"""Normalize the one GCN fair-control run to the innovation run contract."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import torch
import yaml

from src.sidmgf_repro.runtime import ROOT


def main() -> None:
    run = ROOT / "runs" / "innovation_appnp" / "DLPFC" / "151507" / "gcn_loss_only_151507_formal_seed42"
    old = json.loads((run / "config.json").read_text(encoding="utf-8"))
    (run / "config.yaml").write_text(yaml.safe_dump(old, sort_keys=False), encoding="utf-8")
    active = json.loads((ROOT / "state" / "active_environment.json").read_text(encoding="utf-8"))
    (run / "environment.json").write_text(json.dumps({"selected_environment": active["selected_environment"], "python_version": active["python_version"], "torch_version": torch.__version__, "new_dependencies_added": []}, indent=2), encoding="utf-8")
    source_profile = ROOT / "provenance" / "innovation_appnp" / "dataset_profiles" / "DLPFC" / "151507" / "dataset_quality_profile.json"
    shutil.copyfile(source_profile, run / "dataset_profile.json")
    state = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    embedding = torch.from_numpy(np.asarray(state["best_embedding"], dtype=np.float32))
    # The legacy fair-control trainer did not expose branch embeddings. Preserve
    # explicit NaN placeholders instead of pretending the fused embedding was a branch.
    placeholder = torch.full_like(embedding, float("nan"))
    torch.save(placeholder, run / "Hs.pt"); torch.save(placeholder, run / "Ha.pt"); torch.save(embedding, run / "H_fused.pt")
    history = pd.read_csv(run / "training_log.csv")
    pd.DataFrame({
        "epoch": history.epoch, "graph": "not_applicable_GCN_control", "step": np.nan,
        "mean_l2_norm": np.nan, "mean_cosine_to_h0": np.nan, "mean_cosine_to_previous": np.nan,
        "note": "APPNP propagation dynamics not applicable to GCN fair control",
    }).to_csv(run / "propagation_dynamics.csv", index=False)
    completion = json.loads((run / "completion.json").read_text(encoding="utf-8"))
    completion.update({"required_artifacts_complete": True, "branch_embedding_placeholders": "NaN; not captured by legacy fair-control trainer"})
    (run / "completion.json").write_text(json.dumps(completion, indent=2), encoding="utf-8")
    print("GCN fair-control contract normalized")


if __name__ == "__main__":
    main()
