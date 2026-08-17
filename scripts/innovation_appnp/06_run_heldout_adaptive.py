"""Select parameters label-free, then run fixed/adaptive held-out evaluation."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.innovation_appnp.adaptive_controller import AdaptivePropagationController
from src.sidmgf_repro.runtime import ROOT

HELD_OUT = [
    ("DLPFC", "151673"), ("DLPFC", "151674"), ("DLPFC", "151675"), ("DLPFC", "151676"),
    ("osmFISH", "osmFISH"),
]


def run(dataset: str, sample: str, method: str, Ks: int, alphas: float, Kf: int, alphaf: float, tag: str) -> None:
    command = [
        sys.executable, str(ROOT / "scripts" / "innovation_appnp" / "03b_run_dataset_appnp.py"),
        "--dataset", dataset, "--sample", sample, "--epochs", "500", "--seed", "42",
        "--K-spatial", str(Ks), "--alpha-spatial", str(alphas),
        "--K-signal", str(Kf), "--alpha-signal", str(alphaf),
        "--method", method, "--run-tag", tag,
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    state_path = ROOT / "models" / "innovation_appnp" / "adaptive_controller.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state["status"] != "FROZEN_BEFORE_HELDOUT":
        raise RuntimeError("controller is not frozen")
    controller = AdaptivePropagationController.from_state(state)
    selection_rows = []
    for dataset, sample in HELD_OUT:
        profile_path = ROOT / "provenance" / "innovation_appnp" / "dataset_profiles" / dataset / sample / "dataset_quality_profile.json"
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        explanation = controller.explain(profile)
        parameters = explanation["parameters"]
        selection_rows.append(
            {
                "selected_utc": datetime.now(timezone.utc).isoformat(), "dataset": dataset, "sample": sample,
                **parameters, **{key: value for key, value in explanation.items() if key != "parameters"},
                "ground_truth_loaded": False, "ARI_loaded": False, "controller_state": state_path.relative_to(ROOT).as_posix(),
            }
        )
    selections = pd.DataFrame(selection_rows)
    evidence = ROOT / "provenance" / "innovation_appnp" / "heldout_parameter_selection_before_labels.csv"
    selections.to_csv(evidence, index=False)
    # File is durable before any runner reaches its post-training evaluation stage.
    for row in selection_rows:
        run(row["dataset"], row["sample"], "FIXED_APPNP", 8, 0.05, 8, 0.05, "heldout_global_fixed")
        run(row["dataset"], row["sample"], "ADAPTIVE_APPNP", row["K_spatial"], row["alpha_spatial"], row["K_signal"], row["alpha_signal"], "heldout_frozen_controller")
    fixed = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "fixed_appnp_all_trials.csv")
    adaptive = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "adaptive_appnp_all_trials.csv")
    fixed = fixed[fixed["run_id"].str.contains("heldout_global_fixed", regex=False)]
    adaptive = adaptive[adaptive["run_id"].str.contains("heldout_frozen_controller", regex=False)]
    comparison = fixed[["dataset", "sample", "ARI", "baseline_ARI", "absolute_ARI_gain"]].rename(columns={"ARI": "fixed_APPNP_ARI", "absolute_ARI_gain": "fixed_gain"}).merge(
        adaptive[["dataset", "sample", "ARI", "absolute_ARI_gain", "K_spatial", "alpha_spatial", "K_signal", "alpha_signal"]].rename(columns={"ARI": "adaptive_APPNP_ARI", "absolute_ARI_gain": "adaptive_gain"}),
        on=["dataset", "sample"], how="inner",
    )
    comparison.to_csv(ROOT / "metrics" / "innovation_appnp" / "heldout_primary_results.csv", index=False)
    print(comparison.to_string(index=False))
    print(json.dumps({"heldout_macro_fixed_gain": comparison["fixed_gain"].mean(), "heldout_macro_adaptive_gain": comparison["adaptive_gain"].mean(), "controller_modified_after_selection": False}))


if __name__ == "__main__":
    main()
