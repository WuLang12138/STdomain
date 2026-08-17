"""Apply the frozen controller to development samples for the full 12-slice table."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.innovation_appnp.adaptive_controller import AdaptivePropagationController
from src.sidmgf_repro.runtime import ROOT

DEVELOPMENT = [("DLPFC", sample) for sample in ["151507", "151508", "151509", "151510", "151669", "151670", "151671", "151672"]] + [
    ("human_breast_cancer", "human_breast_cancer"), ("STARmap", "STARmap")
]


def main() -> None:
    state = json.loads((ROOT / "models" / "innovation_appnp" / "adaptive_controller.json").read_text(encoding="utf-8"))
    controller = AdaptivePropagationController.from_state(state)
    output = ROOT / "metrics" / "innovation_appnp" / "adaptive_appnp_all_trials.csv"
    selections = []
    for dataset, sample in DEVELOPMENT:
        profile = json.loads((ROOT / "provenance" / "innovation_appnp" / "dataset_profiles" / dataset / sample / "dataset_quality_profile.json").read_text(encoding="utf-8"))
        explanation = controller.explain(profile)
        p = explanation["parameters"]
        selections.append({"dataset": dataset, "sample": sample, **p, **{key: value for key, value in explanation.items() if key != "parameters"}, "held_out": False})
        run_id = f"adaptive_appnp_{sample}_development_frozen_controller_Ks{p['K_spatial']}_as{p['alpha_spatial']}_Kf{p['K_signal']}_af{p['alpha_signal']}_seed42".replace(".", "p")
        if output.exists() and run_id in set(pd.read_csv(output)["run_id"].astype(str)):
            continue
        command = [
            sys.executable, "-m", "scripts.innovation_appnp.03b_run_dataset_appnp",
            "--dataset", dataset, "--sample", sample, "--epochs", "500", "--seed", "42",
            "--K-spatial", str(p["K_spatial"]), "--alpha-spatial", str(p["alpha_spatial"]),
            "--K-signal", str(p["K_signal"]), "--alpha-signal", str(p["alpha_signal"]),
            "--method", "ADAPTIVE_APPNP", "--run-tag", "development_frozen_controller",
        ]
        subprocess.run(command, cwd=ROOT, check=True)
    pd.DataFrame(selections).to_csv(ROOT / "provenance" / "innovation_appnp" / "development_controller_selections.csv", index=False)
    frame = pd.read_csv(output)
    development = frame[frame["run_id"].str.contains("development_frozen_controller", regex=False)]
    heldout = frame[frame["run_id"].str.contains("heldout_frozen_controller", regex=False)]
    combined = pd.concat([development, heldout], ignore_index=True)
    combined.to_csv(ROOT / "metrics" / "innovation_appnp" / "adaptive_all_labeled_seed42.csv", index=False)
    print(combined[["dataset", "sample", "ARI", "baseline_ARI", "absolute_ARI_gain"]].to_string(index=False))


if __name__ == "__main__":
    main()
