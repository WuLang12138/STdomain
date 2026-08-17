"""Run the development-selected global fixed APPNP on all non-held-out samples."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = [("DLPFC", sample) for sample in ["151507", "151508", "151509", "151510", "151669", "151670", "151671", "151672"]] + [
    ("human_breast_cancer", "human_breast_cancer"), ("STARmap", "STARmap")
]


def main() -> None:
    output = ROOT / "metrics" / "innovation_appnp" / "fixed_appnp_all_trials.csv"
    for dataset, sample in SAMPLES:
        run_id = f"fixed_appnp_{sample}_global_fixed_formal_Ks8_as0p05_Kf8_af0p05_seed42"
        if output.exists() and run_id in set(pd.read_csv(output)["run_id"].astype(str)):
            continue
        command = [
            sys.executable, str(ROOT / "scripts" / "innovation_appnp" / "03b_run_dataset_appnp.py"),
            "--dataset", dataset, "--sample", sample, "--epochs", "500", "--seed", "42",
            "--K-spatial", "8", "--alpha-spatial", "0.05", "--K-signal", "8", "--alpha-signal", "0.05",
            "--method", "FIXED_APPNP", "--run-tag", "global_fixed_formal",
        ]
        subprocess.run(command, cwd=ROOT, check=True)
    frame = pd.read_csv(output)
    formal = frame[frame["run_id"].str.contains("global_fixed_formal", regex=False)]
    heldout = frame[frame["run_id"].str.contains("heldout_global_fixed", regex=False)]
    combined = pd.concat([formal, heldout], ignore_index=True)
    combined.to_csv(ROOT / "metrics" / "innovation_appnp" / "global_fixed_all_labeled.csv", index=False)
    print(combined[["dataset", "sample", "ARI", "baseline_ARI", "absolute_ARI_gain"]].to_string(index=False))


if __name__ == "__main__":
    main()
