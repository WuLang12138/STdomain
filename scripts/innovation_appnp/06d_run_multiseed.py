"""Five-seed technical-stability evaluation of frozen fixed/adaptive methods."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [0, 7, 42, 2020, 2026]
HELD_OUT = [("DLPFC", sample) for sample in ["151673", "151674", "151675", "151676"]] + [("osmFISH", "osmFISH")]


def invoke(dataset: str, sample: str, method: str, seed: int, Ks: int, alphas: float, Kf: int, alphaf: float) -> None:
    command = [
        sys.executable, str(ROOT / "scripts" / "innovation_appnp" / "03b_run_dataset_appnp.py"),
        "--dataset", dataset, "--sample", sample, "--epochs", "500", "--seed", str(seed),
        "--K-spatial", str(Ks), "--alpha-spatial", str(alphas),
        "--K-signal", str(Kf), "--alpha-signal", str(alphaf),
        "--method", method, "--run-tag", "heldout_multiseed",
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    selections = pd.read_csv(ROOT / "provenance" / "innovation_appnp" / "heldout_parameter_selection_before_labels.csv")
    for item in selections.itertuples(index=False):
        for seed in SEEDS:
            if seed == 42:
                continue  # primary seed-42 artifacts already exist and are reused below
            invoke(item.dataset, str(item.sample), "FIXED_APPNP", seed, 8, 0.05, 8, 0.05)
            invoke(
                item.dataset, str(item.sample), "ADAPTIVE_APPNP", seed,
                int(item.K_spatial), float(item.alpha_spatial), int(item.K_signal), float(item.alpha_signal),
            )
    fixed = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "fixed_appnp_all_trials.csv")
    adaptive = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "adaptive_appnp_all_trials.csv")
    fixed = fixed[fixed["run_id"].str.contains("heldout_multiseed|heldout_global_fixed", regex=True)]
    adaptive = adaptive[adaptive["run_id"].str.contains("heldout_multiseed|heldout_frozen_controller", regex=True)]
    fields = ["dataset", "sample", "seed", "ARI", "NMI", "F1_macro_hungarian", "runtime_seconds_training", "peak_VRAM_bytes", "K_spatial", "alpha_spatial", "K_signal", "alpha_signal"]
    fixed = fixed[fields].rename(columns={name: f"fixed_{name}" for name in fields if name not in {"dataset", "sample", "seed"}})
    adaptive = adaptive[fields].rename(columns={name: f"adaptive_{name}" for name in fields if name not in {"dataset", "sample", "seed"}})
    paired = fixed.merge(adaptive, on=["dataset", "sample", "seed"], how="inner")
    paired["adaptive_minus_fixed_ARI"] = paired["adaptive_ARI"] - paired["fixed_ARI"]
    lock = pd.read_csv(ROOT / "provenance" / "innovation_appnp" / "locked_baseline_table.tsv", sep="\t")
    paired = paired.merge(lock[["dataset", "sample", "ARI"]].rename(columns={"ARI": "locked_GCN_ARI"}), on=["dataset", "sample"], how="left")
    paired["fixed_minus_locked_ARI"] = paired["fixed_ARI"] - paired["locked_GCN_ARI"]
    paired["adaptive_minus_locked_ARI"] = paired["adaptive_ARI"] - paired["locked_GCN_ARI"]
    paired["evidence_unit"] = "technical_seed_not_independent_biological_replicate"
    if len(paired) != len(HELD_OUT) * len(SEEDS):
        raise RuntimeError(f"paired seed table incomplete: {len(paired)} rows")
    output = ROOT / "metrics" / "innovation_appnp" / "paired_seed_results.csv"
    paired.to_csv(output, index=False)
    summary = paired.groupby(["dataset", "sample"], as_index=False).agg(
        adaptive_mean_ARI=("adaptive_ARI", "mean"), adaptive_sd_ARI=("adaptive_ARI", "std"),
        fixed_mean_ARI=("fixed_ARI", "mean"), fixed_sd_ARI=("fixed_ARI", "std"),
        mean_adaptive_minus_fixed=("adaptive_minus_fixed_ARI", "mean"),
        mean_adaptive_minus_locked=("adaptive_minus_locked_ARI", "mean"),
    )
    summary.to_csv(ROOT / "metrics" / "innovation_appnp" / "paired_seed_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
