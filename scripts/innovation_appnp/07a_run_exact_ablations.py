"""Execute exact 500-epoch held-out A2/A3/A5/A6 ablation runs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def invoke(dataset: str, sample: str, Ks: int, alphas: float, Kf: int, alphaf: float, code: str) -> None:
    command = [
        sys.executable, str(ROOT / "scripts" / "innovation_appnp" / "03b_run_dataset_appnp.py"),
        "--dataset", dataset, "--sample", sample, "--epochs", "500", "--seed", "42",
        "--K-spatial", str(Ks), "--alpha-spatial", str(alphas),
        "--K-signal", str(Kf), "--alpha-signal", str(alphaf),
        "--method", "ADAPTIVE_APPNP", "--run-tag", f"ablation_{code}",
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    selections = pd.read_csv(ROOT / "provenance" / "innovation_appnp" / "heldout_parameter_selection_before_labels.csv")
    output = ROOT / "metrics" / "innovation_appnp" / "adaptive_appnp_all_trials.csv"
    for row in selections.itertuples(index=False):
        variants = {
            "A2": (int(row.K_spatial), 0.05, int(row.K_signal), 0.05),
            "A3": (8, float(row.alpha_spatial), 8, float(row.alpha_signal)),
            # Graph-specific label-free ablations: spatial uses the adaptive
            # choice while signal remains the global fixed parameter.
            "A5": (int(row.K_spatial), 0.05, 8, 0.05),
            "A6": (int(row.K_spatial), float(row.alpha_spatial), 8, 0.05),
        }
        for code, parameters in variants.items():
            run_id = (
                f"adaptive_appnp_{row.sample}_ablation_{code}_Ks{parameters[0]}_as{parameters[1]}_"
                f"Kf{parameters[2]}_af{parameters[3]}_seed42"
            ).replace(".", "p")
            if output.exists() and run_id in set(pd.read_csv(output)["run_id"].astype(str)):
                continue
            invoke(row.dataset, str(row.sample), *parameters, code)
    frame = pd.read_csv(output)
    exact = frame[frame["run_id"].str.contains("ablation_A[2356]", regex=True)]
    exact.to_csv(ROOT / "metrics" / "innovation_appnp" / "exact_ablation_trials.csv", index=False)
    print(exact.groupby(exact["run_id"].str.extract(r"ablation_(A[2356])")[0])["ARI"].agg(["count", "mean"]).to_string())


if __name__ == "__main__":
    main()
