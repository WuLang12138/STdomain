"""Post-primary label-guided oracle upper bounds for held-out gap analysis."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HELD_OUT = [("DLPFC", sample) for sample in ["151673", "151674", "151675", "151676"]] + [("osmFISH", "osmFISH")]
K_VALUES = [4, 8, 12, 16]
ALPHAS = [0.05, 0.10, 0.20]


def invoke(dataset: str, sample: str, K: int, alpha: float, epochs: int, tag: str) -> None:
    command = [
        sys.executable, str(ROOT / "scripts" / "innovation_appnp" / "03b_run_dataset_appnp.py"),
        "--dataset", dataset, "--sample", sample, "--epochs", str(epochs), "--seed", "42",
        "--K-spatial", str(K), "--alpha-spatial", str(alpha), "--K-signal", str(K), "--alpha-signal", str(alpha),
        "--method", "ORACLE_APPNP", "--run-tag", tag, "--ari-guided-parameters",
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    history_path = ROOT / "metrics" / "innovation_appnp" / "oracle_appnp_all_trials.csv"
    for dataset, sample in HELD_OUT:
        for K in K_VALUES:
            for alpha in ALPHAS:
                run_id = f"oracle_appnp_{sample}_heldout_oracle_screen_e100_Ks{K}_as{alpha}_Kf{K}_af{alpha}_seed42".replace(".", "p")
                if history_path.exists() and run_id in set(pd.read_csv(history_path)["run_id"].astype(str)):
                    continue
                invoke(dataset, sample, K, alpha, 100, "heldout_oracle_screen_e100")
    selections = []
    for dataset, sample in HELD_OUT:
        history = pd.read_csv(history_path)
        screen = history[(history["dataset"] == dataset) & (history["sample"].astype(str) == sample) & history["run_id"].str.contains("heldout_oracle_screen_e100", regex=False)]
        screen = screen.sort_values(["ARI", "NMI"], ascending=False)
        for row in screen.head(2).itertuples(index=False):
            invoke(dataset, sample, int(row.K_spatial), float(row.alpha_spatial), 500, "heldout_oracle_formal")
        history = pd.read_csv(history_path)
        formal = history[(history["dataset"] == dataset) & (history["sample"].astype(str) == sample) & history["run_id"].str.contains("heldout_oracle_formal", regex=False)]
        selected = formal.sort_values(["ARI", "NMI"], ascending=False).iloc[0].to_dict()
        selections.append(selected)
    output = ROOT / "metrics" / "innovation_appnp" / "heldout_oracle_selections.csv"
    pd.DataFrame(selections).to_csv(output, index=False)
    adaptive = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "heldout_primary_results.csv")
    oracle = pd.DataFrame(selections)[["dataset", "sample", "ARI", "K_spatial", "alpha_spatial", "K_signal", "alpha_signal"]].rename(columns={"ARI": "oracle_APPNP_ARI"})
    gap = adaptive.merge(oracle, on=["dataset", "sample"], suffixes=("", "_oracle"))
    gap["oracle_minus_adaptive"] = gap["oracle_APPNP_ARI"] - gap["adaptive_APPNP_ARI"]
    gap.to_csv(ROOT / "metrics" / "innovation_appnp" / "oracle_gap_analysis.csv", index=False)
    (output.with_suffix(".json")).write_text(json.dumps({"post_primary": True, "label_guided_oracle_only": True, "controller_unchanged": True, "selections": selections}, indent=2, default=str), encoding="utf-8")
    print(gap[["dataset", "sample", "adaptive_APPNP_ARI", "oracle_APPNP_ARI", "oracle_minus_adaptive"]].to_string(index=False))


if __name__ == "__main__":
    main()
