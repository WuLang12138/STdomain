"""Resource-bounded APPNP oracle landscapes for predeclared development samples."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# DLPFC donor_1/2 plus two cross-platform development datasets. 151507 already
# has the full 40-point landscape; the remaining datasets use the preregistered
# informative subgrid to fit the first controller without touching held-out data.
DEVELOPMENT = [
    ("DLPFC", sample) for sample in ["151508", "151509", "151510", "151669", "151670", "151671", "151672"]
] + [("human_breast_cancer", "human_breast_cancer"), ("STARmap", "STARmap")]
K_VALUES = [4, 8, 12, 16]
ALPHAS = [0.05, 0.10, 0.20]


def invoke(dataset: str, sample: str, K: int, alpha: float, epochs: int, tag: str) -> None:
    command = [
        sys.executable, str(ROOT / "scripts" / "innovation_appnp" / "03b_run_dataset_appnp.py"),
        "--dataset", dataset, "--sample", sample, "--epochs", str(epochs), "--seed", "42",
        "--K-spatial", str(K), "--alpha-spatial", str(alpha),
        "--K-signal", str(K), "--alpha-signal", str(alpha),
        "--method", "ORACLE_APPNP", "--run-tag", tag, "--ari-guided-parameters",
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    history_path = ROOT / "metrics" / "innovation_appnp" / "oracle_appnp_all_trials.csv"
    for dataset, sample in DEVELOPMENT:
        for K in K_VALUES:
            for alpha in ALPHAS:
                run_id = f"oracle_appnp_{sample}_dev_screen_e100_Ks{K}_as{alpha}_Kf{K}_af{alpha}_seed42".replace(".", "p")
                if history_path.exists() and run_id in set(pd.read_csv(history_path)["run_id"].astype(str)):
                    continue
                invoke(dataset, sample, K, alpha, 100, "dev_screen_e100")
    history = pd.read_csv(history_path)
    selections = []
    for dataset, sample in DEVELOPMENT:
        rows = history[(history["dataset"] == dataset) & (history["sample"].astype(str) == sample) & history["run_id"].str.contains("dev_screen_e100", regex=False)]
        rows = rows.sort_values(["ARI", "NMI"], ascending=False)
        for top in rows.head(2).itertuples(index=False):
            invoke(dataset, sample, int(top.K_spatial), float(top.alpha_spatial), 500, "dev_oracle_formal")
        history = pd.read_csv(history_path)
        formal = history[(history["dataset"] == dataset) & (history["sample"].astype(str) == sample) & history["run_id"].str.contains("dev_oracle_formal", regex=False)]
        formal = formal.sort_values(["ARI", "NMI"], ascending=False)
        selected = formal.iloc[0].to_dict()
        selections.append(selected)
    output = ROOT / "metrics" / "innovation_appnp" / "development_oracle_selections.csv"
    pd.DataFrame(selections).to_csv(output, index=False)
    (output.with_suffix(".json")).write_text(json.dumps({"selection": "ARI-guided development oracle", "heldout_used": False, "selections": selections}, indent=2, default=str), encoding="utf-8")
    print(pd.DataFrame(selections)[["dataset", "sample", "ARI", "K_spatial", "alpha_spatial"]].to_string(index=False))


if __name__ == "__main__":
    main()
