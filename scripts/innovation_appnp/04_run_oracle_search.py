"""Bounded shared-parameter oracle APPNP screen followed by full-budget confirmation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default="151507")
    parser.add_argument("--screen-epochs", type=int, default=100)
    parser.add_argument("--formal-epochs", type=int, default=500)
    parser.add_argument("--confirm-top", type=int, default=4)
    return parser.parse_args()


def invoke(sample: str, K: int, alpha: float, epochs: int, tag: str) -> None:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "innovation_appnp" / "03_run_fixed_appnp.py"),
        "--sample", sample,
        "--epochs", str(epochs),
        "--K-spatial", str(K), "--alpha-spatial", str(alpha),
        "--K-signal", str(K), "--alpha-signal", str(alpha),
        "--run-tag", tag,
        "--method", "ORACLE_APPNP",
        "--ari-guided-parameters",
    ]
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"oracle trial failed: K={K} alpha={alpha} epochs={epochs}")


def main() -> None:
    args = arguments()
    space = yaml.safe_load((ROOT / "configs" / "innovation_appnp" / "search_space.yaml").read_text(encoding="utf-8"))
    history_path = ROOT / "metrics" / "innovation_appnp" / "oracle_appnp_trials.csv"
    for K in space["coarse"]["K"]:
        for alpha in space["coarse"]["alpha"]:
            tag = f"oracle_coarse_e{args.screen_epochs}"
            run_id = f"oracle_appnp_{args.sample}_{tag}_Ks{K}_as{alpha}_Kf{K}_af{alpha}_seed42".replace(".", "p")
            if history_path.exists() and run_id in set(pd.read_csv(history_path)["run_id"].astype(str)):
                print(f"reuse {run_id}", flush=True)
                continue
            invoke(args.sample, int(K), float(alpha), args.screen_epochs, tag)

    history = pd.read_csv(history_path)
    coarse_tag = f"oracle_coarse_e{args.screen_epochs}"
    coarse = history[(history["sample"].astype(str) == str(args.sample)) & history["run_id"].str.contains(coarse_tag, regex=False)].copy()
    coarse = coarse.sort_values(["ARI", "NMI"], ascending=False)
    if len(coarse) != len(space["coarse"]["K"]) * len(space["coarse"]["alpha"]):
        raise RuntimeError(f"incomplete coarse landscape: {len(coarse)} trials")
    top = coarse.drop_duplicates(["K_spatial", "alpha_spatial"]).head(args.confirm_top)
    for row in top.itertuples(index=False):
        invoke(args.sample, int(row.K_spatial), float(row.alpha_spatial), args.formal_epochs, "oracle_formal")

    history = pd.read_csv(history_path)
    formal = history[(history["sample"].astype(str) == str(args.sample)) & history["run_id"].str.contains("oracle_formal", regex=False)].copy()
    formal = formal.sort_values(["ARI", "NMI"], ascending=False)
    selected = formal.iloc[0].to_dict()
    landscape_dir = ROOT / "metrics" / "innovation_appnp"
    coarse.to_csv(landscape_dir / f"oracle_landscape_DLPFC_{args.sample}.csv", index=False)
    selection = {
        "dataset": "DLPFC", "sample": str(args.sample), "selection": "label-guided oracle diagnostic upper bound",
        "coarse_trials": int(len(coarse)), "formal_confirmations": int(len(formal)),
        "selected": selected, "selected_by": "highest formal ARI then NMI",
        "is_adaptive_result": False, "is_blind_result": False,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (landscape_dir / f"oracle_selection_DLPFC_{args.sample}.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps({"coarse_trials": len(coarse), "formal": len(formal), "selected_ARI": selected["ARI"], "K": selected["K_spatial"], "alpha": selected["alpha_spatial"]}))


if __name__ == "__main__":
    main()
