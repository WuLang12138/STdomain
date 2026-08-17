"""Aggregate every retained SRT-aligned run without dropping failed settings."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RUN_ROOT = ROOT / "runs" / "innovation_appnp" / "srt_aligned"
OUT_ROOT = ROOT / "metrics" / "innovation_appnp" / "srt_aligned"


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for metrics_path in sorted(RUN_ROOT.glob("*/*/*/metrics.json")):
        row = json.loads(metrics_path.read_text(encoding="utf-8"))
        if "run_tag" not in row:
            run_name = metrics_path.parent.name
            prefix = f"srt_aligned_{row['encoder_type']}_{row['sample']}_"
            suffix = f"_{row['selection']}_Ks"
            if run_name.startswith(prefix) and suffix in run_name:
                row["run_tag"] = run_name[len(prefix):].split(suffix, 1)[0]
            else:
                row["run_tag"] = "unknown"
        row["run_dir"] = str(metrics_path.parent.relative_to(ROOT)).replace("\\", "/")
        rows.append(row)
    all_runs = pd.DataFrame(rows)
    all_runs.to_csv(OUT_ROOT / "all_runs.csv", index=False)
    if all_runs.empty:
        return

    key = [
        "dataset", "sample", "run_tag", "selection", "evaluation", "seed",
        "K_spatial", "alpha_spatial", "K_signal", "alpha_signal",
    ]
    wide = all_runs.pivot_table(index=key, columns="encoder_type", values="ARI", aggfunc="first").reset_index()
    if {"appnp", "gcn"}.issubset(wide.columns):
        wide["DeltaARI_APPNP_minus_GCN"] = wide["appnp"] - wide["gcn"]
    wide.to_csv(OUT_ROOT / "paired_runs.csv", index=False)

    if "DeltaARI_APPNP_minus_GCN" in wide:
        summary = (
            wide.groupby(["dataset", "sample", "run_tag", "selection", "evaluation", "K_spatial", "alpha_spatial"], dropna=False)
            .agg(
                n_seeds=("DeltaARI_APPNP_minus_GCN", "count"),
                APPNP_mean_ARI=("appnp", "mean"),
                GCN_mean_ARI=("gcn", "mean"),
                mean_DeltaARI=("DeltaARI_APPNP_minus_GCN", "mean"),
                median_DeltaARI=("DeltaARI_APPNP_minus_GCN", "median"),
                min_DeltaARI=("DeltaARI_APPNP_minus_GCN", "min"),
                max_DeltaARI=("DeltaARI_APPNP_minus_GCN", "max"),
                positive_seeds=("DeltaARI_APPNP_minus_GCN", lambda values: int((values > 0).sum())),
                negative_seeds=("DeltaARI_APPNP_minus_GCN", lambda values: int((values < 0).sum())),
            )
            .reset_index()
        )
        summary.to_csv(OUT_ROOT / "paired_summary.csv", index=False)

    disclosure = {
        "n_completed_runs": int(len(all_runs)),
        "contains_label_guided_oracle": bool((all_runs["selection"] == "ari_oracle").any()),
        "contains_label_free_checkpoint_runs": bool((all_runs["selection"] == "loss").any()),
        "historically_exposed_by_SRT_di": True,
        "prospective_heldout_claim_allowed": False,
        "reason": "The available target labels had already been inspected in SRT_di before this revalidation.",
    }
    (OUT_ROOT / "protocol_disclosure.json").write_text(
        json.dumps(disclosure, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
