"""Complete all frozen-controller feature ablations without target-label tuning."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd

from src.innovation_appnp.adaptive_controller import AdaptivePropagationController, PropagationParameters
from src.sidmgf_repro.runtime import ROOT


def subset_controller(state: dict[str, Any], keep: list[str]) -> AdaptivePropagationController:
    indices = [state["feature_names"].index(name) for name in keep]
    records = []
    for record in state["development_records"]:
        value = dict(record)
        value["standardized_features"] = [record["standardized_features"][index] for index in indices]
        records.append(value)
    return AdaptivePropagationController(
        default=PropagationParameters(**state["default"]), feature_names=keep,
        feature_center=[state["feature_center"][index] for index in indices],
        feature_scale=[state["feature_scale"][index] for index in indices], development_records=records,
    )


def find_run(dataset: str, sample: str, parameters: dict[str, Any]) -> pd.Series | None:
    frames = []
    for name in ["oracle_appnp_all_trials.csv", "fixed_appnp_all_trials.csv", "adaptive_appnp_all_trials.csv"]:
        path = ROOT / "metrics" / "innovation_appnp" / name
        if path.exists():
            frames.append(pd.read_csv(path))
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[(frame.dataset == dataset) & (frame["sample"].astype(str) == str(sample)) & (frame.seed == 42)]
    frame = frame[~frame["run_id"].astype(str).str.contains("_screen_|_smoke_", regex=True)]
    for key, value in parameters.items():
        frame = frame[np.isclose(frame[key].astype(float), float(value))]
    if frame.empty:
        return None
    # Identical seed/config is deterministic; prefer a non-ARI-labelled source record.
    frame["preference"] = frame["ARI_guided_parameters"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    return frame.sort_values(["preference", "runtime_seconds_training"], ascending=[True, False]).iloc[0]


def select(controller: AdaptivePropagationController, dataset: str, sample: str, platform_aware: bool) -> dict[str, Any]:
    profile = json.loads((ROOT / "provenance" / "innovation_appnp" / "dataset_profiles" / dataset / sample / "dataset_quality_profile.json").read_text(encoding="utf-8"))
    if not platform_aware:
        return controller.explain(profile)
    # A deliberately simple platform-aware comparator: use same-platform
    # development profiles when available and otherwise the frozen global pool.
    filtered = [record for record in controller.development_records if record.get("platform") == profile.get("platform")]
    if not filtered:
        return controller.explain(profile)
    original = controller.development_records
    controller.development_records = filtered
    try:
        return controller.explain(profile)
    finally:
        controller.development_records = original


def main() -> None:
    heldout = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "heldout_primary_results.csv")
    state = json.loads((ROOT / "models" / "innovation_appnp" / "adaptive_controller.json").read_text(encoding="utf-8"))
    all_features = list(state["feature_names"])
    definitions = {
        "full_quality_features": ([], False),
        "without_throughput": (["gene_detection_rate", "counts_cv", "genes_per_cell_cv", "HVG_fraction", "pathway_gene_coverage"], False),
        "without_zero_sparsity": (["zero_fraction"], False),
        "without_spatial_graph": ([name for name in all_features if "spatial" in name or name == "neighbor_distance_cv"], False),
        "without_signal_graph": ([name for name in all_features if "signal" in name], False),
        "with_platform_identity": ([], True),
        "without_platform_identity": ([], False),
    }
    rows = []
    for ablation, (removed, platform_aware) in definitions.items():
        controller = subset_controller(state, [feature for feature in all_features if feature not in removed])
        for target in heldout.itertuples(index=False):
            explanation = select(controller, target.dataset, str(target.sample), platform_aware)
            parameters = explanation["parameters"]
            run = find_run(target.dataset, str(target.sample), parameters)
            if run is None:
                command = [
                    sys.executable, "-m", "scripts.innovation_appnp.03b_run_dataset_appnp",
                    "--dataset", target.dataset, "--sample", str(target.sample), "--epochs", "500", "--seed", "42",
                    "--K-spatial", str(parameters["K_spatial"]), "--alpha-spatial", str(parameters["alpha_spatial"]),
                    "--K-signal", str(parameters["K_signal"]), "--alpha-signal", str(parameters["alpha_signal"]),
                    "--method", "ADAPTIVE_APPNP", "--run-tag", f"feature_ablation_{ablation}_label_free",
                ]
                subprocess.run(command, cwd=ROOT, check=True)
                run = find_run(target.dataset, str(target.sample), parameters)
            assert run is not None
            rows.append({
                "feature_ablation": ablation, "dataset": target.dataset, "sample": str(target.sample),
                **parameters, "matched_development_sample": explanation.get("matched_development_sample"),
                "ARI": float(run.ARI), "baseline_ARI": float(target.baseline_ARI),
                "DeltaARI": float(run.ARI - target.baseline_ARI), "source_run": str(run.run_id),
                "platform_identity_feature_present": platform_aware,
                "target_labels_used_for_selection": False,
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "metrics" / "innovation_appnp" / "adaptive_feature_ablations.csv", index=False)
    summary = frame.groupby("feature_ablation", as_index=False).agg(
        heldout_macro_ARI=("ARI", "mean"), heldout_macro_gain=("DeltaARI", "mean"), n=("ARI", "size")
    )
    summary.to_csv(ROOT / "metrics" / "innovation_appnp" / "adaptive_feature_ablation_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
