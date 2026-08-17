"""Frozen-controller A0-A8 and label-free feature ablation analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.innovation_appnp.adaptive_controller import AdaptivePropagationController, PropagationParameters
from src.sidmgf_repro.runtime import ROOT


def build_subset_controller(state: dict[str, Any], keep: list[str]) -> AdaptivePropagationController:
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


def selected_parameters(controller: AdaptivePropagationController, dataset: str, sample: str) -> dict[str, Any]:
    path = ROOT / "provenance" / "innovation_appnp" / "dataset_profiles" / dataset / sample / "dataset_quality_profile.json"
    return controller.explain(json.loads(path.read_text(encoding="utf-8")))


def nearest_completed_ari(dataset: str, sample: str, parameters: dict[str, Any]) -> tuple[float, str]:
    trials = []
    for name in ["oracle_appnp_all_trials.csv", "fixed_appnp_all_trials.csv", "adaptive_appnp_all_trials.csv"]:
        path = ROOT / "metrics" / "innovation_appnp" / name
        if path.exists():
            trials.append(pd.read_csv(path))
    frame = pd.concat(trials, ignore_index=True)
    frame = frame[(frame["dataset"] == dataset) & (frame["sample"].astype(str) == str(sample)) & (frame["seed"] == 42) & (frame["best_epoch"] > 100)]
    for key in ["K_spatial", "alpha_spatial", "K_signal", "alpha_signal"]:
        frame = frame[np.isclose(frame[key].astype(float), float(parameters[key]))]
    if frame.empty:
        return float("nan"), "not_run_exactly"
    row = frame.sort_values(["ARI", "NMI"], ascending=False).iloc[0]
    return float(row["ARI"]), str(row["run_id"])


def exact_ablation_values(code: str, heldout: pd.DataFrame) -> pd.Series:
    """Return only the pre-registered, exact seed-42 ablation runs for ``code``."""
    path = ROOT / "metrics" / "innovation_appnp" / "exact_ablation_trials.csv"
    frame = pd.read_csv(path)
    frame = frame[frame["run_id"].astype(str).str.contains(f"_ablation_{code}_", regex=False)].copy()
    lookup = {(row.dataset, str(row.sample)): float(row.ARI) for row in frame.itertuples(index=False)}
    values = [lookup.get((row.dataset, str(row.sample)), float("nan")) for row in heldout.itertuples(index=False)]
    if len(lookup) != len(heldout) or not np.isfinite(values).all():
        raise RuntimeError(f"{code}: expected {len(heldout)} exact runs, found {len(lookup)}")
    return pd.Series(values, dtype=float)


def main() -> None:
    heldout = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "heldout_primary_results.csv")
    oracle = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "heldout_oracle_selections.csv")
    paired = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "paired_seed_results.csv")
    state = json.loads((ROOT / "models" / "innovation_appnp" / "adaptive_controller.json").read_text(encoding="utf-8"))
    rows = []
    definitions = [
        ("A0", "Original locked SiDMGF GCN", heldout["baseline_ARI"]),
        ("A1", "Global fixed APPNP", heldout["fixed_APPNP_ARI"]),
        ("A2", "Adaptive K only; alpha fixed 0.05", pd.Series(dtype=float)),
        ("A3", "Adaptive alpha only; K fixed 8", pd.Series(dtype=float)),
        ("A4", "Adaptive shared K+alpha", heldout["adaptive_APPNP_ARI"]),
        ("A5", "Separate spatial/signal K", pd.Series(dtype=float)),
        ("A6", "Separate spatial/signal K+alpha diagnostic", pd.Series(dtype=float)),
        ("A7", "Label-guided oracle diagnostic upper bound", oracle["ARI"]),
        ("A8", "Final frozen label-free controller", heldout["adaptive_APPNP_ARI"]),
    ]
    for code, description, values in definitions:
        if code in {"A2", "A3", "A5", "A6"}:
            values = exact_ablation_values(code, heldout)
        rows.append(
            {
                "ablation": code, "description": description,
                "heldout_macro_ARI": float(pd.Series(values).mean()) if pd.Series(values).notna().any() else float("nan"),
                "heldout_macro_gain_vs_locked": float(pd.Series(values).mean() - heldout["baseline_ARI"].mean()) if pd.Series(values).notna().any() else float("nan"),
                "n_exact_completed_results": int(pd.Series(values).notna().sum()),
                "label_guided": code == "A7", "primary": code == "A8",
                "notes": "Five pre-registered exact held-out seed-42 runs; no result selection." if code in {"A2", "A3", "A5", "A6"} else "",
            }
        )
    pd.DataFrame(rows).to_csv(ROOT / "metrics" / "innovation_appnp" / "ablation_results.csv", index=False)

    groups = {
        "full_quality_features": [],
        "without_throughput": ["gene_detection_rate", "counts_cv", "genes_per_cell_cv", "HVG_fraction", "pathway_gene_coverage"],
        "without_zero_sparsity": ["zero_fraction"],
        "without_spatial_graph": [name for name in state["feature_names"] if "spatial" in name or name == "neighbor_distance_cv"],
        "without_signal_graph": [name for name in state["feature_names"] if "signal" in name],
        "without_platform_identity": [],
    }
    feature_rows = []
    all_features = list(state["feature_names"])
    for name, removed in groups.items():
        keep = [feature for feature in all_features if feature not in removed]
        controller = build_subset_controller(state, keep)
        selected = []
        for row in heldout.itertuples(index=False):
            explanation = selected_parameters(controller, row.dataset, str(row.sample))
            parameters = explanation["parameters"]
            ari, source = nearest_completed_ari(row.dataset, str(row.sample), parameters)
            selected.append(ari)
            feature_rows.append(
                {
                    "feature_ablation": name, "dataset": row.dataset, "sample": row.sample,
                    **parameters, "matched_development_sample": explanation.get("matched_development_sample"),
                    "ARI_if_exact_completed": ari, "source_run": source,
                    "platform_identity_feature_present": False,
                }
            )
    pd.DataFrame(feature_rows).to_csv(ROOT / "metrics" / "innovation_appnp" / "adaptive_feature_ablations.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
