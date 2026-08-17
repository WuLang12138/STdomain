"""Fit and freeze the label-free controller using development data only."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.innovation_appnp.adaptive_controller import AdaptivePropagationController, PropagationParameters
from src.sidmgf_repro.runtime import ROOT


FEATURES = list(AdaptivePropagationController.REQUIRED_FEATURES)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    profile_path = ROOT / "metrics" / "innovation_appnp" / "dataset_quality_features.csv"
    selections_path = ROOT / "metrics" / "innovation_appnp" / "development_oracle_selections.csv"
    profiles = pd.read_csv(profile_path)
    selections = pd.read_csv(selections_path)
    profiles["dataset"] = profiles["dataset"].astype(str)
    profiles["sample"] = profiles["sample"].astype(str)
    selections["dataset"] = selections["dataset"].astype(str)
    selections["sample"] = selections["sample"].astype(str)
    # Add the preregistered 151507 development slice using its fully confirmed
    # graph-specific oracle. This file was completed before held-out execution.
    oracle_151507 = json.loads((ROOT / "metrics" / "innovation_appnp" / "oracle_graph_specific_151507.json").read_text(encoding="utf-8"))["selected"]
    add = pd.DataFrame([oracle_151507])
    add["dataset"] = add["dataset"].astype(str)
    add["sample"] = add["sample"].astype(str)
    selections = pd.concat([selections, add], ignore_index=True)
    development = profiles.merge(selections[["dataset", "sample", "K_spatial", "alpha_spatial", "K_signal", "alpha_signal", "ARI"]], on=["dataset", "sample"], how="inner")
    expected = {"151507", "151508", "151509", "151510", "151669", "151670", "151671", "151672", "human_breast_cancer", "STARmap"}
    if set(development["sample"].astype(str)) != expected:
        raise RuntimeError("development controller set is incomplete or contains held-out samples")
    matrix = development[FEATURES].astype(float).to_numpy()
    center = np.nanmedian(matrix, axis=0)
    scale = np.nanmedian(np.abs(matrix - center), axis=0) * 1.4826
    fallback = np.nanstd(matrix, axis=0)
    scale = np.where((scale == 0) | ~np.isfinite(scale), fallback, scale)
    scale = np.where((scale == 0) | ~np.isfinite(scale), 1.0, scale)
    standardized = (matrix - center) / scale
    records = []
    for index, row in development.reset_index(drop=True).iterrows():
        records.append(
            {
                "dataset": str(row["dataset"]), "sample": str(row["sample"]),
                "standardized_features": standardized[index].tolist(),
                "parameters": {
                    "K_spatial": int(row["K_spatial"]), "alpha_spatial": float(row["alpha_spatial"]),
                    "K_signal": int(row["K_signal"]), "alpha_signal": float(row["alpha_signal"]),
                },
                "oracle_ARI_development_only": float(row["ARI"]),
            }
        )
    controller = AdaptivePropagationController(
        default=PropagationParameters(8, 0.05, 8, 0.05),
        feature_names=FEATURES, feature_center=center, feature_scale=scale,
        development_records=records,
    )
    state = controller.to_state()
    state.update(
        {
            "status": "FROZEN_BEFORE_HELDOUT", "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "selection_rule": "1-nearest neighbor in robust-standardized label-free quality feature space",
            "development_split": ["DLPFC donor_1", "DLPFC donor_2", "human_breast_cancer", "STARmap"],
            "held_out_split": ["DLPFC donor_3", "osmFISH"],
            "profile_sha256": sha256(profile_path), "oracle_selection_sha256": sha256(selections_path),
            "platform_name_used_as_feature": False, "target_labels_used_at_selection": False,
        }
    )
    output = ROOT / "models" / "innovation_appnp" / "adaptive_controller.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    provenance = ROOT / "provenance" / "innovation_appnp" / "adaptive_controller_frozen.json"
    provenance.write_text(json.dumps({**state, "controller_state_sha256": sha256(output)}, ensure_ascii=False, indent=2), encoding="utf-8")
    relationships = []
    for feature in FEATURES:
        for target in ["K_spatial", "alpha_spatial"]:
            rho, pvalue = spearmanr(development[feature].astype(float), development[target].astype(float))
            relationships.append({"feature": feature, "target": target, "spearman_rho": rho, "pvalue_unadjusted": pvalue, "n_development": len(development), "causal_claim": False})
    pd.DataFrame(relationships).to_csv(ROOT / "metrics" / "innovation_appnp" / "feature_parameter_relationships.csv", index=False)
    development.to_csv(ROOT / "metrics" / "innovation_appnp" / "controller_development_table.csv", index=False)
    print(json.dumps({"status": state["status"], "development_samples": len(records), "features": len(FEATURES), "controller_sha256": sha256(output)}))


if __name__ == "__main__":
    main()
