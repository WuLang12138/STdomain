"""Run pre-registered leave-one-platform-out adaptive evaluations.

Each fold fits the same 1-nearest-neighbour quality-profile controller using
only label-guided oracle records from the other platforms.  The controller and
all target selections are persisted before the generic runner can load target
ground truth.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.innovation_appnp.adaptive_controller import (
    AdaptivePropagationController,
    PropagationParameters,
)
from src.sidmgf_repro.runtime import ROOT


FEATURES = list(AdaptivePropagationController.REQUIRED_FEATURES)
PLATFORMS = ("10x_Visium", "STARmap", "osmFISH")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oracle_table() -> pd.DataFrame:
    development = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "development_oracle_selections.csv")
    heldout = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "heldout_oracle_selections.csv")
    first = json.loads(
        (ROOT / "metrics" / "innovation_appnp" / "oracle_graph_specific_151507.json").read_text(encoding="utf-8")
    )["selected"]
    frame = pd.concat([development, heldout, pd.DataFrame([first])], ignore_index=True)
    frame["dataset"] = frame["dataset"].astype(str)
    frame["sample"] = frame["sample"].astype(str)
    frame = frame.drop_duplicates(["dataset", "sample"], keep="last")
    if len(frame) != 15:
        raise RuntimeError(f"expected 15 labeled oracle records, found {len(frame)}")
    return frame


def fit_fold(training: pd.DataFrame, heldout_platform: str) -> tuple[AdaptivePropagationController, dict]:
    matrix = training[FEATURES].astype(float).to_numpy()
    center = np.nanmedian(matrix, axis=0)
    scale = np.nanmedian(np.abs(matrix - center), axis=0) * 1.4826
    fallback = np.nanstd(matrix, axis=0)
    scale = np.where((scale == 0) | ~np.isfinite(scale), fallback, scale)
    scale = np.where((scale == 0) | ~np.isfinite(scale), 1.0, scale)
    standardized = (matrix - center) / scale
    records = []
    for index, row in training.reset_index(drop=True).iterrows():
        records.append(
            {
                "dataset": str(row.dataset),
                "sample": str(row["sample"]),
                "standardized_features": standardized[index].tolist(),
                "parameters": {
                    "K_spatial": int(row.K_spatial),
                    "alpha_spatial": float(row.alpha_spatial),
                    "K_signal": int(row.K_signal),
                    "alpha_signal": float(row.alpha_signal),
                },
                "oracle_ARI_development_only": float(row.ARI),
            }
        )
    controller = AdaptivePropagationController(
        default=PropagationParameters(8, 0.05, 8, 0.05),
        feature_names=FEATURES,
        feature_center=center,
        feature_scale=scale,
        development_records=records,
    )
    state = controller.to_state()
    state.update(
        {
            "status": "FROZEN_BEFORE_CROSS_PLATFORM_TARGET_LABELS",
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "heldout_platform": heldout_platform,
            "training_platforms": sorted(training.platform.unique().tolist()),
            "selection_rule": "1-nearest neighbor in robust-standardized label-free quality feature space",
            "platform_name_used_as_feature": False,
            "target_labels_used_at_selection": False,
        }
    )
    return controller, state


def invoke(row: pd.Series, platform: str) -> None:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "innovation_appnp" / "03b_run_dataset_appnp.py"),
        "--dataset", str(row.dataset), "--sample", str(row["sample"]),
        "--epochs", "500", "--seed", "42",
        "--K-spatial", str(int(row.K_spatial)), "--alpha-spatial", str(float(row.alpha_spatial)),
        "--K-signal", str(int(row.K_signal)), "--alpha-signal", str(float(row.alpha_signal)),
        "--method", "ADAPTIVE_APPNP", "--run-tag", f"cross_platform_loo_{platform}",
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def main() -> None:
    profiles = pd.read_csv(ROOT / "metrics" / "innovation_appnp" / "dataset_quality_features.csv")
    profiles["dataset"] = profiles["dataset"].astype(str)
    profiles["sample"] = profiles["sample"].astype(str)
    oracles = oracle_table()
    source = profiles.merge(
        oracles[["dataset", "sample", "K_spatial", "alpha_spatial", "K_signal", "alpha_signal", "ARI"]],
        on=["dataset", "sample"], how="inner",
    )
    if len(source) != 15:
        raise RuntimeError("profile/oracle merge is incomplete")

    model_dir = ROOT / "models" / "innovation_appnp" / "cross_platform"
    evidence_dir = ROOT / "provenance" / "innovation_appnp" / "cross_platform"
    model_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    selections = []
    for heldout_platform in PLATFORMS:
        training = source[source.platform != heldout_platform].copy()
        targets = source[source.platform == heldout_platform].copy()
        controller, state = fit_fold(training, heldout_platform)
        safe = heldout_platform.lower()
        controller_path = model_dir / f"controller_without_{safe}.json"
        controller_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        state["controller_state_sha256"] = sha256(controller_path)
        (evidence_dir / f"controller_without_{safe}_frozen.json").write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        fold_rows = []
        for _, target in targets.iterrows():
            explanation = controller.explain(target.to_dict())
            fold_rows.append(
                {
                    "selected_utc": datetime.now(timezone.utc).isoformat(),
                    "heldout_platform": heldout_platform,
                    "training_platforms": ";".join(state["training_platforms"]),
                    "dataset": str(target.dataset), "sample": str(target["sample"]),
                    **explanation["parameters"],
                    "matched_development_dataset": explanation.get("matched_development_dataset"),
                    "matched_development_sample": explanation.get("matched_development_sample"),
                    "distance": explanation.get("distance"),
                    "ground_truth_loaded": False, "ARI_loaded": False,
                    "controller_state": controller_path.relative_to(ROOT).as_posix(),
                    "controller_sha256": sha256(controller_path),
                }
            )
        fold = pd.DataFrame(fold_rows)
        fold.to_csv(evidence_dir / f"selections_before_labels_{safe}.csv", index=False)
        selections.append(fold)

    selection_table = pd.concat(selections, ignore_index=True)
    selection_table.to_csv(evidence_dir / "all_selections_before_labels.csv", index=False)

    history_path = ROOT / "metrics" / "innovation_appnp" / "adaptive_appnp_all_trials.csv"
    for _, row in selection_table.iterrows():
        tag = f"cross_platform_loo_{row.heldout_platform}"
        history = pd.read_csv(history_path) if history_path.exists() else pd.DataFrame()
        existing = (
            (history.get("dataset", pd.Series(dtype=str)).astype(str) == str(row.dataset))
            & (history.get("sample", pd.Series(dtype=str)).astype(str) == str(row["sample"]))
            & history.get("run_id", pd.Series(dtype=str)).astype(str).str.contains(tag, regex=False)
        )
        if existing.any():
            continue
        invoke(row, str(row.heldout_platform))

    history = pd.read_csv(history_path)
    rotated = history[history.run_id.str.contains("cross_platform_loo_", regex=False)].copy()
    result = selection_table.merge(
        rotated[["dataset", "sample", "ARI", "NMI", "F1_macro_hungarian", "baseline_ARI", "absolute_ARI_gain", "run_id", "run_directory"]],
        on=["dataset", "sample"], how="left",
    )
    if result.ARI.isna().any():
        raise RuntimeError("cross-platform result table is incomplete")
    result.to_csv(ROOT / "metrics" / "innovation_appnp" / "cross_platform_leave_one_platform_out.csv", index=False)
    summary = result.groupby("heldout_platform", as_index=False).agg(
        n=("ARI", "size"), macro_ARI=("ARI", "mean"),
        macro_baseline_ARI=("baseline_ARI", "mean"), macro_DeltaARI=("absolute_ARI_gain", "mean"),
    )
    summary.to_csv(ROOT / "metrics" / "innovation_appnp" / "cross_platform_leave_one_platform_out_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
