"""Fair local baselines, component ablations, and bounded sensitivities."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from sklearn.decomposition import PCA

from .data import (
    compute_ssgsea,
    dense_x,
    load_dlpfc_151507,
    preprocess,
    row_normalize,
    signal_graph,
    spatial_graph,
)
from .evaluation import kmeans_cluster, leiden_cluster, metric_bundle, refine_labels
from .experiment import _base_history_row, append_search_history, load_config
from .modeling import train
from .runtime import ROOT, seed_everything


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def run_baselines() -> pd.DataFrame:
    config_path = ROOT / "configs" / "baselines.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    adata = preprocess(load_dlpfc_151507(), log1p=True)
    truth = adata.obs["ground_truth"].astype(str).to_numpy()
    embedding = PCA(n_components=50, random_state=42).fit_transform(dense_x(adata)).astype(np.float32)
    spatial_binary = spatial_graph(np.asarray(adata.obsm["spatial"]), 300.0)
    outputs: list[dict[str, Any]] = []
    started = time.perf_counter()

    leiden, _ = leiden_cluster(embedding, resolution=1.0, seed=42, n_neighbors=15)
    methods = [
        ("scanpy_leiden_resolution_1", leiden, False, "fixed label-free Leiden resolution"),
        ("pca_kmeans_7", kmeans_cluster(embedding, 7, 42), True, "known seven-class count"),
    ]
    pred_dir = ROOT / "runs" / "baselines" / "DLPFC_151507"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for name, prediction, guided, disclosure in methods:
        metrics = metric_bundle(truth, prediction, embedding, spatial_binary)
        row = {
            "dataset": "DLPFC",
            "sample": "151507",
            "method": name,
            **metrics,
            "runtime_seconds": time.perf_counter() - started,
            "seed": 42,
            "label_count_guided": guided,
            "selection_disclosure": disclosure,
            "same_evaluation_spots": True,
            "histology_used": False,
        }
        outputs.append(row)
        pd.DataFrame({"barcode": adata.obs_names, "ground_truth": truth, "prediction": prediction}).to_csv(
            pred_dir / f"{name}_predictions.tsv", sep="\t", index=False
        )
        append_search_history(
            {
                **_base_history_row("baseline", f"baseline_151507_{name}", config_path, 42),
                "changed_parameters": json.dumps({"method": name}),
                "change_reason": "predeclared fair local baseline",
                "ARI": metrics["ARI"], "NMI": metrics["NMI"], "F1": metrics["F1_macro_hungarian"],
                "SC": metrics["SC"], "DB": metrics["DB"], "runtime": row["runtime_seconds"],
                "selected": False, "selection_reason": "baseline, not target selection",
                "ARI_guided": guided, "failure": "", "notes": disclosure,
            }
        )

    availability = []
    import importlib.util

    module_names = {"SpaGCN": "SpaGCN", "stLearn": "stlearn", "GraphST": "GraphST", "SEDR": "SEDR"}
    for method in config["external_dependency_audit"]:
        module = module_names.get(method)
        installed = bool(module and importlib.util.find_spec(module))
        availability.append(
            {
                "method": method,
                "installed": installed,
                "run_status": "not_run" if not installed else "available_not_run",
                "reason": "not present in the locked sidmgf_repro environment" if not installed else "no fixed compatible project configuration",
            }
        )
    pd.DataFrame(availability).to_csv(ROOT / "metrics" / "baseline_availability.csv", index=False)
    frame = pd.DataFrame(outputs)
    frame.to_csv(ROOT / "metrics" / "baseline_metrics.csv", index=False)
    _write_json(pred_dir / "config.json", config)
    return frame


def _prepare_repo() -> dict[str, Any]:
    base, _ = load_config("repo_default")
    adata = preprocess(load_dlpfc_151507(), log1p=False)
    activity = compute_ssgsea(adata, ROOT / "processed" / "pathway_activity" / "repo_default" / "151507.csv", 10)
    return {"base": base, "adata": adata, "activity": activity, "features": dense_x(adata)}


def _run_variant(
    prepared: dict[str, Any], *, experiment: str, name: str, radius: float = 300.0,
    signal_k: int = 15, structure_weight: float = 0.1, zinb_weight: float = 1.0,
    graph_change: str = "none", model_variant: str = "full",
) -> dict[str, Any]:
    base = prepared["base"]
    adata = prepared["adata"]
    activity = prepared["activity"]
    features = prepared["features"]
    truth = adata.obs["ground_truth"].astype(str).to_numpy()
    coords = np.asarray(adata.obsm["spatial"])
    spatial_binary = spatial_graph(coords, radius)
    signal_binary = signal_graph(activity, signal_k)
    spatial_norm = row_normalize(spatial_binary + sp.eye(adata.n_obs, dtype=np.float32))
    signal_norm = row_normalize(signal_binary + sp.eye(adata.n_obs, dtype=np.float32))
    structure_binary = spatial_binary
    if graph_change == "duplicate_spatial_view":
        signal_norm = spatial_norm
    elif graph_change == "duplicate_signal_view":
        spatial_norm = signal_norm
        structure_binary = signal_binary
    run_id = f"{experiment}_151507_{name}"
    run_dir = ROOT / "runs" / experiment / "151507" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        cached = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(f"reuse completed {run_id} ARI={cached['ARI']:.6f}", flush=True)
        return cached
    training_config = {
        **base["model"], "seed": 42, "selection": "ari", "reset_seed_each_epoch": True,
        "structure_weight": structure_weight, "zinb_weight": zinb_weight, "variant": model_variant,
    }
    config_record = {
        "experiment": experiment, "name": name, "radius": radius, "signal_k": signal_k,
        "structure_weight": structure_weight, "zinb_weight": zinb_weight,
        "graph_change": graph_change, "model_variant": model_variant, "training": training_config,
    }
    _write_json(run_dir / "config.json", config_record)
    seed_everything(42)
    result = train(
        features_np=features, target_np=features, spatial_adj=spatial_norm, signal_adj=signal_norm,
        spatial_binary=structure_binary, labels=truth, config=training_config,
        checkpoint_path=ROOT / "checkpoints" / experiment / f"151507_{name}.pt",
        history_path=run_dir / "training_history.csv",
    )
    raw = np.asarray(result["clusters"], dtype=str)
    prediction = refine_labels(coords, raw, 20)
    metrics = metric_bundle(truth, prediction, result["embedding"], spatial_binary)
    row = {
        "experiment": experiment, "name": name, **metrics, "seed": 42,
        "best_epoch": result["best_epoch"], "runtime_seconds": result["runtime_seconds"],
        "peak_RAM_bytes": result["peak_rss_bytes"], "peak_VRAM_bytes": result["peak_vram_bytes"],
        "ARI_guided": True, **{k: config_record[k] for k in ("radius", "signal_k", "structure_weight", "zinb_weight", "graph_change", "model_variant")},
    }
    _write_json(metrics_path, row)
    pd.DataFrame({"barcode": adata.obs_names, "ground_truth": truth, "prediction": prediction}).to_csv(
        run_dir / "predictions.tsv", sep="\t", index=False
    )
    np.save(run_dir / "embedding.npy", result["embedding"])
    config_path = ROOT / "configs" / ("ablations.yaml" if experiment == "ablations" else "sensitivity.yaml")
    append_search_history(
        {
            **_base_history_row(experiment, run_id, config_path, 42),
            "changed_parameters": json.dumps(config_record, sort_keys=True),
            "change_reason": "predeclared component ablation" if experiment == "ablations" else "predeclared one-factor sensitivity",
            "ARI": metrics["ARI"], "NMI": metrics["NMI"], "F1": metrics["F1_macro_hungarian"],
            "SC": metrics["SC"], "DB": metrics["DB"], "runtime": result["runtime_seconds"],
            "peak_RAM": result["peak_rss_bytes"], "peak_VRAM": result["peak_vram_bytes"],
            "selected": False, "selection_reason": "diagnostic only; not target selection",
            "ARI_guided": True, "failure": "", "notes": "same 4221 spots and repo-default settings except declared change",
        }
    )
    print(f"completed {run_id} ARI={metrics['ARI']:.6f}", flush=True)
    return row


def run_ablations() -> pd.DataFrame:
    config = yaml.safe_load((ROOT / "configs" / "ablations.yaml").read_text(encoding="utf-8"))
    prepared = _prepare_repo()
    rows = []
    for variant in config["variants"]:
        rows.append(
            _run_variant(
                prepared, experiment="ablations", name=variant["name"],
                graph_change=variant.get("graph_change", "none"),
                structure_weight=float(variant.get("structure_weight", 0.1)),
                zinb_weight=float(variant.get("zinb_weight", 1.0)),
                model_variant=variant.get("model_variant", "full"),
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "metrics" / "ablation_metrics.csv", index=False)
    return frame


def run_sensitivity() -> pd.DataFrame:
    config = yaml.safe_load((ROOT / "configs" / "sensitivity.yaml").read_text(encoding="utf-8"))
    prepared = _prepare_repo()
    rows = []
    for parameter, values in config["one_factor_at_a_time"].items():
        default = config["default"][parameter]
        for value in values:
            if float(value) == float(default):
                continue
            kwargs: dict[str, Any] = {}
            if parameter == "spatial_radius": kwargs["radius"] = float(value)
            if parameter == "structure_weight": kwargs["structure_weight"] = float(value)
            if parameter == "signal_k": kwargs["signal_k"] = int(value)
            rows.append(_run_variant(prepared, experiment="sensitivity", name=f"{parameter}_{value}", **kwargs))
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "metrics" / "sensitivity_metrics.csv", index=False)
    return frame
