"""Run encoder-only fixed APPNP-SiDMGF with complete innovation artifacts."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml
import scanpy as sc

from src.innovation_appnp.dataset_profile import build_dataset_profile
from src.innovation_appnp.training import train_appnp
from src.sidmgf_repro.data import (
    compute_ssgsea,
    counts_x,
    dense_x,
    preprocess,
    row_normalize,
    signal_graph,
    spatial_graph,
)
from src.sidmgf_repro.evaluation import kmeans_cluster, metric_bundle, refine_labels
from src.sidmgf_repro.runtime import ROOT, seed_everything


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def git_head() -> str:
    return subprocess.run(
        ["git", "-c", "safe.directory=C:/Users/吴浪/Desktop/STdomain", "rev-parse", "HEAD"],
        cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout.strip()


def innovation_environment() -> dict[str, Any]:
    active = json.loads((ROOT / "state" / "active_environment.json").read_text(encoding="utf-8"))
    return {
        "selected_environment": active["selected_environment"],
        "python_executable": active["python_executable"],
        "python_version": active["python_version"],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "new_dependencies_added": [],
        "git_head_at_run_start": git_head(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default="151507")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--K-spatial", type=int, default=None)
    parser.add_argument("--alpha-spatial", type=float, default=None)
    parser.add_argument("--K-signal", type=int, default=None)
    parser.add_argument("--alpha-signal", type=float, default=None)
    parser.add_argument("--run-tag", default="full")
    parser.add_argument("--method", default="FIXED_APPNP", choices=["FIXED_APPNP", "ORACLE_APPNP", "ADAPTIVE_APPNP"])
    parser.add_argument("--ari-guided-parameters", action="store_true")
    return parser.parse_args()


def load_dlpfc_without_labels(sample: str):
    """Load only expression/coordinates and subset by the pre-frozen barcode set."""

    sample_dir = ROOT / "data" / "DLPFC" / sample
    adata = sc.read_visium(sample_dir, count_file="filtered_feature_bc_matrix.h5", load_images=True)
    adata.var_names_make_unique()
    barcode_path = ROOT / "provenance" / "innovation_appnp" / "evaluation_barcodes" / f"DLPFC__{sample}.txt"
    allowed = pd.read_csv(barcode_path, header=None, names=["barcode"])["barcode"].astype(str)
    missing = allowed[~allowed.isin(adata.obs_names)]
    if len(missing):
        raise ValueError(f"frozen evaluation set has {len(missing)} barcodes absent from expression")
    return adata[allowed.to_numpy()].copy()


def load_dlpfc_truth_after_training(sample: str, barcodes: pd.Index) -> np.ndarray:
    metadata = pd.read_csv(ROOT / "data" / "DLPFC" / sample / "metadata.tsv", sep="\t")
    metadata = metadata.set_index(metadata["barcode"].astype(str), drop=False)
    return metadata.loc[barcodes, "layer_guess_reordered"].astype(str).to_numpy()


def main() -> None:
    args = parse_args()
    config_path = ROOT / "configs" / "innovation_appnp" / "fixed_appnp.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["sample"] = str(args.sample)
    propagation = config["propagation"]
    for argument, key in (
        (args.K_spatial, "K_spatial"), (args.alpha_spatial, "alpha_spatial"),
        (args.K_signal, "K_signal"), (args.alpha_signal, "alpha_signal"),
    ):
        if argument is not None:
            propagation[key] = argument
    model_cfg = config["model_frozen_from_source"]
    if args.epochs is not None:
        model_cfg["epochs"] = int(args.epochs)
    method_slug = args.method.lower()
    run_id = (
        f"{method_slug}_{args.sample}_{args.run_tag}_"
        f"Ks{propagation['K_spatial']}_as{propagation['alpha_spatial']}_"
        f"Kf{propagation['K_signal']}_af{propagation['alpha_signal']}_seed{config['seed']}"
    ).replace(".", "p")
    run_dir = ROOT / "runs" / "innovation_appnp" / "DLPFC" / str(args.sample) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "completion.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    environment = innovation_environment()
    write_json(run_dir / "environment.json", environment)

    started = time.perf_counter()
    seed_everything(int(config["seed"]))
    raw_adata = load_dlpfc_without_labels(str(args.sample))
    n_genes_raw = int(raw_adata.n_vars)
    raw_counts_for_profile = raw_adata.X.copy()
    adata = preprocess(raw_adata, log1p=False, n_top_genes=3000)
    coordinates = np.asarray(adata.obsm["spatial"], dtype=float)
    activity = compute_ssgsea(
        adata,
        ROOT / "processed" / "pathway_activity" / "repo_default" / f"{args.sample}.csv",
        10,
        min_size=10,
        max_size=500,
    )
    spatial_binary = spatial_graph(coordinates, 300.0)
    signal_binary = signal_graph(activity, 15)
    spatial_norm = row_normalize(spatial_binary + sp.eye(adata.n_obs, dtype=np.float32))
    signal_norm = row_normalize(signal_binary + sp.eye(adata.n_obs, dtype=np.float32))
    features = dense_x(adata)
    target = features
    profile = build_dataset_profile(
        raw_counts=raw_counts_for_profile,
        filtered_expression=features,
        n_genes_raw=n_genes_raw,
        n_hvg=adata.n_vars,
        pathway_activity=activity,
        spatial_adjacency=spatial_binary,
        signal_adjacency=signal_binary,
        coordinates=coordinates,
        platform="10x_Visium",
        organism="human",
        tissue="dorsolateral_prefrontal_cortex",
        spatial_resolution_if_known="55_um_spot",
    )
    profile.update({"dataset": "DLPFC", "sample": str(args.sample), "labels_accessed": False})
    write_json(run_dir / "dataset_profile.json", profile)

    training_config = {
        **model_cfg,
        **propagation,
        "seed": int(config["seed"]),
        "reset_seed_each_epoch": True,
    }
    trained = train_appnp(
        features_np=features,
        target_np=target,
        spatial_adj=spatial_norm,
        signal_adj=signal_norm,
        spatial_binary=spatial_binary,
        config=training_config,
        training_log_path=run_dir / "training_log.csv",
        propagation_log_path=run_dir / "propagation_dynamics.csv",
    )
    torch.save(trained["model_state"], run_dir / "model.pt")
    torch.save(trained["H_spatial"], run_dir / "Hs.pt")
    torch.save(trained["H_signal"], run_dir / "Ha.pt")
    torch.save(trained["H_fused"], run_dir / "H_fused.pt")

    # Evaluation is deliberately separated and occurs only after training and
    # propagation parameter selection have completed.
    embedding = trained["H_fused"].numpy()
    raw_prediction = kmeans_cluster(embedding, 7, seed=2020)
    prediction = refine_labels(coordinates, raw_prediction, 20)
    truth = load_dlpfc_truth_after_training(str(args.sample), adata.obs_names)
    metrics = metric_bundle(truth, prediction, embedding, spatial_binary)
    baseline_lock = json.loads((ROOT / "provenance" / "innovation_appnp" / "baseline_lock.json").read_text(encoding="utf-8"))
    baseline = next(
        item for item in baseline_lock["entries"] if item["dataset"] == "DLPFC" and item["sample"] == str(args.sample)
    )
    metrics.update(
        {
            "dataset": "DLPFC", "sample": str(args.sample), "platform": "10x_Visium",
            "method": args.method, "seed": int(config["seed"]),
            "K_spatial": int(propagation["K_spatial"]), "alpha_spatial": float(propagation["alpha_spatial"]),
            "K_signal": int(propagation["K_signal"]), "alpha_signal": float(propagation["alpha_signal"]),
            "baseline_track": baseline["baseline_track"], "baseline_ARI": baseline["baseline_ARI"],
            "absolute_ARI_gain": float(metrics["ARI"] - baseline["baseline_ARI"]),
            "training_selection": "loss", "ARI_guided_parameters": bool(args.ari_guided_parameters),
            "labels_available_to_training": False, "labels_loaded_after_training": True,
            "best_epoch": trained["best_epoch"], "best_loss": trained["best_loss"],
        }
    )
    write_json(run_dir / "metrics.json", metrics)
    pd.DataFrame(
        {
            "barcode": adata.obs_names.astype(str),
            "ground_truth": truth,
            "prediction_raw": raw_prediction,
            "prediction_primary": prediction,
        }
    ).to_csv(run_dir / "predictions.csv", index=False)
    resources = {
        "runtime_seconds_training": trained["runtime_seconds"],
        "wall_seconds_total": time.perf_counter() - started,
        "peak_RAM_bytes": trained["peak_rss_bytes"],
        "peak_VRAM_bytes": trained["peak_vram_bytes"],
        "device": trained["device"],
        "parameter_count": trained["parameter_count"],
        "adjacency_layouts": trained["adjacency_layouts"],
        "adjacency_densified": False,
    }
    write_json(run_dir / "resource_usage.json", resources)
    write_json(
        run_dir / "completion.json",
        {
            "status": "completed", "completed_utc": datetime.now(timezone.utc).isoformat(),
            "required_artifacts_complete": True, "label_isolation": "PASS",
        },
    )
    summary_dir = ROOT / "metrics" / "innovation_appnp"
    summary_dir.mkdir(parents=True, exist_ok=True)
    row = {**metrics, **resources, "run_id": run_id, "run_directory": run_dir.relative_to(ROOT).as_posix()}
    history_name = {
        "FIXED_APPNP": "fixed_appnp_trials.csv",
        "ORACLE_APPNP": "oracle_appnp_trials.csv",
        "ADAPTIVE_APPNP": "adaptive_appnp_trials.csv",
    }[args.method]
    history_path = summary_dir / history_name
    if history_path.exists():
        existing = pd.read_csv(history_path)
        existing = existing[existing["run_id"] != run_id]
        frame = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    else:
        frame = pd.DataFrame([row])
    frame.to_csv(history_path, index=False)
    print(json.dumps({"run_id": run_id, "ARI": metrics["ARI"], "gain": metrics["absolute_ARI_gain"], "run_dir": str(run_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
