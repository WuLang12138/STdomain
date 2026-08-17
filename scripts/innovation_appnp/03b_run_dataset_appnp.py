"""Generic label-isolated APPNP runner for every locked labeled dataset."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from src.innovation_appnp.data_adapter import labels_after_training, prepare_dataset
from src.innovation_appnp.training import train_appnp
from src.sidmgf_repro.evaluation import kmeans_cluster, metric_bundle, refine_labels
from src.sidmgf_repro.runtime import ROOT


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--K-spatial", type=int, required=True)
    parser.add_argument("--alpha-spatial", type=float, required=True)
    parser.add_argument("--K-signal", type=int, required=True)
    parser.add_argument("--alpha-signal", type=float, required=True)
    parser.add_argument("--method", choices=["FIXED_APPNP", "ORACLE_APPNP", "ADAPTIVE_APPNP"], required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--ari-guided-parameters", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    prepared = prepare_dataset(args.dataset, args.sample)
    baseline = prepared.baseline
    run_id = (
        f"{args.method.lower()}_{args.sample}_{args.run_tag}_Ks{args.K_spatial}_as{args.alpha_spatial}_"
        f"Kf{args.K_signal}_af{args.alpha_signal}_seed{args.seed}"
    ).replace(".", "p")
    run_dir = ROOT / "runs" / "innovation_appnp" / args.dataset / args.sample / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "completion.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    model_source = baseline["model_config"]
    training_config = {
        "hidden1": int(model_source.get("hidden1", 128)), "hidden2": int(model_source.get("hidden2", 64)),
        "dropout": float(model_source.get("dropout", 0.1)), "epochs": args.epochs,
        "learning_rate": float(model_source.get("learning_rate", 0.001)),
        "weight_decay": float(model_source.get("weight_decay", 0.0005)),
        "zinb_weight": float(model_source.get("zinb_weight", 1.0)),
        "structure_weight": float(model_source.get("structure_weight", 0.1)),
        "seed": args.seed,
        "reset_seed_each_epoch": bool(model_source.get("reset_seed_each_epoch", prepared.source_track == "repo_default")),
        "K_spatial": args.K_spatial, "alpha_spatial": args.alpha_spatial,
        "K_signal": args.K_signal, "alpha_signal": args.alpha_signal, "propagation_dropout": 0.0,
    }
    config = {
        "dataset": args.dataset, "sample": args.sample, "platform": prepared.platform,
        "method": args.method, "source_encoder_track": prepared.source_track,
        "encoder_only": True, "training": training_config,
        "preprocessing": baseline["preprocessing_config"], "pathway": baseline["pathway_config"],
        "graphs": baseline["graph_config"], "clustering": baseline["clustering_config"],
        "labels_available_before_evaluation": False, "ARI_guided_parameters": args.ari_guided_parameters,
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    active = json.loads((ROOT / "state" / "active_environment.json").read_text(encoding="utf-8"))
    write_json(run_dir / "environment.json", {"selected_environment": active["selected_environment"], "python_version": active["python_version"], "torch_version": torch.__version__, "new_dependencies_added": []})
    profile_source = ROOT / "provenance" / "innovation_appnp" / "dataset_profiles" / args.dataset / args.sample / "dataset_quality_profile.json"
    (run_dir / "dataset_profile.json").write_text(profile_source.read_text(encoding="utf-8"), encoding="utf-8")
    started = time.perf_counter()
    trained = train_appnp(
        features_np=prepared.features, target_np=prepared.target,
        spatial_adj=prepared.spatial_normalized, signal_adj=prepared.signal_normalized,
        spatial_binary=prepared.spatial_binary, config=training_config,
        training_log_path=run_dir / "training_log.csv", propagation_log_path=run_dir / "propagation_dynamics.csv",
    )
    torch.save(trained["model_state"], run_dir / "model.pt")
    torch.save(trained["H_spatial"], run_dir / "Hs.pt")
    torch.save(trained["H_signal"], run_dir / "Ha.pt")
    torch.save(trained["H_fused"], run_dir / "H_fused.pt")

    # Ground truth access starts here, after parameters and model are frozen.
    truth = labels_after_training(args.dataset, args.sample, prepared.barcodes)
    clustering = baseline["clustering_config"]
    raw = kmeans_cluster(trained["H_fused"].numpy(), int(clustering["n_clusters"]), seed=int(clustering.get("seed", 42)))
    prediction = refine_labels(prepared.coordinates, raw, int(clustering.get("refinement_neighbors", 0)))
    metrics = metric_bundle(truth, prediction, trained["H_fused"].numpy(), prepared.spatial_binary)
    metrics.update(
        {
            "dataset": args.dataset, "sample": args.sample, "platform": prepared.platform,
            "method": args.method, "seed": args.seed,
            "K_spatial": args.K_spatial, "alpha_spatial": args.alpha_spatial,
            "K_signal": args.K_signal, "alpha_signal": args.alpha_signal,
            "baseline_track": baseline["baseline_track"], "baseline_ARI": baseline["baseline_ARI"],
            "absolute_ARI_gain": metrics["ARI"] - baseline["baseline_ARI"],
            "training_selection": "loss", "ARI_guided_parameters": args.ari_guided_parameters,
            "labels_available_to_training": False, "labels_loaded_after_training": True,
            "best_epoch": trained["best_epoch"], "best_loss": trained["best_loss"],
        }
    )
    write_json(run_dir / "metrics.json", metrics)
    pd.DataFrame({"barcode": prepared.barcodes, "ground_truth": truth, "prediction_raw": raw, "prediction_primary": prediction}).to_csv(run_dir / "predictions.csv", index=False)
    resources = {
        "runtime_seconds_training": trained["runtime_seconds"], "wall_seconds_total": time.perf_counter() - started,
        "peak_RAM_bytes": trained["peak_rss_bytes"], "peak_VRAM_bytes": trained["peak_vram_bytes"],
        "device": trained["device"], "parameter_count": trained["parameter_count"],
        "adjacency_layouts": trained["adjacency_layouts"],
        "propagation_adjacency_densified": False,
        "dense_structure_decoder_target_retained": True,
    }
    write_json(run_dir / "resource_usage.json", resources)
    write_json(run_dir / "completion.json", {"status": "completed", "completed_utc": datetime.now(timezone.utc).isoformat(), "label_isolation": "PASS", "required_artifacts_complete": True})
    history = ROOT / "metrics" / "innovation_appnp" / f"{args.method.lower()}_all_trials.csv"
    row = {**metrics, **resources, "run_id": run_id, "run_directory": run_dir.relative_to(ROOT).as_posix()}
    if history.exists():
        old = pd.read_csv(history)
        old = old[old["run_id"] != run_id]
        frame = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    else:
        frame = pd.DataFrame([row])
    frame.to_csv(history, index=False)
    print(json.dumps({"run_id": run_id, "ARI": metrics["ARI"], "gain": metrics["absolute_ARI_gain"]}))


if __name__ == "__main__":
    main()
