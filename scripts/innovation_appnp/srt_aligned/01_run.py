"""Run an isolated SRT_di-aligned APPNP or GCN experiment."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.innovation_appnp.data_adapter import labels_after_training, prepare_dataset
from src.innovation_appnp.srt_aligned import train_srt_aligned
from src.sidmgf_repro.evaluation import kmeans_cluster, metric_bundle, refine_labels
from src.sidmgf_repro.runtime import ROOT, patch_threadpoolctl

patch_threadpoolctl()
from sklearn.cluster import KMeans  # noqa: E402


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--encoder", choices=["appnp", "gcn"], required=True)
    parser.add_argument("--selection", choices=["ari_oracle", "loss"], required=True)
    parser.add_argument("--evaluation", choices=["srt_raw", "frozen"], default="srt_raw")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--K-spatial", type=int, default=20)
    parser.add_argument("--alpha-spatial", type=float, default=0.1)
    parser.add_argument("--K-signal", type=int, default=20)
    parser.add_argument("--alpha-signal", type=float, default=0.1)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--reset-seed-each-epoch", action="store_true")
    parser.add_argument("--compute-epoch-quality", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepared = prepare_dataset(args.dataset, args.sample)
    baseline = prepared.baseline
    method = "SRT_ALIGNED_APPNP" if args.encoder == "appnp" else "SRT_ALIGNED_GCN"
    run_id = (
        f"{method.lower()}_{args.sample}_{args.run_tag}_{args.selection}_"
        f"Ks{args.K_spatial}_as{args.alpha_spatial}_Kf{args.K_signal}_af{args.alpha_signal}_seed{args.seed}"
    ).replace(".", "p")
    run_dir = ROOT / "runs" / "innovation_appnp" / "srt_aligned" / args.dataset / args.sample / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        run_dir / "completion.json",
        {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()},
    )

    model_source = baseline["model_config"]
    clustering = baseline["clustering_config"]
    training_config = {
        "encoder_type": args.encoder,
        "selection": args.selection,
        "hidden1": int(model_source.get("hidden1", 128)),
        "hidden2": int(model_source.get("hidden2", 64)),
        "dropout": float(model_source.get("dropout", 0.1)),
        "epochs": int(args.epochs),
        "learning_rate": float(model_source.get("learning_rate", 0.001)),
        "weight_decay": float(model_source.get("weight_decay", 0.0005)),
        "zinb_weight": float(model_source.get("zinb_weight", 1.0)),
        "structure_weight": float(model_source.get("structure_weight", 0.1)),
        "seed": int(args.seed),
        "reset_seed_each_epoch": bool(args.reset_seed_each_epoch),
        "K_spatial": int(args.K_spatial),
        "alpha_spatial": float(args.alpha_spatial),
        "K_signal": int(args.K_signal),
        "alpha_signal": float(args.alpha_signal),
        "n_clusters": int(clustering["n_clusters"]),
        "kmeans_seed": int(args.seed),
        "kmeans_n_init": 20,
        "compute_epoch_quality": bool(args.compute_epoch_quality),
    }
    config = {
        "protocol": "SRT_DI_ALIGNED",
        "dataset": args.dataset,
        "sample": args.sample,
        "platform": prepared.platform,
        "method": method,
        "run_tag": args.run_tag,
        "encoder_only": True,
        "training": training_config,
        "preprocessing": baseline["preprocessing_config"],
        "pathway": baseline["pathway_config"],
        "graphs": baseline["graph_config"],
        "primary_evaluation": args.evaluation,
        "srt_raw_clustering": {"method": "KMeans", "n_init": 20, "seed": args.seed, "refinement": 0},
        "frozen_clustering": clustering,
        "label_policy": {
            "selection_uses_labels": args.selection == "ari_oracle",
            "labels_in_loss_or_gradient": False,
            "classification": "LABEL_GUIDED_ORACLE" if args.selection == "ari_oracle" else "LABEL_FREE_CHECKPOINT",
        },
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    active = json.loads((ROOT / "state" / "active_environment.json").read_text(encoding="utf-8"))
    write_json(
        run_dir / "environment.json",
        {
            "selected_environment": active["selected_environment"],
            "python_version": active["python_version"],
            "torch_version": torch.__version__,
            "new_dependencies_added": [],
        },
    )
    profile_source = (
        ROOT
        / "provenance"
        / "innovation_appnp"
        / "dataset_profiles"
        / args.dataset
        / args.sample
        / "dataset_quality_profile.json"
    )
    (run_dir / "dataset_profile.json").write_text(profile_source.read_text(encoding="utf-8"), encoding="utf-8")

    labels_for_training = None
    labels_loaded_before_training = args.selection == "ari_oracle"
    if labels_loaded_before_training:
        labels_for_training = labels_after_training(args.dataset, args.sample, prepared.barcodes)

    started = time.perf_counter()
    trained = train_srt_aligned(
        features_np=prepared.features,
        target_np=prepared.target,
        spatial_adj=prepared.spatial_normalized,
        signal_adj=prepared.signal_normalized,
        spatial_binary=prepared.spatial_binary,
        config=training_config,
        history_path=run_dir / "training_log.csv",
        checkpoint_path=run_dir / "checkpoint.pt",
        labels=labels_for_training,
    )
    truth = labels_for_training
    if truth is None:
        truth = labels_after_training(args.dataset, args.sample, prepared.barcodes)

    embedding = trained["H_fused"].detach().cpu().numpy()
    if trained["prediction"] is not None:
        srt_prediction = np.asarray(trained["prediction"])
    else:
        srt_prediction = KMeans(
            n_clusters=int(clustering["n_clusters"]), n_init=20, random_state=args.seed
        ).fit_predict(embedding)
    frozen_raw = kmeans_cluster(
        embedding,
        int(clustering["n_clusters"]),
        seed=int(clustering.get("seed", 42)),
    )
    frozen_prediction = refine_labels(
        prepared.coordinates,
        frozen_raw,
        int(clustering.get("refinement_neighbors", 0)),
    )
    srt_metrics = metric_bundle(truth, srt_prediction, embedding, prepared.spatial_binary)
    frozen_metrics = metric_bundle(truth, frozen_prediction, embedding, prepared.spatial_binary)
    primary_metrics = srt_metrics if args.evaluation == "srt_raw" else frozen_metrics

    history = pd.DataFrame(trained["history"])
    late = history.loc[history["epoch"] >= 400, "ARI"].dropna() if "ARI" in history else pd.Series(dtype=float)
    metrics = {
        **primary_metrics,
        "dataset": args.dataset,
        "sample": args.sample,
        "platform": prepared.platform,
        "method": method,
        "run_tag": args.run_tag,
        "encoder_type": args.encoder,
        "selection": args.selection,
        "evaluation": args.evaluation,
        "seed": int(args.seed),
        "K_spatial": int(args.K_spatial),
        "alpha_spatial": float(args.alpha_spatial),
        "K_signal": int(args.K_signal),
        "alpha_signal": float(args.alpha_signal),
        "best_epoch": int(trained["epoch"]),
        "best_loss": float(trained["loss"]),
        "best_ARI_during_training": float(trained["ARI"]),
        "last_ARI_during_training": float(history["ARI"].dropna().iloc[-1]) if history["ARI"].notna().any() else math.nan,
        "mean_ARI_after_400": float(late.mean()) if not late.empty else math.nan,
        "srt_raw_ARI": float(srt_metrics["ARI"]),
        "frozen_clustering_ARI": float(frozen_metrics["ARI"]),
        "locked_baseline_ARI": float(baseline["baseline_ARI"]),
        "gain_vs_locked_baseline": float(primary_metrics["ARI"] - baseline["baseline_ARI"]),
        "labels_loaded_before_training": labels_loaded_before_training,
        "labels_in_loss_or_gradient": False,
        "ARI_guided_checkpoint": args.selection == "ari_oracle",
        "ARI_guided_parameters": False,
        "historically_exposed_by_SRT_di": True,
        "initializer": "torch_nn_linear_default" if args.encoder == "appnp" else "vendor_gcn",
        "reset_seed_each_epoch": bool(args.reset_seed_each_epoch),
        "runtime_seconds": float(trained["runtime_seconds"]),
        "wall_seconds": time.perf_counter() - started,
        "peak_rss_bytes": int(trained["peak_rss_bytes"]),
        "peak_vram_bytes": int(trained["peak_vram_bytes"]),
        "parameter_count": int(trained["parameter_count"]),
        "device": trained["device"],
    }

    torch.save(trained["model_state"], run_dir / "model.pt")
    torch.save(trained["H_spatial"], run_dir / "Hs.pt")
    torch.save(trained["H_signal"], run_dir / "Ha.pt")
    torch.save(trained["H_fused"], run_dir / "H_fused.pt")
    pd.DataFrame({"barcode": prepared.barcodes.astype(str), "domain": srt_prediction.astype(str)}).to_csv(
        run_dir / "predictions_srt_raw.csv", index=False
    )
    pd.DataFrame({"barcode": prepared.barcodes.astype(str), "domain": frozen_prediction.astype(str)}).to_csv(
        run_dir / "predictions_frozen.csv", index=False
    )
    primary_prediction = srt_prediction if args.evaluation == "srt_raw" else frozen_prediction
    pd.DataFrame({"barcode": prepared.barcodes.astype(str), "domain": primary_prediction.astype(str)}).to_csv(
        run_dir / "predictions.csv", index=False
    )
    write_json(run_dir / "metrics.json", metrics)
    write_json(
        run_dir / "resource_usage.json",
        {
            "runtime_seconds": trained["runtime_seconds"],
            "peak_rss_bytes": trained["peak_rss_bytes"],
            "peak_vram_bytes": trained["peak_vram_bytes"],
            "parameter_count": trained["parameter_count"],
            "device": trained["device"],
            "adjacency_layouts": trained["adjacency_layouts"],
        },
    )
    write_json(
        run_dir / "completion.json",
        {
            "status": "complete",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "selection": args.selection,
            "ARI": primary_metrics["ARI"],
        },
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
