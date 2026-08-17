"""Run full-training seed stability for the two fixed SiDMGF tracks."""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sidmgf_repro.data import (  # noqa: E402
    compute_r_gsva,
    compute_ssgsea,
    counts_x,
    dense_x,
    load_dlpfc_151507,
    preprocess,
    row_normalize,
    signal_graph,
    spatial_graph,
)
from sidmgf_repro.evaluation import (  # noqa: E402
    kmeans_cluster,
    leiden_cluster,
    metric_bundle,
    refine_labels,
)
from sidmgf_repro.experiment import (  # noqa: E402
    _base_history_row,
    append_search_history,
    load_config,
)
from sidmgf_repro.modeling import train  # noqa: E402
from sidmgf_repro.runtime import seed_everything  # noqa: E402


SEEDS = (0, 7, 42, 2020, 2026)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def load_main_seed(track: str) -> tuple[dict[str, object], np.ndarray]:
    latest = json.loads((ROOT / "runs" / track / "latest.json").read_text(encoding="utf-8"))
    metrics = latest["metrics"]
    predictions = pd.read_csv(ROOT / "predictions" / track / "151507_predictions.tsv", sep="\t")
    return metrics, predictions["prediction_primary"].astype(str).to_numpy()


def prepare_track(track: str) -> dict[str, object]:
    config, config_path = load_config(track)
    adata = preprocess(load_dlpfc_151507(), log1p=bool(config["preprocessing"]["log1p"]))
    cache = ROOT / "processed" / "pathway_activity" / track / "151507"
    if config["pathway"]["method"] == "ssgsea":
        activity = compute_ssgsea(adata, cache.with_suffix(".csv"), int(config["pathway"]["threads"]))
    else:
        activity = compute_r_gsva(adata, cache.with_suffix(".h5"), int(config["pathway"]["threads"]))
    spatial_binary = spatial_graph(np.asarray(adata.obsm["spatial"]), float(config["graphs"]["spatial_radius"]))
    signal_binary = signal_graph(activity, int(config["graphs"]["signal_k"]))
    spatial_norm = row_normalize(spatial_binary + sp.eye(adata.n_obs, dtype=np.float32))
    signal_norm = row_normalize(signal_binary + sp.eye(adata.n_obs, dtype=np.float32))
    target = dense_x(adata) if config["model"]["target"] == "scaled_expression" else counts_x(adata)
    return {
        "config": config,
        "config_path": config_path,
        "adata": adata,
        "features": dense_x(adata),
        "target": target,
        "spatial_binary": spatial_binary,
        "spatial_norm": spatial_norm,
        "signal_norm": signal_norm,
    }


def run_one(track: str, seed: int, prepared: dict[str, object]) -> tuple[dict[str, object], np.ndarray]:
    config = prepared["config"]
    config_path = prepared["config_path"]
    adata = prepared["adata"]
    truth = adata.obs["ground_truth"].astype(str).to_numpy()
    coords = np.asarray(adata.obsm["spatial"])
    run_id = f"{track}_151507_seed{seed}_stability"
    run_dir = ROOT / "runs" / "seed_stability" / track / run_id
    metrics_path = run_dir / "metrics.json"
    prediction_path = run_dir / "predictions.tsv"
    if metrics_path.exists() and prediction_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        prediction = pd.read_csv(prediction_path, sep="\t")["prediction"].astype(str).to_numpy()
        print(f"reuse completed {run_id} ARI={metrics['ARI']:.6f}", flush=True)
        return metrics, prediction

    run_dir.mkdir(parents=True, exist_ok=True)
    run_config = json.loads(json.dumps(config))
    run_config["seed"] = seed
    run_config["run_id"] = run_id
    write_json(run_dir / "config.json", run_config)
    started = time.perf_counter()
    try:
        seed_everything(seed)
        training_config = {
            **run_config["model"],
            "seed": seed,
            "selection": run_config["selection"]["criterion"],
            "reset_seed_each_epoch": bool(run_config["selection"].get("reset_seed_each_epoch", False)),
        }
        result = train(
            features_np=prepared["features"],
            target_np=prepared["target"],
            spatial_adj=prepared["spatial_norm"],
            signal_adj=prepared["signal_norm"],
            spatial_binary=prepared["spatial_binary"],
            labels=truth if training_config["selection"] == "ari" else None,
            config=training_config,
            checkpoint_path=ROOT / "checkpoints" / "seed_stability" / track / f"151507_seed{seed}.pt",
            history_path=run_dir / "training_history.csv",
        )
        if track == "repo_default":
            raw = result["clusters"]
            if raw is None:
                raw = kmeans_cluster(result["embedding"], len(np.unique(truth)), seed)
        else:
            raw, _ = leiden_cluster(
                result["embedding"],
                resolution=float(run_config["clustering"]["resolution"]),
                seed=seed,
                n_neighbors=int(run_config["clustering"]["n_neighbors"]),
            )
        prediction = refine_labels(coords, np.asarray(raw, dtype=str), int(run_config["clustering"]["refinement_neighbors"]))
        bundle = metric_bundle(truth, prediction, result["embedding"], prepared["spatial_binary"])
        metrics = {
            "track": track,
            "run_id": run_id,
            "sample": "151507",
            "seed": seed,
            "best_epoch": result["best_epoch"],
            "training_selection": training_config["selection"],
            "ARI_guided": bool(run_config["selection"]["ari_guided"]),
            **bundle,
            "runtime_seconds": result["runtime_seconds"],
            "wall_seconds_including_cached_preprocessing": time.perf_counter() - started,
            "peak_RAM_bytes": result["peak_rss_bytes"],
            "peak_VRAM_bytes": result["peak_vram_bytes"],
            "device": result["device"],
        }
        write_json(metrics_path, metrics)
        pd.DataFrame({"barcode": adata.obs_names, "ground_truth": truth, "prediction": prediction}).to_csv(
            prediction_path, sep="\t", index=False
        )
        np.save(run_dir / "embedding.npy", result["embedding"])
        append_search_history(
            {
                **_base_history_row(track, run_id, config_path, seed),
                "changed_parameters": json.dumps({"seed": seed}),
                "change_reason": "full-training seed stability audit",
                "ARI": metrics["ARI"],
                "NMI": metrics["NMI"],
                "F1": metrics["F1_macro_hungarian"],
                "SC": metrics["SC"],
                "DB": metrics["DB"],
                "runtime": metrics["runtime_seconds"],
                "peak_RAM": metrics["peak_RAM_bytes"],
                "peak_VRAM": metrics["peak_VRAM_bytes"],
                "selected": False,
                "selection_reason": "stability audit; not eligible for primary-result selection",
                "ARI_guided": metrics["ARI_guided"],
                "failure": "",
                "notes": "same 500-epoch track configuration; only seed changed",
            }
        )
        print(f"completed {run_id} ARI={metrics['ARI']:.6f}", flush=True)
        return metrics, prediction
    except Exception as exc:
        failure = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        write_json(run_dir / "failure.json", failure)
        append_search_history(
            {
                **_base_history_row(track, run_id, config_path, seed),
                "changed_parameters": json.dumps({"seed": seed}),
                "change_reason": "full-training seed stability audit",
                "selected": False,
                "ARI_guided": bool(config["selection"]["ari_guided"]),
                "failure": failure["error"],
                "notes": "traceback retained in seed-stability run directory",
            }
        )
        raise


def main() -> None:
    stability_rows: list[dict[str, object]] = []
    runtime_rows: list[dict[str, object]] = []
    for track in ("repo_default", "paper_description"):
        main_metrics, main_prediction = load_main_seed(track)
        metrics_by_seed: dict[int, dict[str, object]] = {42: main_metrics}
        predictions_by_seed: dict[int, np.ndarray] = {42: main_prediction}
        prepared = prepare_track(track)
        for seed in SEEDS:
            if seed == 42:
                continue
            metrics_by_seed[seed], predictions_by_seed[seed] = run_one(track, seed, prepared)
        for seed in SEEDS:
            metrics = metrics_by_seed[seed]
            stability_rows.append(
                {
                    "track": track,
                    "seed": seed,
                    "model_training_rerun": seed != 42,
                    "ARI": metrics["ARI"],
                    "NMI": metrics["NMI"],
                    "F1_macro_hungarian": metrics["F1_macro_hungarian"],
                    "SC": metrics["SC"],
                    "DB": metrics["DB"],
                    "n_clusters": metrics["n_clusters"],
                    "pairwise_ARI_to_seed42": adjusted_rand_score(main_prediction, predictions_by_seed[seed]),
                    "best_epoch": metrics.get("best_epoch", ""),
                    "runtime_seconds": metrics["runtime_seconds"],
                    "peak_RAM_bytes": metrics.get("peak_RAM_bytes", ""),
                    "peak_VRAM_bytes": metrics.get("peak_VRAM_bytes", ""),
                    "ARI_guided": metrics["ARI_guided"],
                }
            )
            runtime_rows.append(
                {
                    "track": track,
                    "run_id": metrics["run_id"],
                    "seed": seed,
                    "runtime_seconds": metrics["runtime_seconds"],
                    "peak_RAM_bytes": metrics.get("peak_RAM_bytes", ""),
                    "peak_VRAM_bytes": metrics.get("peak_VRAM_bytes", ""),
                    "device": metrics.get("device", "cuda"),
                }
            )
    target = json.loads((ROOT / "runs" / "paper_target" / "latest.json").read_text(encoding="utf-8"))["metrics"]
    runtime_rows.append(
        {
            "track": "paper_target",
            "run_id": target["run_id"],
            "seed": target["seed"],
            "runtime_seconds": target["runtime_seconds"],
            "peak_RAM_bytes": "not independently sampled (post hoc CPU search)",
            "peak_VRAM_bytes": 0,
            "device": "cpu",
        }
    )
    metrics_dir = ROOT / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stability_rows).to_csv(metrics_dir / "seed_stability.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(metrics_dir / "runtime_memory.csv", index=False)
    summary = (
        pd.DataFrame(stability_rows)
        .groupby("track")["ARI"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    summary.to_csv(metrics_dir / "seed_stability_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
