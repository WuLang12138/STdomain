"""End-to-end execution of the three DLPFC 151507 reproduction tracks."""

from __future__ import annotations

import csv
import json
import math
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

from .data import (
    compute_r_gsva,
    compute_ssgsea,
    counts_x,
    dense_x,
    graph_stats,
    load_dlpfc_151507,
    preprocess,
    row_normalize,
    signal_graph,
    spatial_graph,
)
from .evaluation import (
    attention_plot,
    confusion_plot,
    embedding_plot,
    kmeans_cluster,
    leiden_cluster,
    marker_diagnostics,
    metric_bundle,
    refine_labels,
    save_metrics,
    spatial_plot,
    training_plot,
)
from .modeling import train
from .runtime import ROOT, seed_everything


COMMIT = "b418d3e9fd494120b5a5acdc06c40411b9162fb2"
ENVIRONMENT = "sidmgf_repro"


class Tee:
    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(track: str) -> tuple[dict[str, Any], Path]:
    path = ROOT / "configs" / f"{track}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")), path


def _data_version() -> str:
    manifest = pd.read_csv(ROOT / "provenance" / "data_manifest.tsv", sep="\t")
    row = manifest[manifest["relative_path"] == "data/DLPFC/151507/filtered_feature_bc_matrix.h5"]
    return str(row.iloc[0]["sha256"])


def append_search_history(row: dict[str, Any]) -> None:
    path = ROOT / "runs" / "parameter_search_history.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "run_id", "datetime", "dataset", "sample", "track", "environment", "commit", "seed",
        "data_version", "config_file", "changed_parameters", "change_reason", "ARI", "NMI", "F1",
        "SC", "DB", "runtime", "peak_RAM", "peak_VRAM", "selected", "selection_reason", "ARI_guided",
        "failure", "notes",
    ]
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fields})


def _base_history_row(track: str, run_id: str, config_path: Path, seed: int) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "datetime": utc_now(),
        "dataset": "DLPFC",
        "sample": "151507",
        "track": track,
        "environment": ENVIRONMENT,
        "commit": COMMIT,
        "seed": seed,
        "data_version": _data_version(),
        "config_file": config_path.relative_to(ROOT).as_posix(),
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _write_predictions(track: str, adata: Any, predicted: np.ndarray, raw: np.ndarray) -> Path:
    path = ROOT / "predictions" / track / "151507_predictions.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "barcode": adata.obs_names,
            "ground_truth": adata.obs["ground_truth"].astype(str).values,
            "prediction_raw": raw.astype(str),
            "prediction_primary": predicted.astype(str),
        }
    ).to_csv(path, sep="\t", index=False)
    return path


def _save_arrays(track: str, result: dict[str, Any]) -> Path:
    path = ROOT / "embeddings" / track / "151507.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        embedding=result["embedding"],
        mean=result["mean"],
        attention=result["attention"],
        clusters=np.asarray(result["clusters"] if result["clusters"] is not None else [], dtype=str),
        best_epoch=np.asarray([result["best_epoch"]]),
    )
    return path


def _generate_outputs(
    *,
    track: str,
    config: dict[str, Any],
    adata: Any,
    result: dict[str, Any],
    spatial_binary: sp.spmatrix,
    raw_prediction: np.ndarray,
    primary_prediction: np.ndarray,
    run_dir: Path,
    primary_metrics: dict[str, Any],
) -> None:
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    truth = adata.obs["ground_truth"].astype(str).to_numpy()
    figure_dir = ROOT / "figures" / track / "151507"
    spatial_plot(
        coords,
        [
            ("Ground truth", truth),
            (f"{track}: raw", raw_prediction),
            (f"{track}: primary, ARI={primary_metrics['ARI']:.3f}", primary_prediction),
        ],
        figure_dir / "spatial_domains.png",
    )
    confusion_plot(truth, primary_prediction, figure_dir / "confusion_matrix.png")
    training_plot(result["history"], figure_dir / "training_curve.png")
    umap = embedding_plot(result["embedding"], truth, primary_prediction, figure_dir / "embedding_umap.png", int(config["seed"]))
    attention_plot(coords, result["attention"], figure_dir / "attention.png")
    marker_rows = marker_diagnostics(
        adata,
        result["mean"],
        spatial_binary,
        run_dir / "marker_diagnostics.tsv",
        figure_dir / "marker_raw_reconstructed.png",
    )
    np.savez(run_dir / "plot_coordinates.npz", spatial=coords, umap=umap)
    _write_json(run_dir / "marker_diagnostics.json", marker_rows)


def run_training_track(track: str) -> dict[str, Any]:
    if track not in {"repo_default", "paper_description"}:
        raise ValueError(track)
    config, config_path = load_config(track)
    seed = int(config["seed"])
    run_id = str(config["run_id"])
    run_dir = ROOT / "runs" / track / "151507" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / "logs" / track / f"{run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    original_stdout, original_stderr = sys.stdout, sys.stderr
    with log_path.open("a", encoding="utf-8") as log_handle:
        sys.stdout = Tee(original_stdout, log_handle)
        sys.stderr = Tee(original_stderr, log_handle)
        started = time.perf_counter()
        history_base = _base_history_row(track, run_id, config_path, seed)
        try:
            print(f"start track={track} run_id={run_id} utc={utc_now()}", flush=True)
            _write_json(run_dir / "config.json", config)
            shutil.copy2(config_path, run_dir / config_path.name)
            seed_everything(seed)
            adata = preprocess(load_dlpfc_151507(), log1p=bool(config["preprocessing"]["log1p"]))
            _write_json(
                run_dir / "preprocessing_summary.json",
                {
                    "spots": adata.n_obs,
                    "genes": adata.n_vars,
                    "labels": adata.obs["ground_truth"].value_counts().to_dict(),
                    "log1p": config["preprocessing"]["log1p"],
                    "normalization_target": config["preprocessing"]["normalization_target"],
                    "scale_zero_center": False,
                },
            )

            signal_cache = ROOT / "processed" / "pathway_activity" / track / "151507"
            if config["pathway"]["method"] == "ssgsea":
                activity = compute_ssgsea(adata, signal_cache.with_suffix(".csv"), int(config["pathway"]["threads"]))
            else:
                activity = compute_r_gsva(adata, signal_cache.with_suffix(".h5"), int(config["pathway"]["threads"]))
            adata.obsm["signal"] = activity
            spatial_binary = spatial_graph(np.asarray(adata.obsm["spatial"]), float(config["graphs"]["spatial_radius"]))
            signal_binary = signal_graph(activity, int(config["graphs"]["signal_k"]))
            spatial_norm = row_normalize(spatial_binary + sp.eye(adata.n_obs, dtype=np.float32))
            signal_norm = row_normalize(signal_binary + sp.eye(adata.n_obs, dtype=np.float32))
            stats = {
                "spatial": graph_stats(spatial_binary),
                "signal": graph_stats(signal_binary),
                "signal_activity_shape": list(activity.shape),
            }
            _write_json(run_dir / "graph_statistics.json", stats)
            print(f"graphs spatial={stats['spatial']} signal={stats['signal']}", flush=True)

            target = dense_x(adata) if config["model"]["target"] == "scaled_expression" else counts_x(adata)
            training_config = {
                **config["model"],
                "seed": seed,
                "selection": config["selection"]["criterion"],
                "reset_seed_each_epoch": bool(config["selection"].get("reset_seed_each_epoch", False)),
            }
            result = train(
                features_np=dense_x(adata),
                target_np=target,
                spatial_adj=spatial_norm,
                signal_adj=signal_norm,
                spatial_binary=spatial_binary,
                labels=adata.obs["ground_truth"].astype(str).to_numpy() if training_config["selection"] == "ari" else None,
                config=training_config,
                checkpoint_path=ROOT / "checkpoints" / track / "151507_latest.pt",
                history_path=run_dir / "training_history.csv",
            )
            (ROOT / "models" / track).mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "checkpoints" / track / "151507_latest.pt", ROOT / "models" / track / "151507_best.pt")

            truth = adata.obs["ground_truth"].astype(str).to_numpy()
            if track == "repo_default":
                if result["clusters"] is None:
                    raw_prediction = kmeans_cluster(result["embedding"], len(np.unique(truth)))
                else:
                    raw_prediction = np.asarray(result["clusters"], dtype=str)
            else:
                raw_prediction, _ = leiden_cluster(
                    result["embedding"],
                    resolution=float(config["clustering"]["resolution"]),
                    seed=seed,
                    n_neighbors=int(config["clustering"]["n_neighbors"]),
                )
            refined_prediction = refine_labels(
                np.asarray(adata.obsm["spatial"]), raw_prediction, int(config["clustering"]["refinement_neighbors"])
            )
            primary_prediction = refined_prediction if bool(config["clustering"]["primary_is_refined"]) else raw_prediction
            metrics_raw = metric_bundle(truth, raw_prediction, result["embedding"], spatial_binary)
            metrics_refined = metric_bundle(truth, refined_prediction, result["embedding"], spatial_binary)
            metrics_primary = metrics_refined if bool(config["clustering"]["primary_is_refined"]) else metrics_raw
            metrics = {
                "track": track,
                "run_id": run_id,
                "dataset": "DLPFC",
                "sample": "151507",
                "paper_reference_ARI": 0.660,
                "n_spots": adata.n_obs,
                "n_genes": adata.n_vars,
                "seed": seed,
                "best_epoch": result["best_epoch"],
                "training_selection": config["selection"]["criterion"],
                "ARI_guided": bool(config["selection"]["ari_guided"]),
                "primary_prediction": "refined" if bool(config["clustering"]["primary_is_refined"]) else "raw",
                **metrics_primary,
                "raw": metrics_raw,
                "refined": metrics_refined,
                "runtime_seconds": result["runtime_seconds"],
                "peak_RAM_bytes": result["peak_rss_bytes"],
                "peak_VRAM_bytes": result["peak_vram_bytes"],
                "device": result["device"],
                "graph_statistics": stats,
            }
            _write_json(run_dir / "metrics.json", metrics)
            _write_json(
                run_dir / "runtime_memory.json",
                {
                    "runtime_seconds": result["runtime_seconds"],
                    "wall_seconds_including_preprocessing": time.perf_counter() - started,
                    "peak_RAM_bytes": result["peak_rss_bytes"],
                    "peak_VRAM_bytes": result["peak_vram_bytes"],
                    "device": result["device"],
                },
            )
            _write_predictions(track, adata, primary_prediction, raw_prediction)
            _save_arrays(track, result)
            save_metrics(ROOT / "metrics" / f"{track}_metrics.csv", metrics)
            _generate_outputs(
                track=track,
                config=config,
                adata=adata,
                result=result,
                spatial_binary=spatial_binary,
                raw_prediction=raw_prediction,
                primary_prediction=primary_prediction,
                run_dir=run_dir,
                primary_metrics=metrics_primary,
            )
            _write_json(ROOT / "runs" / track / "latest.json", {"run_id": run_id, "status": "completed", "metrics": metrics})
            append_search_history(
                {
                    **history_base,
                    "changed_parameters": json.dumps(config, ensure_ascii=False, sort_keys=True),
                    "change_reason": "fixed track definition",
                    "ARI": metrics_primary["ARI"],
                    "NMI": metrics_primary["NMI"],
                    "F1": metrics_primary["F1_macro_hungarian"],
                    "SC": metrics_primary["SC"],
                    "DB": metrics_primary["DB"],
                    "runtime": result["runtime_seconds"],
                    "peak_RAM": result["peak_rss_bytes"],
                    "peak_VRAM": result["peak_vram_bytes"],
                    "selected": True,
                    "selection_reason": "the only fixed default/description run",
                    "ARI_guided": config["selection"]["ari_guided"],
                    "failure": "",
                    "notes": config["notes"],
                }
            )
            print(f"completed track={track} ARI={metrics_primary['ARI']:.6f}", flush=True)
            return metrics
        except Exception as exc:
            failure = {"status": "failed", "error": str(exc), "traceback": traceback.format_exc(), "utc": utc_now()}
            _write_json(run_dir / "failure.json", failure)
            append_search_history(
                {
                    **history_base,
                    "changed_parameters": json.dumps(config, ensure_ascii=False, sort_keys=True),
                    "change_reason": "fixed track definition",
                    "selected": False,
                    "ARI_guided": config.get("selection", {}).get("ari_guided", False),
                    "failure": f"{type(exc).__name__}: {exc}",
                    "notes": "full traceback retained in run failure.json",
                }
            )
            print(traceback.format_exc(), flush=True)
            raise
        finally:
            sys.stdout, sys.stderr = original_stdout, original_stderr


def run_paper_target() -> dict[str, Any]:
    track = "paper_target"
    config, config_path = load_config(track)
    run_id = str(config["run_id"])
    seed = int(config["seed"])
    run_dir = ROOT / "runs" / track / "151507" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config.json", config)
    shutil.copy2(config_path, run_dir / config_path.name)
    base = _base_history_row(track, run_id, config_path, seed)
    started = time.perf_counter()

    adata = preprocess(load_dlpfc_151507(), log1p=True)
    truth = adata.obs["ground_truth"].astype(str).to_numpy()
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    spatial_binary = spatial_graph(coords, float(config["spatial_radius"]))
    sources: dict[str, dict[str, np.ndarray]] = {}
    for source in config["embedding_sources"]:
        path = ROOT / "embeddings" / source / "151507.npz"
        if not path.exists():
            raise FileNotFoundError(f"required base embedding missing: {path}")
        archive = np.load(path)
        sources[source] = {key: archive[key] for key in archive.files}

    trials: list[dict[str, Any]] = []
    trial_predictions: dict[str, np.ndarray] = {}

    def record(source: str, method: str, parameter: dict[str, Any], prediction: np.ndarray) -> None:
        embedding = sources[source]["embedding"]
        for refinement in config["refinement_neighbors"]:
            refined = refine_labels(coords, prediction, int(refinement))
            metrics = metric_bundle(truth, refined, embedding, spatial_binary)
            trial_id = f"{run_id}_{len(trials):03d}"
            row = {
                "trial_id": trial_id,
                "embedding_source": source,
                "clustering": method,
                "parameters": json.dumps({**parameter, "refinement_neighbors": refinement}, sort_keys=True),
                **{key: metrics[key] for key in ["ARI", "NMI", "F1_macro_hungarian", "SC", "DB", "n_clusters", "isolated_domain_ratio"]},
            }
            trials.append(row)
            trial_predictions[trial_id] = refined

    for source, arrays in sources.items():
        embedding = arrays["embedding"]
        if source == "repo_default" and arrays.get("clusters", np.asarray([])).size:
            record(source, "repository_retained_kmeans", {}, arrays["clusters"].astype(str))
        for km_seed in config["kmeans_seeds"]:
            prediction = kmeans_cluster(embedding, len(np.unique(truth)), int(km_seed))
            record(source, "kmeans", {"seed": int(km_seed), "n_clusters": len(np.unique(truth))}, prediction)
        for resolution in config["leiden_resolutions"]:
            prediction, _ = leiden_cluster(
                embedding,
                resolution=float(resolution),
                seed=seed,
                n_neighbors=int(config["leiden_n_neighbors"]),
            )
            record(source, "leiden", {"resolution": float(resolution), "n_neighbors": config["leiden_n_neighbors"]}, prediction)

    trial_frame = pd.DataFrame(trials).sort_values(["ARI", "NMI"], ascending=False).reset_index(drop=True)
    selected = trial_frame.iloc[0].to_dict()
    selected_id = str(selected["trial_id"])
    selected_prediction = trial_predictions[selected_id]
    selected_source = str(selected["embedding_source"])
    selected_arrays = sources[selected_source]
    primary = metric_bundle(truth, selected_prediction, selected_arrays["embedding"], spatial_binary)
    trial_frame["selected"] = trial_frame["trial_id"] == selected_id
    trial_frame.to_csv(run_dir / "parameter_trials.csv", index=False)

    for trial in trials:
        is_selected = trial["trial_id"] == selected_id
        append_search_history(
            {
                **base,
                "run_id": trial["trial_id"],
                "changed_parameters": json.dumps(
                    {"embedding_source": trial["embedding_source"], "clustering": trial["clustering"], "parameters": trial["parameters"]},
                    ensure_ascii=False,
                ),
                "change_reason": "bounded clustering and spatial-refinement search after fixed tracks",
                "ARI": trial["ARI"],
                "NMI": trial["NMI"],
                "F1": trial["F1_macro_hungarian"],
                "SC": trial["SC"],
                "DB": trial["DB"],
                "runtime": time.perf_counter() - started,
                "peak_RAM": "",
                "peak_VRAM": "",
                "selected": is_selected,
                "selection_reason": "highest ARI then NMI" if is_selected else "not highest ARI",
                "ARI_guided": True,
                "failure": "",
                "notes": "ground truth used only for post hoc parameter ranking, not embedding learning",
            }
        )

    result = {
        "embedding": selected_arrays["embedding"],
        "mean": selected_arrays["mean"],
        "attention": selected_arrays["attention"],
        "clusters": selected_prediction,
        "best_epoch": int(selected_arrays["best_epoch"][0]),
        "history": pd.read_csv(
            ROOT / "runs" / selected_source / "151507" / f"{selected_source}_151507_seed42" / "training_history.csv"
        ).to_dict("records"),
    }
    metrics = {
        "track": track,
        "run_id": run_id,
        "dataset": "DLPFC",
        "sample": "151507",
        "paper_reference_ARI": 0.660,
        "n_spots": adata.n_obs,
        "n_genes": adata.n_vars,
        "seed": seed,
        "ARI_guided": True,
        "selection_scope": "bounded post hoc clustering/refinement search",
        "selected_trial": selected,
        **primary,
        "runtime_seconds": time.perf_counter() - started,
    }
    _write_json(run_dir / "metrics.json", metrics)
    save_metrics(ROOT / "metrics" / "paper_target_metrics.csv", metrics)
    _write_predictions(track, adata, selected_prediction, selected_prediction)
    _save_arrays(track, result)
    _generate_outputs(
        track=track,
        config=config,
        adata=adata,
        result=result,
        spatial_binary=spatial_binary,
        raw_prediction=selected_prediction,
        primary_prediction=selected_prediction,
        run_dir=run_dir,
        primary_metrics=primary,
    )
    _write_json(ROOT / "runs" / track / "latest.json", {"run_id": run_id, "status": "completed", "metrics": metrics})
    print(f"completed track=paper_target selected={selected_id} ARI={primary['ARI']:.6f}", flush=True)
    return metrics
