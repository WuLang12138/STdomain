"""Run three auditable tracks on labeled non-DLPFC paper datasets."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sidmgf_repro.data import (  # noqa: E402
    compute_r_gsva, compute_ssgsea, counts_x, dense_x, preprocess, row_normalize,
    signal_graph, spatial_graph,
)
from sidmgf_repro.evaluation import (  # noqa: E402
    kmeans_cluster, leiden_cluster, metric_bundle, refine_labels, spatial_plot,
)
from sidmgf_repro.experiment import _base_history_row, append_search_history  # noqa: E402
from sidmgf_repro.modeling import train  # noqa: E402
from sidmgf_repro.runtime import patch_threadpoolctl, seed_everything  # noqa: E402

patch_threadpoolctl()
import scanpy as sc  # noqa: E402


CONFIG_PATH = ROOT / "configs" / "standard_datasets.yaml"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def load_dataset(spec: dict[str, Any]) -> Any:
    if spec["kind"] == "visium":
        path = ROOT / "data" / spec["source"]
        adata = sc.read_visium(path, count_file="filtered_feature_bc_matrix.h5", load_images=True)
        metadata = pd.read_csv(path / "metadata.tsv", sep="\t").set_index("ID")
        common = adata.obs_names.intersection(metadata.index)
        adata = adata[common].copy()
        adata.obs["ground_truth"] = metadata.loc[common, spec["label_column"]].astype(object).values
    else:
        adata = sc.read_h5ad(ROOT / "data" / spec["source"])
        adata.obs["ground_truth"] = adata.obs[spec["label_column"]].astype(object).values
        if spec.get("exclude_label") is not None:
            adata = adata[adata.obs["ground_truth"].astype(str) != str(spec["exclude_label"])].copy()
    adata.var_names_make_unique()
    adata = adata[adata.obs["ground_truth"].notna()].copy()
    adata.obs["ground_truth"] = adata.obs["ground_truth"].astype("category")
    if "spatial" not in adata.obsm:
        raise ValueError(f"{spec['name']} has no spatial coordinates")
    if adata.n_obs != int(spec["expected_spots"]):
        raise ValueError(f"{spec['name']} spots={adata.n_obs}, expected={spec['expected_spots']}")
    if adata.obs["ground_truth"].nunique() != int(spec["expected_classes"]):
        raise ValueError(f"{spec['name']} classes do not match predeclared count")
    return adata


def choose_radius(coords: np.ndarray, spec: dict[str, Any]) -> float:
    if "spatial_radius" in spec:
        return float(spec["spatial_radius"])
    k = int(spec["adaptive_spatial_neighbors"])
    distances = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(coords, return_distance=True)[0][:, -1]
    return float(np.quantile(distances, 0.90) * 1.001)


def gene_sets(spec: dict[str, Any]) -> Path:
    filename = "gene_sets.gmt" if spec["species"] == "human" else "gene_sets_mmu.gmt"
    return ROOT / "data" / "kegg" / filename


def run_training(spec: dict[str, Any], common: dict[str, Any], track: str) -> dict[str, Any]:
    name = spec["name"]
    run_id = f"{track}_{name}_seed42"
    run_dir = ROOT / "runs" / track / name / run_id
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(f"reuse {run_id} ARI={metrics['ARI']:.6f}", flush=True)
        return metrics
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_adata = load_dataset(spec)
    adata = preprocess(raw_adata, log1p=track == "paper_description", n_top_genes=min(3000, raw_adata.n_vars))
    truth = adata.obs["ground_truth"].astype(str).to_numpy()
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    radius = choose_radius(coords, spec)
    cache = ROOT / "processed" / "pathway_activity" / track / name
    minimum = int(spec["pathway_min_size"])
    if track == "repo_default":
        activity = compute_ssgsea(adata, cache.with_suffix(".csv"), 10, gene_sets=gene_sets(spec), min_size=minimum)
    else:
        activity = compute_r_gsva(adata, cache.with_suffix(".h5"), int(common["gsva_threads"]), gene_sets=gene_sets(spec), min_size=minimum)
    spatial_binary = spatial_graph(coords, radius)
    signal_binary = signal_graph(activity, min(int(common["signal_k"]), max(1, adata.n_obs - 1)))
    spatial_norm = row_normalize(spatial_binary + sp.eye(adata.n_obs, dtype=np.float32))
    signal_norm = row_normalize(signal_binary + sp.eye(adata.n_obs, dtype=np.float32))
    features = dense_x(adata)
    target = features if track == "repo_default" else counts_x(adata)
    training_config = {
        "hidden1": common["hidden1"], "hidden2": common["hidden2"], "dropout": common["dropout"],
        "epochs": common["epochs"], "learning_rate": common["learning_rate"],
        "weight_decay": common["weight_decay"], "zinb_weight": common["zinb_weight"],
        "structure_weight": common["structure_weight"], "seed": common["seed"],
        "selection": "ari" if track == "repo_default" else "loss",
        "reset_seed_each_epoch": track == "repo_default",
    }
    record = {"dataset": spec, "track": track, "radius": radius, "pathways": activity.shape[1], "training": training_config}
    write_json(run_dir / "config.json", record)
    seed_everything(int(common["seed"]))
    trained = train(
        features_np=features, target_np=target, spatial_adj=spatial_norm, signal_adj=signal_norm,
        spatial_binary=spatial_binary, labels=truth if track == "repo_default" else None,
        config=training_config, checkpoint_path=ROOT / "checkpoints" / track / name / "latest.pt",
        history_path=run_dir / "training_history.csv",
    )
    if track == "repo_default":
        raw = np.asarray(trained["clusters"], dtype=str)
        prediction = refine_labels(coords, raw, int(common["refinement_neighbors"]))
    else:
        prediction, _ = leiden_cluster(trained["embedding"], resolution=float(common["paper_leiden_resolution"]), seed=int(common["seed"]), n_neighbors=15)
    bundle = metric_bundle(truth, prediction, trained["embedding"], spatial_binary)
    metrics = {
        "dataset": name, "sample": name, "track": track, "n_spots": adata.n_obs, "n_genes": adata.n_vars,
        "paper_reference_ARI": spec["paper_ARI"], **bundle, "seed": common["seed"],
        "best_epoch": trained["best_epoch"], "runtime_seconds": trained["runtime_seconds"],
        "peak_RAM_bytes": trained["peak_rss_bytes"], "peak_VRAM_bytes": trained["peak_vram_bytes"],
        "ARI_guided": track == "repo_default", "training_selection": training_config["selection"],
        "spatial_radius": radius, "pathway_count": activity.shape[1], "pathway_min_size": minimum,
    }
    write_json(metrics_path, metrics)
    pd.DataFrame({"barcode": adata.obs_names, "ground_truth": truth, "prediction": prediction}).to_csv(run_dir / "predictions.tsv", sep="\t", index=False)
    embedding_path = ROOT / "embeddings" / f"{track}_{name}.npz"
    embedding_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(embedding_path, embedding=trained["embedding"], mean=trained["mean"], attention=trained["attention"], clusters=prediction, barcodes=np.asarray(adata.obs_names, dtype=str))
    spatial_plot(coords, [("Ground truth", truth), (f"{track} ARI={bundle['ARI']:.3f}", prediction)], ROOT / "figures" / track / name / "spatial.png")
    append_search_history(
        {
            **_base_history_row(track, run_id, CONFIG_PATH, int(common["seed"])), "dataset": name, "sample": name,
            "changed_parameters": json.dumps(record, sort_keys=True), "change_reason": "predeclared standard-dataset track",
            "ARI": bundle["ARI"], "NMI": bundle["NMI"], "F1": bundle["F1_macro_hungarian"], "SC": bundle["SC"], "DB": bundle["DB"],
            "runtime": trained["runtime_seconds"], "peak_RAM": trained["peak_rss_bytes"], "peak_VRAM": trained["peak_vram_bytes"],
            "selected": True, "selection_reason": "fixed track result", "ARI_guided": track == "repo_default", "failure": "",
            "notes": f"pathway min_size={minimum}; no evaluation spots removed beyond predeclared exclusions",
        }
    )
    print(f"completed {run_id} ARI={bundle['ARI']:.6f}", flush=True)
    del trained, adata, raw_adata, features, target, activity
    gc.collect(); torch.cuda.empty_cache()
    return metrics


def run_target(spec: dict[str, Any], common: dict[str, Any]) -> dict[str, Any]:
    name = spec["name"]
    run_id = f"paper_target_{name}_bounded"
    run_dir = ROOT / "runs" / "paper_target" / name / run_id
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(f"reuse {run_id} ARI={metrics['ARI']:.6f}", flush=True)
        return metrics
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_adata = load_dataset(spec)
    adata = preprocess(raw_adata, log1p=True, n_top_genes=min(3000, raw_adata.n_vars))
    truth = adata.obs["ground_truth"].astype(str).to_numpy()
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    spatial_binary = spatial_graph(coords, choose_radius(coords, spec))
    trials, predictions = [], {}
    for source in ("repo_default", "paper_description"):
        archive = np.load(ROOT / "embeddings" / f"{source}_{name}.npz")
        embedding = archive["embedding"]
        for km_seed in common["target_kmeans_seeds"]:
            raw = kmeans_cluster(embedding, len(np.unique(truth)), int(km_seed))
            for refinement in common["target_refinement_neighbors"]:
                prediction = refine_labels(coords, raw, int(refinement))
                bundle = metric_bundle(truth, prediction, embedding, spatial_binary)
                trial_id = f"{run_id}_{len(trials):03d}"
                row = {"trial_id": trial_id, "source": source, "kmeans_seed": km_seed, "refinement": refinement, **bundle}
                trials.append(row); predictions[trial_id] = prediction
    frame = pd.DataFrame(trials).sort_values(["ARI", "NMI"], ascending=False).reset_index(drop=True)
    selected = frame.iloc[0].to_dict(); selected_id = str(selected["trial_id"])
    frame["selected"] = frame["trial_id"] == selected_id
    frame.to_csv(run_dir / "parameter_trials.csv", index=False)
    prediction = predictions[selected_id]
    source = str(selected["source"])
    archive = np.load(ROOT / "embeddings" / f"{source}_{name}.npz")
    bundle = metric_bundle(truth, prediction, archive["embedding"], spatial_binary)
    metrics = {"dataset": name, "sample": name, "track": "paper_target", "n_spots": adata.n_obs, "n_genes": adata.n_vars, "paper_reference_ARI": spec["paper_ARI"], **bundle, "seed": common["seed"], "ARI_guided": True, "candidate_count": len(frame), "selected_trial": selected}
    write_json(metrics_path, metrics)
    pd.DataFrame({"barcode": adata.obs_names, "ground_truth": truth, "prediction": prediction}).to_csv(run_dir / "predictions.tsv", sep="\t", index=False)
    spatial_plot(coords, [("Ground truth", truth), (f"paper_target ARI={bundle['ARI']:.3f}", prediction)], ROOT / "figures" / "paper_target" / name / "spatial.png")
    for trial in trials:
        append_search_history(
            {
                **_base_history_row("paper_target", trial["trial_id"], CONFIG_PATH, int(common["seed"])), "dataset": name, "sample": name,
                "changed_parameters": json.dumps({k: trial[k] for k in ("source", "kmeans_seed", "refinement")}), "change_reason": "predeclared standard-dataset target search",
                "ARI": trial["ARI"], "NMI": trial["NMI"], "F1": trial["F1_macro_hungarian"], "SC": trial["SC"], "DB": trial["DB"],
                "selected": trial["trial_id"] == selected_id, "selection_reason": "highest ARI then NMI" if trial["trial_id"] == selected_id else "not selected",
                "ARI_guided": True, "failure": "", "notes": "post hoc clustering only; embeddings fixed before labels rank candidates",
            }
        )
    print(f"completed {run_id} selected={selected_id} ARI={bundle['ARI']:.6f}", flush=True)
    return metrics


def main() -> None:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    rows = []
    for spec in config["datasets"]:
        for track in ("repo_default", "paper_description"):
            rows.append(run_training(spec, config, track))
        rows.append(run_target(spec, config))
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "metrics" / "standard_labeled_metrics.csv", index=False)
    print(frame[["dataset", "track", "ARI", "NMI", "F1_macro_hungarian", "n_clusters", "ARI_guided"]].to_string(index=False))


if __name__ == "__main__":
    main()
