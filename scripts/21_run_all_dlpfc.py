"""Run fixed repository-default SiDMGF on all twelve DLPFC slices."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sidmgf_repro.data import (  # noqa: E402
    compute_ssgsea, dense_x, load_dlpfc, preprocess, row_normalize, signal_graph, spatial_graph,
)
from sidmgf_repro.evaluation import metric_bundle, refine_labels, spatial_plot  # noqa: E402
from sidmgf_repro.experiment import _base_history_row, append_search_history  # noqa: E402
from sidmgf_repro.modeling import train  # noqa: E402
from sidmgf_repro.runtime import seed_everything  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def run_sample(sample: str, base: dict[str, object], config: dict[str, object], config_path: Path) -> dict[str, object]:
    run_id = f"repo_default_DLPFC_{sample}_seed42"
    run_dir = ROOT / "runs" / "repo_default" / "DLPFC_all" / sample / run_id
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(f"reuse {sample} ARI={result['ARI']:.6f}", flush=True)
        return result
    run_dir.mkdir(parents=True, exist_ok=True)
    adata = preprocess(load_dlpfc(sample), log1p=False)
    truth = adata.obs["ground_truth"].astype(str).to_numpy()
    coords = np.asarray(adata.obsm["spatial"])
    activity = compute_ssgsea(
        adata, ROOT / "processed" / "pathway_activity" / "repo_default" / f"{sample}.csv", 10
    )
    spatial_binary = spatial_graph(coords, float(config["spatial_radius"]))
    signal_binary = signal_graph(activity, int(config["signal_k"]))
    spatial_norm = row_normalize(spatial_binary + sp.eye(adata.n_obs, dtype=np.float32))
    signal_norm = row_normalize(signal_binary + sp.eye(adata.n_obs, dtype=np.float32))
    features = dense_x(adata)
    training_config = {
        **base["model"], "seed": 42, "selection": "ari", "reset_seed_each_epoch": True,
    }
    write_json(run_dir / "config.json", {**config, "sample": sample, "training": training_config})
    seed_everything(42)
    trained = train(
        features_np=features, target_np=features, spatial_adj=spatial_norm, signal_adj=signal_norm,
        spatial_binary=spatial_binary, labels=truth, config=training_config,
        checkpoint_path=ROOT / "checkpoints" / "repo_default" / "DLPFC_all" / f"{sample}.pt",
        history_path=run_dir / "training_history.csv",
    )
    raw = np.asarray(trained["clusters"], dtype=str)
    prediction = refine_labels(coords, raw, int(config["refinement_neighbors"]))
    metrics = metric_bundle(truth, prediction, trained["embedding"], spatial_binary)
    row = {
        "dataset": "DLPFC", "sample": sample, "track": "repo_default", "n_spots": adata.n_obs,
        "n_genes": adata.n_vars, "annotation_classes": len(np.unique(truth)), **metrics,
        "seed": 42, "best_epoch": trained["best_epoch"], "runtime_seconds": trained["runtime_seconds"],
        "peak_RAM_bytes": trained["peak_rss_bytes"], "peak_VRAM_bytes": trained["peak_vram_bytes"],
        "ARI_guided": True, "spatial_radius": config["spatial_radius"], "signal_k": config["signal_k"],
        "refinement_neighbors": config["refinement_neighbors"],
    }
    write_json(metrics_path, row)
    pd.DataFrame({"barcode": adata.obs_names, "ground_truth": truth, "prediction": prediction}).to_csv(
        run_dir / "predictions.tsv", sep="\t", index=False
    )
    np.save(run_dir / "embedding.npy", trained["embedding"])
    spatial_plot(
        coords, [("Ground truth", truth), (f"repo_default ARI={metrics['ARI']:.3f}", prediction)],
        ROOT / "figures" / "repo_default" / "DLPFC_all" / f"{sample}_spatial.png",
    )
    append_search_history(
        {
            **_base_history_row("repo_default", run_id, config_path, 42), "sample": sample,
            "changed_parameters": json.dumps({"sample": sample, "fixed_config": True}),
            "change_reason": "fixed all-DLPFC transfer; no per-slice tuning",
            "ARI": metrics["ARI"], "NMI": metrics["NMI"], "F1": metrics["F1_macro_hungarian"],
            "SC": metrics["SC"], "DB": metrics["DB"], "runtime": trained["runtime_seconds"],
            "peak_RAM": trained["peak_rss_bytes"], "peak_VRAM": trained["peak_vram_bytes"],
            "selected": True, "selection_reason": "fixed configuration for per-slice reporting",
            "ARI_guided": True, "failure": "", "notes": "known class count and epoch-wise ARI used exactly as repository tutorial",
        }
    )
    print(f"completed DLPFC {sample} ARI={metrics['ARI']:.6f}", flush=True)
    del trained, features, adata, activity
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main() -> None:
    config_path = ROOT / "configs" / "dlpfc_full.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base = yaml.safe_load((ROOT / "configs" / "repo_default.yaml").read_text(encoding="utf-8"))
    rows = []
    primary = pd.read_csv(ROOT / "metrics" / "repo_default_metrics.csv").iloc[0]
    rows.append(
        {
            "dataset": "DLPFC", "sample": "151507", "track": "repo_default", "n_spots": int(primary["n_spots"]),
            "n_genes": int(primary["n_genes"]), "annotation_classes": int(primary["n_clusters"]),
            **{key: primary[key] for key in ("ARI", "NMI", "F1_macro_hungarian", "accuracy_hungarian", "SC", "DB", "n_clusters", "isolated_domain_nodes", "isolated_domain_ratio")},
            "seed": int(primary["seed"]), "best_epoch": int(primary["best_epoch"]),
            "runtime_seconds": float(primary["runtime_seconds"]), "peak_RAM_bytes": int(primary["peak_RAM_bytes"]),
            "peak_VRAM_bytes": int(primary["peak_VRAM_bytes"]), "ARI_guided": True,
            "spatial_radius": config["spatial_radius"], "signal_k": config["signal_k"],
            "refinement_neighbors": config["refinement_neighbors"],
        }
    )
    for sample in config["samples"]:
        if sample != "151507":
            rows.append(run_sample(sample, base, config, config_path))
    frame = pd.DataFrame(rows).sort_values("sample")
    frame.to_csv(ROOT / "metrics" / "dlpfc_all_slices_metrics.csv", index=False)
    values = frame["ARI"].astype(float)
    summary = {
        "track": "repo_default", "n_slices": len(frame), "mean_ARI": values.mean(), "median_ARI": values.median(),
        "sd_ARI": values.std(ddof=1), "min_ARI": values.min(), "max_ARI": values.max(),
        "paper_reference_mean_sd": "0.627 ± 0.089", "ARI_guided": True,
    }
    write_json(ROOT / "metrics" / "dlpfc_all_slices_summary.json", summary)
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.boxplot(values, showmeans=True)
    axis.scatter(np.ones(len(values)), values, s=20, alpha=0.75)
    axis.axhline(0.627, color="#B22222", linestyle="--", label="paper mean 0.627")
    axis.set_xticks([1], ["repo_default"])
    axis.set_ylabel("ARI across 12 DLPFC slices")
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    output = ROOT / "figures" / "dlpfc_ari_boxplot.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
