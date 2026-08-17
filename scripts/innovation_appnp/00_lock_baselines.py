"""Lock and independently revalidate all QC-approved labeled GCN baselines."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score

from src.sidmgf_repro.evaluation import map_clusters

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "provenance" / "innovation_appnp"
REPORTS = ROOT / "reports" / "innovation_appnp"
DLPFC_SAMPLES = [
    "151507", "151508", "151509", "151510", "151669", "151670",
    "151671", "151672", "151673", "151674", "151675", "151676",
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in folder.rglob("*") if item.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def git(*args: str) -> str:
    completed = subprocess.run(
        ["git", "-c", "safe.directory=C:/Users/吴浪/Desktop/STdomain", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return completed.stdout.strip()


def standard_source_config(dataset: str, source: str) -> tuple[Path, dict[str, Any]]:
    path = ROOT / "runs" / source / dataset / f"{source}_{dataset}_seed42" / "config.json"
    return path, read_json(path)


def source_sections(source_config: dict[str, Any], source: str, dataset: str) -> dict[str, Any]:
    training = source_config.get("training", source_config.get("model", {}))
    radius = source_config.get("radius", source_config.get("spatial_radius", 300))
    pathways = source_config.get("pathways")
    minimum = source_config.get("dataset", {}).get("pathway_min_size", 10)
    return {
        "preprocessing_config": {
            "n_top_genes": 3000,
            "min_cells": 3,
            "normalization_target": 10000,
            "log1p": source == "paper_description",
            "scale_zero_center": False,
            "scale_max_value": 10,
        },
        "graph_config": {
            "spatial_radius": radius,
            "signal_k": 15,
            "signal_metric": "cosine",
            "signal_weighted": True,
            "symmetry": "maximum",
            "self_loop_before_normalization": True,
        },
        "pathway_config": {
            "method": "R_GSVA_Poisson" if source == "paper_description" else "gseapy_ssgsea",
            "pathway_count": pathways,
            "min_size": minimum,
        },
        "model_config": training,
    }


def metric_check(predictions: Path, metrics: dict[str, Any]) -> dict[str, Any]:
    sep = "\t" if predictions.suffix == ".tsv" else ","
    frame = pd.read_csv(predictions, sep=sep)
    truth = frame["ground_truth"].astype(str).to_numpy()
    prediction_column = "prediction_primary" if "prediction_primary" in frame else "prediction"
    predicted = frame[prediction_column].astype(str).to_numpy()
    mapped, _ = map_clusters(truth, predicted)
    recalculated = {
        "ARI": float(adjusted_rand_score(truth, predicted)),
        "NMI": float(normalized_mutual_info_score(truth, predicted)),
        "F1_macro_hungarian": float(f1_score(truth, mapped, average="macro")),
    }
    deltas = {name: recalculated[name] - float(metrics[name]) for name in recalculated}
    return {
        "prediction_file": predictions.relative_to(ROOT).as_posix(),
        "prediction_sha256": sha256(predictions),
        "n_evaluation_cells": int(len(frame)),
        "recalculated": recalculated,
        "reported_minus_recalculated": {name: -delta for name, delta in deltas.items()},
        "passed": all(abs(delta) <= 1e-12 for delta in deltas.values()),
    }


def target_entry(dataset: str, sample: str, platform: str, tissue: str) -> dict[str, Any]:
    run_name = "paper_target_151507_bounded_search" if dataset == "DLPFC" else f"paper_target_{dataset}_bounded"
    run_dir = ROOT / "runs" / "paper_target" / sample / run_name
    metric_path = run_dir / "metrics.json"
    metrics = read_json(metric_path)
    selected = metrics["selected_trial"]
    source = str(selected.get("source", selected.get("embedding_source")))
    if dataset == "DLPFC":
        source_run = ROOT / "runs" / source / "151507" / f"{source}_151507_seed42"
        source_config_path = source_run / "config.json"
        source_config = read_json(source_config_path)
        sections = {
            "preprocessing_config": source_config["preprocessing"],
            "graph_config": {**source_config["graphs"], "signal_weighted": True},
            "pathway_config": source_config["pathway"],
            "model_config": source_config["model"],
        }
        prediction_path = ROOT / "predictions" / "paper_target" / "151507_predictions.tsv"
        clustering = json.loads(selected["parameters"])
    else:
        source_config_path, source_config = standard_source_config(dataset, source)
        source_run = source_config_path.parent
        sections = source_sections(source_config, source, dataset)
        prediction_path = run_dir / "predictions.tsv"
        clustering = {
            "method": "kmeans",
            "n_clusters": int(metrics["n_clusters"]),
            "seed": int(selected["kmeans_seed"]),
            "refinement_neighbors": int(selected["refinement"]),
        }
    verification = metric_check(prediction_path, metrics)
    payload = {
        "dataset": dataset,
        "sample": sample,
        "platform": platform,
        "organism": "human" if dataset in {"DLPFC", "human_breast_cancer"} else "mouse",
        "tissue": tissue,
        "baseline_track": "paper_target",
        "source_encoder_track": source,
        "baseline_config": {
            "target_config": (run_dir / "config.json").relative_to(ROOT).as_posix() if (run_dir / "config.json").exists() else None,
            "source_encoder_config": source_config_path.relative_to(ROOT).as_posix(),
            "selected_trial": selected,
        },
        "baseline_seed": int(metrics["seed"]),
        "baseline_ARI": float(metrics["ARI"]),
        "baseline_NMI": float(metrics["NMI"]),
        "baseline_F1": float(metrics["F1_macro_hungarian"]),
        **sections,
        "clustering_config": clustering,
        "source_run_directory": run_dir.relative_to(ROOT).as_posix(),
        "source_encoder_run_directory": source_run.relative_to(ROOT).as_posix(),
        "source_metric_file": metric_path.relative_to(ROOT).as_posix(),
        "source_commit": "f249c57504bed9d2b0155792c9982886fee1cb41",
        "source_metric_sha256": sha256(metric_path),
        "source_run_tree_sha256": tree_sha256(run_dir),
        "verification": verification,
        "validation_status": "QC_PASS",
        "label_use_disclosure": "ARI-guided post-hoc target matching; not blind performance",
    }
    payload["checksum"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return payload


def dlpfc_repo_entry(sample: str, row: dict[str, str]) -> dict[str, Any]:
    run_dir = ROOT / "runs" / "repo_default" / "DLPFC_all" / sample / f"repo_default_DLPFC_{sample}_seed42"
    metric_path = run_dir / "metrics.json"
    config_path = run_dir / "config.json"
    metrics = read_json(metric_path)
    config = read_json(config_path)
    verification = metric_check(run_dir / "predictions.tsv", metrics)
    payload = {
        "dataset": "DLPFC",
        "sample": sample,
        "platform": "10x_Visium",
        "organism": "human",
        "tissue": "dorsolateral_prefrontal_cortex",
        "baseline_track": "repo_default",
        "source_encoder_track": "repo_default",
        "baseline_config": config_path.relative_to(ROOT).as_posix(),
        "baseline_seed": int(metrics["seed"]),
        "baseline_ARI": float(metrics["ARI"]),
        "baseline_NMI": float(metrics["NMI"]),
        "baseline_F1": float(metrics["F1_macro_hungarian"]),
        "preprocessing_config": {
            "n_top_genes": 3000, "min_cells": 3, "normalization_target": 10000,
            "log1p": False, "scale_zero_center": False, "scale_max_value": 10,
        },
        "graph_config": {
            "spatial_radius": int(config["spatial_radius"]), "signal_k": int(config["signal_k"]),
            "signal_metric": "cosine", "signal_weighted": True, "symmetry": "maximum",
            "self_loop_before_normalization": True,
        },
        "pathway_config": {"method": "gseapy_ssgsea", "min_size": 10},
        "clustering_config": {
            "method": "kmeans", "n_clusters": int(metrics["annotation_classes"]),
            "seed": 42, "refinement_neighbors": int(config["refinement_neighbors"]),
        },
        "model_config": config["training"],
        "source_run_directory": run_dir.relative_to(ROOT).as_posix(),
        "source_metric_file": metric_path.relative_to(ROOT).as_posix(),
        "source_commit": "f249c57504bed9d2b0155792c9982886fee1cb41",
        "source_metric_sha256": sha256(metric_path),
        "source_run_tree_sha256": tree_sha256(run_dir),
        "verification": verification,
        "validation_status": "QC_PASS",
        "label_use_disclosure": "known-K and epoch-wise ARI selection, fully disclosed",
    }
    payload["checksum"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return payload


def frozen_checksums() -> list[str]:
    roots = [
        ROOT / "runs" / "repo_default", ROOT / "runs" / "paper_description", ROOT / "runs" / "paper_target",
        ROOT / "metrics", ROOT / "reports", ROOT / "configs",
    ]
    output: list[str] = []
    for folder in roots:
        for path in sorted(item for item in folder.rglob("*") if item.is_file()):
            relative = path.relative_to(ROOT).as_posix()
            if "/innovation_appnp/" in f"/{relative}":
                continue
            output.append(f"{sha256(path)}  {relative}")
    return output


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a compact Markdown table without pandas' optional tabulate dependency."""

    columns = [str(name) for name in frame.columns]
    rows = [columns, ["---"] * len(columns)]
    for values in frame.itertuples(index=False, name=None):
        rows.append([str(value).replace("|", "\\|") for value in values])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    dlpfc_rows = {row["sample"]: row for row in pd.read_csv(ROOT / "metrics" / "dlpfc_all_slices_metrics.csv", dtype=str).to_dict("records")}
    entries = [target_entry("DLPFC", "151507", "10x_Visium", "dorsolateral_prefrontal_cortex")]
    entries.extend(dlpfc_repo_entry(sample, dlpfc_rows[sample]) for sample in DLPFC_SAMPLES if sample != "151507")
    entries.extend(
        [
            target_entry("human_breast_cancer", "human_breast_cancer", "10x_Visium", "breast_cancer"),
            target_entry("STARmap", "STARmap", "STARmap", "mouse_visual_cortex"),
            target_entry("osmFISH", "osmFISH", "osmFISH", "mouse_somatosensory_cortex"),
        ]
    )
    if not all(item["verification"]["passed"] for item in entries):
        raise RuntimeError("at least one locked baseline failed independent metric verification")
    lock = {
        "lock_name": "LOCKED_GCN_BASELINE",
        "baseline_git_commit": "f249c57504bed9d2b0155792c9982886fee1cb41",
        "innovation_branch": git("branch", "--show-current"),
        "selection_priority": ["paper_target", "paper_description", "repo_default"],
        "qc_source": "reports/quality_control_report.md (55/55 PASS)",
        "entries": entries,
        "all_independent_metric_checks_passed": True,
    }
    lock["lock_checksum"] = hashlib.sha256(json.dumps(lock, sort_keys=True).encode("utf-8")).hexdigest()
    (OUT / "baseline_lock.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "baseline_git_commit.txt").write_text(lock["baseline_git_commit"] + "\n", encoding="utf-8")
    (OUT / "innovation_branch.txt").write_text(lock["innovation_branch"] + "\n", encoding="utf-8")
    (OUT / "frozen_artifact_checksums.sha256").write_text("\n".join(frozen_checksums()) + "\n", encoding="utf-8")
    table = pd.DataFrame(
        {
            "dataset": [item["dataset"] for item in entries],
            "sample": [item["sample"] for item in entries],
            "platform": [item["platform"] for item in entries],
            "track": [item["baseline_track"] for item in entries],
            "encoder_source": [item["source_encoder_track"] for item in entries],
            "ARI": [item["baseline_ARI"] for item in entries],
            "NMI": [item["baseline_NMI"] for item in entries],
            "F1": [item["baseline_F1"] for item in entries],
            "recalculation_passed": [item["verification"]["passed"] for item in entries],
        }
    )
    table.to_csv(OUT / "locked_baseline_table.tsv", sep="\t", index=False)
    barcode_dir = OUT / "evaluation_barcodes"
    barcode_dir.mkdir(parents=True, exist_ok=True)
    for item in entries:
        source = ROOT / item["verification"]["prediction_file"]
        sep = "\t" if source.suffix == ".tsv" else ","
        barcodes = pd.read_csv(source, sep=sep, usecols=["barcode"])
        barcodes.to_csv(barcode_dir / f"{item['dataset']}__{item['sample']}.txt", index=False, header=False)
    dlpfc_mean = table[table["dataset"] == "DLPFC"]["ARI"].mean()
    REPORTS.joinpath("00_baseline_lock.md").write_text(
        "# Adaptive APPNP baseline lock\n\n"
        f"- Branch: `{lock['innovation_branch']}`\n"
        f"- Frozen reproduction commit: `{lock['baseline_git_commit']}`\n"
        f"- Locked labeled results: {len(entries)}\n"
        f"- DLPFC 12-slice locked macro ARI: {dlpfc_mean:.6f}\n"
        "- Independent prediction-to-metric recalculation: all PASS\n"
        "- Old run/config/metric/report artifacts are protected by a SHA-256 manifest.\n\n"
        + markdown_table(table)
        + "\n",
        encoding="utf-8",
    )
    print(table.to_string(index=False))
    print(f"locked={len(entries)} dlpfc_mean={dlpfc_mean:.6f} all_checks=PASS")


if __name__ == "__main__":
    main()
