"""Repair CSV shape, data versions, runtimes, and pathway/gene provenance."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sidmgf_repro.runtime import patch_threadpoolctl  # noqa: E402
patch_threadpoolctl()
import scanpy as sc  # noqa: E402


FIELDS = [
    "run_id", "datetime", "dataset", "sample", "track", "environment", "commit", "seed",
    "data_version", "config_file", "changed_parameters", "change_reason", "ARI", "NMI", "F1",
    "SC", "DB", "runtime", "peak_RAM", "peak_VRAM", "selected", "selection_reason", "ARI_guided",
    "failure", "notes",
]


def load_gene_sets(path: Path) -> dict[str, set[str]]:
    sets: dict[str, set[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.rstrip("\n").split("\t")
        genes = {x for x in parts[2:] if x and x != "NA"}
        sets[parts[0]] = genes
    return sets


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_version_map() -> dict[tuple[str, str], str]:
    manifest = pd.read_csv(ROOT / "provenance" / "data_manifest.tsv", sep="\t")
    expression = manifest[manifest["role"] == "expression_matrix"].copy()
    versions: dict[tuple[str, str], str] = {}
    for _, row in expression.iterrows():
        dataset, sample, rel = str(row["dataset"]), str(row["sample"]), str(row["relative_path"])
        # Prefer canonical Visium name and the exact paper-matching files.
        preferred = rel.endswith("/filtered_feature_bc_matrix.h5") or rel.endswith("STARmap_20180505_BY3_1k.h5ad") or rel.endswith("osmFISH_cortex.h5ad") or rel.endswith("mouse_olfactory_bulb_raw_19109.h5ad")
        key = (dataset, sample)
        if key not in versions or preferred:
            versions[key] = str(row["sha256"])
    aliases = {
        ("human_breast_cancer", "human_breast_cancer"): versions[("human_breast_cancer_section1", "human_breast_cancer_section1")],
        ("STARmap", "STARmap"): versions[("STARmap", "STARmap")],
        ("osmFISH", "osmFISH"): versions[("osmFISH", "osmFISH")],
        ("Stereo_seq", "Stereo_seq"): versions[("Stereo_seq", "Stereo_seq")],
    }
    versions.update(aliases)
    return versions


def repair_history() -> dict[str, Any]:
    path = ROOT / "runs" / "parameter_search_history.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        raw = list(csv.reader(handle))
    rows: list[dict[str, str]] = []
    for values in raw[1:]:
        if len(values) == len(FIELDS) - 1:
            # The two manually retained R failures omitted peak_VRAM. Insert an empty field.
            values.insert(19, "")
        if len(values) != len(FIELDS):
            raise ValueError(f"history row has {len(values)} columns: {values[:3]}")
        rows.append(dict(zip(FIELDS, values)))
    versions = dataset_version_map()
    changed_versions = 0
    for row in rows:
        key = (row["dataset"], row["sample"])
        if key in versions and row["data_version"] != versions[key]:
            row["data_version"] = versions[key]
            changed_versions += 1
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)

    repaired_runtime: dict[str, float] = {}
    for metrics_file in (ROOT / "runs" / "sensitivity" / "151507").glob("*/metrics.json"):
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        history_file = metrics_file.parent / "training_history.csv"
        if not history_file.exists():
            continue
        runtime = float(pd.read_csv(history_file)["epoch_seconds"].sum())
        if not np.isclose(float(metrics.get("runtime_seconds", -1)), runtime, rtol=0.05, atol=1.0):
            metrics["runtime_seconds"] = runtime
            metrics_file.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
            repaired_runtime[metrics_file.parent.name] = runtime
    sensitivity = ROOT / "metrics" / "sensitivity_metrics.csv"
    if sensitivity.exists():
        frame = pd.read_csv(sensitivity)
        for metrics_file in (ROOT / "runs" / "sensitivity" / "151507").glob("*/metrics.json"):
            payload = json.loads(metrics_file.read_text(encoding="utf-8"))
            frame.loc[frame["name"] == payload["name"], "runtime_seconds"] = float(payload["runtime_seconds"])
        frame.to_csv(sensitivity, index=False)
    return {"rows": len(rows), "data_versions_corrected": changed_versions, "runtimes_corrected": repaired_runtime}


def load_genes(dataset: str) -> set[str]:
    if dataset.startswith("DLPFC_"):
        a = sc.read_10x_h5(ROOT / "data" / "DLPFC" / dataset.split("_", 1)[1] / "filtered_feature_bc_matrix.h5")
    elif dataset == "human_breast_cancer":
        a = sc.read_10x_h5(ROOT / "data" / "human_breast_cancer_section1" / "filtered_feature_bc_matrix.h5")
    elif dataset == "human_DCIS":
        a = sc.read_10x_h5(ROOT / "data" / "human_DCIS" / "filtered_feature_bc_matrix.h5")
    elif dataset == "mouse_posterior_brain":
        a = sc.read_10x_h5(ROOT / "data" / "mouse_posterior_brain" / "filtered_feature_bc_matrix.h5")
    elif dataset == "STARmap":
        a = sc.read_h5ad(ROOT / "data" / "STARmap" / "STARmap_20180505_BY3_1k.h5ad", backed="r")
    elif dataset == "osmFISH":
        a = sc.read_h5ad(ROOT / "data" / "osmFISH" / "osmFISH_cortex.h5ad", backed="r")
    elif dataset == "Stereo_seq":
        a = sc.read_h5ad(ROOT / "data" / "Stereo_seq" / "mouse_olfactory_bulb_raw_19109.h5ad", backed="r")
    else:
        raise KeyError(dataset)
    genes = set(map(str, a.var_names))
    if getattr(a, "isbacked", False):
        a.file.close()
    return genes


def pathway_provenance() -> dict[str, Any]:
    files = {"human": ROOT / "data" / "kegg" / "gene_sets.gmt", "mouse": ROOT / "data" / "kegg" / "gene_sets_mmu.gmt"}
    sets = {species: load_gene_sets(path) for species, path in files.items()}
    manifest_rows = []
    for species, path in files.items():
        all_genes = set().union(*sets[species].values())
        manifest_rows.append({
            "species": species, "relative_path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path),
            "pathway_count": len(sets[species]), "unique_gene_count": len(all_genes),
            "source": "vendor SIDMGF bundled KEGG GMT", "commit": "b418d3e9fd494120b5a5acdc06c40411b9162fb2",
        })
    pd.DataFrame(manifest_rows).to_csv(ROOT / "provenance" / "pathway_manifest.tsv", sep="\t", index=False)
    datasets = [(f"DLPFC_{s}", "human", 10) for s in ["151507", "151508", "151509", "151510", "151669", "151670", "151671", "151672", "151673", "151674", "151675", "151676"]]
    datasets += [("human_breast_cancer", "human", 10), ("human_DCIS", "human", 10), ("STARmap", "mouse", 10), ("osmFISH", "mouse", 2), ("mouse_posterior_brain", "mouse", 10), ("Stereo_seq", "mouse", 10)]
    mapping_rows = []
    for name, species, minimum in datasets:
        genes = load_genes(name)
        gs = sets[species]
        pathway_union = set().union(*gs.values())
        overlap = genes & pathway_union
        usable = sum(len(genes & members) >= minimum for members in gs.values())
        mapping_rows.append({
            "dataset": name, "species": species, "input_gene_count": len(genes), "pathway_universe_gene_count": len(pathway_union),
            "overlap_gene_count": len(overlap), "unmapped_input_gene_count": len(genes - pathway_union),
            "overlap_fraction": len(overlap) / len(genes) if genes else 0, "min_size": minimum, "usable_pathway_count": usable,
            "mapping_method": "exact case-sensitive gene symbol intersection; no ID conversion",
        })
    pd.DataFrame(mapping_rows).to_csv(ROOT / "provenance" / "gene_mapping.tsv", sep="\t", index=False)
    return {"pathway_files": len(manifest_rows), "dataset_mappings": len(mapping_rows)}


def main() -> None:
    result = {"history": repair_history(), "pathways": pathway_provenance()}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
