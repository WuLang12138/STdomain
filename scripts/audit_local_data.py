"""Audit the local, read-only input data and write reproducibility provenance."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROV = ROOT / "provenance"
REPORTS = ROOT / "reports"
DLPFC_SAMPLES = [
    "151507", "151508", "151509", "151510", "151669", "151670",
    "151671", "151672", "151673", "151674", "151675", "151676",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def classify(path: Path) -> tuple[str, str, str]:
    rel = path.relative_to(DATA)
    parts = rel.parts
    dataset = parts[0] if parts else "unknown"
    sample = parts[1] if dataset == "DLPFC" and len(parts) > 1 else dataset
    name = path.name.lower()
    if name.endswith(('.h5', '.h5ad')):
        role = "expression_matrix"
    elif "position" in name:
        role = "spatial_coordinates"
    elif "metadata" in name or "truth" in name:
        role = "annotation_metadata"
    elif name.endswith(('.png', '.jpg', '.jpeg')):
        role = "histology_image"
    elif name.endswith('.json'):
        role = "spatial_scalefactors"
    elif name.endswith('.gmt'):
        role = "gene_set_collection"
    elif name.endswith(('.tsv', '.csv', '.txt')):
        role = "tabular_auxiliary"
    elif name.endswith(('.gz', '.tar')):
        role = "archive"
    else:
        role = "auxiliary"
    return dataset, sample, role


def readable(path: Path) -> tuple[bool, str]:
    suffix = path.suffix.lower()
    try:
        if suffix in {".h5", ".h5ad"}:
            with h5py.File(path, "r") as handle:
                keys = list(handle.keys())
            return True, f"hdf5_keys={','.join(keys[:8])}"
        if suffix in {".png", ".jpg", ".jpeg"}:
            with Image.open(path) as image:
                image.verify()
                return True, f"image={image.format}"
        if suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
            return True, "json_valid"
        if suffix == ".gz":
            with gzip.open(path, "rb") as handle:
                handle.read(1024)
            return True, "gzip_readable"
        if suffix in {".tsv", ".csv", ".txt", ".gmt"}:
            with path.open("r", encoding="utf-8-sig", errors="strict") as handle:
                handle.readline()
            return True, "text_utf8"
        with path.open("rb") as handle:
            handle.read(1024)
        return True, "binary_readable"
    except Exception as exc:  # audit must retain failures rather than stop early
        return False, f"{type(exc).__name__}: {exc}"


def decode(values: Any) -> list[str]:
    arr = np.asarray(values)
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in arr]


def inspect_10x_h5(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        matrix = handle["matrix"]
        n_genes, n_spots = map(int, matrix["shape"][()])
        data = matrix["data"][:]
        indices = matrix["indices"][:]
        indptr = matrix["indptr"][:]
        barcodes = decode(matrix["barcodes"][:])
        features = decode(matrix["features/name"][:])
        feature_ids = decode(matrix["features/id"][:])
        genomes = decode(matrix["features/genome"][:]) if "genome" in matrix["features"] else []
    cell_nnz = np.diff(indptr)
    gene_nnz = np.bincount(indices, minlength=n_genes)
    return {
        "n_genes": n_genes,
        "n_spots": n_spots,
        "nnz": int(data.size),
        "data_min": float(data.min()) if data.size else math.nan,
        "data_max": float(data.max()) if data.size else math.nan,
        "nan_values": int(np.isnan(data).sum()) if np.issubdtype(data.dtype, np.floating) else 0,
        "inf_values": int(np.isinf(data).sum()) if np.issubdtype(data.dtype, np.floating) else 0,
        "negative_values": int((data < 0).sum()),
        "all_zero_spots": int((cell_nnz == 0).sum()),
        "all_zero_genes": int((gene_nnz == 0).sum()),
        "duplicate_barcodes": len(barcodes) - len(set(barcodes)),
        "duplicate_genes": len(features) - len(set(features)),
        "duplicate_gene_ids": len(feature_ids) - len(set(feature_ids)),
        "barcodes": barcodes,
        "features": features,
        "genomes": sorted(set(genomes)),
    }


def audit_dlpfc(sample: str) -> dict[str, Any]:
    base = DATA / "DLPFC" / sample
    matrix_path = base / "filtered_feature_bc_matrix.h5"
    metadata_path = base / "metadata.tsv"
    positions_path = base / "spatial" / "tissue_positions_list.csv"
    row: dict[str, Any] = {
        "dataset": "DLPFC",
        "sample": sample,
        "platform": "10x Visium",
        "species": "Homo sapiens",
        "tissue": "dorsolateral prefrontal cortex",
    }
    missing = [str(p.relative_to(DATA)) for p in (matrix_path, metadata_path, positions_path) if not p.exists()]
    if missing:
        row.update(status="FAIL", reason="missing: " + ";".join(missing))
        return row

    matrix = inspect_10x_h5(matrix_path)
    metadata = pd.read_csv(metadata_path, sep="\t", dtype={"barcode": str})
    positions = pd.read_csv(
        positions_path,
        header=None,
        names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
        dtype={"barcode": str},
    )
    bcs = matrix.pop("barcodes")
    features = matrix.pop("features")
    matrix_set = set(bcs)
    meta_bcs = metadata["barcode"].astype(str).tolist() if "barcode" in metadata else []
    pos_bcs = positions["barcode"].astype(str).tolist()
    label_col = "layer_guess_reordered" if "layer_guess_reordered" in metadata else None
    labels = metadata[label_col] if label_col else pd.Series(dtype=object)
    expected_sample = metadata["sample_name"].astype(str) if "sample_name" in metadata else pd.Series(dtype=str)
    coordinate_values = positions[["array_row", "array_col", "pxl_row", "pxl_col"]].to_numpy(dtype=float)
    row.update(matrix)
    row.update(
        metadata_rows=int(metadata.shape[0]),
        metadata_columns=int(metadata.shape[1]),
        position_rows=int(positions.shape[0]),
        metadata_duplicate_barcodes=len(meta_bcs) - len(set(meta_bcs)),
        position_duplicate_barcodes=len(pos_bcs) - len(set(pos_bcs)),
        matrix_metadata_overlap=len(matrix_set.intersection(meta_bcs)),
        matrix_positions_overlap=len(matrix_set.intersection(pos_bcs)),
        metadata_order_matches_matrix=meta_bcs == bcs,
        positions_order_matches_matrix=pos_bcs == bcs,
        coordinate_nan=int(np.isnan(coordinate_values).sum()),
        coordinate_inf=int(np.isinf(coordinate_values).sum()),
        annotation_column=label_col or "",
        annotation_non_null=int(labels.notna().sum()),
        annotation_null=int(labels.isna().sum()),
        annotation_classes=int(labels.dropna().nunique()),
        annotation_levels="|".join(sorted(map(str, labels.dropna().unique()))),
        sample_id_values="|".join(sorted(expected_sample.unique())),
        genome_values="|".join(row.pop("genomes")),
        first_gene=features[0] if features else "",
        last_gene=features[-1] if features else "",
    )
    checks = [
        row["n_spots"] == row["metadata_rows"],
        row["position_rows"] >= row["n_spots"],
        row["matrix_metadata_overlap"] == row["n_spots"],
        row["matrix_positions_overlap"] == row["n_spots"],
        row["duplicate_barcodes"] == row["metadata_duplicate_barcodes"] == row["position_duplicate_barcodes"] == 0,
        row["nan_values"] == row["inf_values"] == row["negative_values"] == 0,
        row["coordinate_nan"] == row["coordinate_inf"] == 0,
        row["sample_id_values"] == sample,
        row["annotation_column"] != "",
        row["annotation_non_null"] > 0,
    ]
    row["status"] = "PASS" if all(checks) else "WARN"
    row["reason"] = "component sets align; order differences are reported explicitly" if all(checks) else "one or more consistency checks require review"
    return row


def write_tsv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fields is None:
        fields = list(rows[0])
        for row in rows[1:]:
            fields.extend(key for key in row if key not in fields)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    PROV.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    files = sorted((p for p in DATA.rglob("*") if p.is_file()), key=lambda p: p.as_posix().lower())
    manifest: list[dict[str, Any]] = []
    checksums: list[str] = []
    for idx, path in enumerate(files, start=1):
        digest = sha256(path)
        ok, note = readable(path)
        dataset, sample, role = classify(path)
        rel = path.relative_to(ROOT).as_posix()
        manifest.append({
            "relative_path": rel,
            "bytes": path.stat().st_size,
            "sha256": digest,
            "dataset": dataset,
            "sample": sample,
            "role": role,
            "suffix": path.suffix.lower(),
            "readable": ok,
            "read_check": note,
            "source_class": "user_local_original" if "_downloads" not in path.parts and "_staging" not in path.parts else "project_managed",
        })
        checksums.append(f"{digest}  {rel}")
        if idx % 10 == 0 or idx == len(files):
            print(f"hashed={idx}/{len(files)}", flush=True)

    write_tsv(PROV / "data_manifest.tsv", manifest)
    (PROV / "data_checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")

    differences = [audit_dlpfc(sample) for sample in DLPFC_SAMPLES]
    write_tsv(PROV / "dataset_difference_report.tsv", differences)

    roles = Counter(row["role"] for row in manifest)
    datasets = Counter(row["dataset"] for row in manifest)
    unreadable = [row for row in manifest if not row["readable"]]
    target = next(row for row in differences if row["sample"] == "151507")
    lines = [
        "# 本地数据审计",
        "",
        "## 范围与结论",
        "",
        f"- 扫描文件数：{len(manifest)}",
        f"- 总字节数：{sum(int(row['bytes']) for row in manifest):,}",
        f"- 不可读文件数：{len(unreadable)}",
        f"- DLPFC 切片数：{len(differences)}；状态分布：{dict(Counter(row['status'] for row in differences))}",
        "- 原始输入仅以只读方式访问；本审计未修改、重命名或移动任何用户数据。",
        "",
        "## 151507 关键结果",
        "",
        f"- 10x 矩阵：{target['n_spots']:,} spots × {target['n_genes']:,} genes，nnz={target['nnz']:,}",
        f"- 人工标签：{target['annotation_non_null']:,} 个非空，{target['annotation_null']:,} 个空值，{target['annotation_classes']} 类（{target['annotation_levels']}）",
        f"- 矩阵/metadata 条码交集：{target['matrix_metadata_overlap']:,}/{target['n_spots']:,}",
        f"- 矩阵/空间坐标条码交集：{target['matrix_positions_overlap']:,}/{target['n_spots']:,}",
        f"- 全零 spot/gene：{target['all_zero_spots']}/{target['all_zero_genes']}；NaN/Inf/负值：{target['nan_values']}/{target['inf_values']}/{target['negative_values']}",
        f"- 重复条码/基因 ID/基因符号：{target['duplicate_barcodes']}/{target['duplicate_gene_ids']}/{target['duplicate_genes']}（基因符号重复通过 Scanpy `var_names_make_unique` 显式处理）",
        f"- 标签列：`{target['annotation_column']}`；样本标识：`{target['sample_id_values']}`；物种基因组：`{target['genome_values']}`",
        f"- 综合状态：**{target['status']}**（{target['reason']}）",
        "",
        "## 数据集与角色计数",
        "",
        "| 数据集 | 文件数 |",
        "|---|---:|",
    ]
    lines.extend(f"| {key} | {value} |" for key, value in sorted(datasets.items()))
    lines.extend(["", "| 文件角色 | 文件数 |", "|---|---:|"])
    lines.extend(f"| {key} | {value} |" for key, value in sorted(roles.items()))
    lines.extend([
        "",
        "## 顺序与标签处理规则",
        "",
        "矩阵、metadata 与空间坐标的条码集合必须完全一致；计算时一律按矩阵条码显式重排，不依赖文件现有行顺序。仅在评价阶段使用非空 `layer_guess_reordered` 标签；标签不进入图构建、模型输入、损失或优化器。",
        "",
        "## 可追溯输出",
        "",
        "- `provenance/data_manifest.tsv`：逐文件大小、SHA-256、来源类别和可读性。",
        "- `provenance/data_checksums.sha256`：可直接复核的完整校验和。",
        "- `provenance/dataset_difference_report.tsv`：12 个 DLPFC 切片的矩阵、条码、坐标和标签一致性。",
    ])
    if unreadable:
        lines.extend(["", "## 需要注意的不可读文件", ""])
        lines.extend(f"- `{row['relative_path']}`：{row['read_check']}" for row in unreadable)
    (REPORTS / "02_local_data_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(manifest), "unreadable": len(unreadable), "target": target}, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
