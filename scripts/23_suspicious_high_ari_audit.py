"""Mandatory audit for osmFISH repo_default ARI > paper + 0.05."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sidmgf_repro.data import preprocess, spatial_graph  # noqa: E402
from sidmgf_repro.evaluation import metric_bundle, refine_labels  # noqa: E402

import importlib.util  # noqa: E402

spec_mod = importlib.util.spec_from_file_location("standard", ROOT / "scripts" / "22_run_standard_datasets.py")
module = importlib.util.module_from_spec(spec_mod)
assert spec_mod.loader is not None
spec_mod.loader.exec_module(module)


def main() -> None:
    config = yaml.safe_load((ROOT / "configs" / "standard_datasets.yaml").read_text(encoding="utf-8"))
    spec = next(item for item in config["datasets"] if item["name"] == "osmFISH")
    raw = module.load_dataset(spec)
    adata = preprocess(raw, log1p=False, n_top_genes=min(3000, raw.n_vars))
    truth = adata.obs["ground_truth"].astype(str).to_numpy()
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    radius = module.choose_radius(coords, spec)
    spatial = spatial_graph(coords, radius)
    checkpoint = torch.load(ROOT / "checkpoints" / "repo_default" / "osmFISH" / "latest.pt", map_location="cpu", weights_only=False)
    embedding = np.asarray(checkpoint["best_embedding"])
    raw_prediction = np.asarray(checkpoint["best_clusters"], dtype=str)
    refined = refine_labels(coords, raw_prediction, int(config["refinement_neighbors"]))
    raw_metrics = metric_bundle(truth, raw_prediction, embedding, spatial)
    refined_metrics = metric_bundle(truth, refined, embedding, spatial)
    target = json.loads((ROOT / "runs" / "paper_target" / "osmFISH" / "paper_target_osmFISH_bounded" / "metrics.json").read_text(encoding="utf-8"))
    paper = json.loads((ROOT / "runs" / "paper_description" / "osmFISH" / "paper_description_osmFISH_seed42" / "metrics.json").read_text(encoding="utf-8"))
    audit = {
        "trigger": "repo_default ARI > paper reference + 0.05",
        "paper_reference_ARI": 0.680,
        "input_file": "data/osmFISH/osmFISH_cortex.h5ad",
        "raw_cells": 5328,
        "predeclared_removed_cells": 489,
        "removal_rule": "Region == Excluded; matches paper's 4839 evaluated cells",
        "evaluated_cells": adata.n_obs,
        "evaluation_cell_count_matches_paper": adata.n_obs == 4839,
        "ground_truth": "obs.Region after excluding literal Excluded",
        "ground_truth_classes": int(pd.Series(truth).nunique()),
        "paper_classes": 11,
        "known_cluster_count_used": True,
        "epoch_wise_ARI_selection_used": True,
        "labels_used_in_gradient_or_loss": False,
        "pathway_adaptation": "mouse KEGG ssGSEA min_size=2 because no set overlaps >=10 of 33 measured genes",
        "spatial_radius": radius,
        "radius_rule": "90th percentile distance to 18th spatial neighbor, label-free",
        "repo_raw": raw_metrics,
        "repo_after_20_neighbor_refinement": refined_metrics,
        "refinement_ARI_delta": refined_metrics["ARI"] - raw_metrics["ARI"],
        "paper_description_loss_only_ARI": paper["ARI"],
        "paper_target_predeclared_ARI": target["ARI"],
        "paper_target_difference_from_paper": target["ARI"] - 0.680,
        "conclusion": "The suspicious repo value is not blind performance: known K and epoch-wise ARI select the embedding. Spatial refinement contribution is reported separately. The predeclared target result, 0.68074, closely matches the paper but is also ARI-guided post hoc.",
    }
    output = ROOT / "reports" / "05_suspicious_high_ari_audit.json"
    output.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [
        "# osmFISH 高 ARI 额外审计",
        "",
        f"触发条件：repo_default ARI {refined_metrics['ARI']:.4f} > 论文 0.680 + 0.05。",
        "",
        f"- 评价集：原始 5328 cells；按预定义规则删除 `Region=Excluded` 的 489 cells，得到论文所述 4839 cells、11 个解剖域。",
        f"- checkpoint 原始 KMeans ARI：{raw_metrics['ARI']:.4f}；20-neighbor refinement 后：{refined_metrics['ARI']:.4f}；refinement 增量：{audit['refinement_ARI_delta']:+.4f}。",
        "- 仓库默认使用真实类别数 K=11，并以逐 epoch ARI 选择 embedding；标签未进入 loss/gradient，但该结果不是盲测。",
        f"- paper_description loss-only ARI：{paper['ARI']:.4f}。",
        f"- 预定义 paper_target ARI：{target['ARI']:.4f}，与论文差 {target['ARI'] - 0.680:+.4f}；该值仍是 ARI-guided 后验选择。",
        "- osmFISH 只有 33 genes，默认 min_size=10 时没有可用 KEGG 集；本复现预先将该数据的 min_size 调为 2，得到 23 个 mouse KEGG pathways，并单独披露。",
        "",
        "结论：高于论文的 repo_default 值主要不能解释为独立泛化优势，因为 known-K 与 epoch-wise ARI 共同参与选择；不据此宣称严格优于论文。",
    ]
    (ROOT / "reports" / "05_suspicious_high_ari_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"raw_ARI": raw_metrics["ARI"], "refined_ARI": refined_metrics["ARI"], "target_ARI": target["ARI"]}, indent=2))


if __name__ == "__main__":
    main()
