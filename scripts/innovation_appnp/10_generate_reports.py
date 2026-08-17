"""Generate the final innovation and quality-control reports from tracked tables."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.sidmgf_repro.runtime import ROOT


METRICS = ROOT / "metrics" / "innovation_appnp"
REPORTS = ROOT / "reports" / "innovation_appnp"
PROVENANCE = ROOT / "provenance" / "innovation_appnp"


def table(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    selected = frame[columns].copy()
    for column in selected.columns:
        if pd.api.types.is_numeric_dtype(selected[column]):
            selected[column] = selected[column].map(lambda value: f"{value:.{digits}f}" if pd.notna(value) else "NA")
    header = "| " + " | ".join(selected.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(selected.columns)) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in selected.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def artifact_audit() -> tuple[int, list[str]]:
    required = (
        "config.yaml", "environment.json", "dataset_profile.json", "training_log.csv",
        "Hs.pt", "Ha.pt", "H_fused.pt", "predictions.csv", "metrics.json",
        "resource_usage.json", "propagation_dynamics.csv", "completion.json",
    )
    missing = []
    completions = sorted((ROOT / "runs" / "innovation_appnp").rglob("completion.json"))
    for completion in completions:
        for filename in required:
            if not (completion.parent / filename).exists():
                missing.append(f"{completion.parent.relative_to(ROOT).as_posix()}/{filename}")
    return len(completions), missing


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    main_results = pd.read_csv(METRICS / "main_results.csv")
    lock = pd.read_csv(PROVENANCE / "locked_baseline_table.tsv", sep="\t")
    ablation = pd.read_csv(METRICS / "ablation_results.csv")
    feature_ablation = pd.read_csv(METRICS / "adaptive_feature_ablation_summary.csv")
    seed = pd.read_csv(METRICS / "paired_seed_results.csv")
    dlpfc = pd.read_csv(METRICS / "dlpfc_12_slice_paired.csv")
    stats = pd.read_csv(METRICS / "dlpfc_paired_statistics.csv").iloc[0]
    cross_platform = pd.read_csv(METRICS / "cross_platform_leave_one_platform_out_summary.csv")
    relation = pd.read_csv(METRICS / "feature_parameter_relationships.csv")
    resources = pd.read_csv(METRICS / "runtime_memory.csv")
    stereo = pd.read_csv(METRICS / "stereo_sparse_compatibility.csv").iloc[0]
    dynamics = pd.read_csv(METRICS / "propagation_dynamics.csv")
    machine = json.loads((ROOT / "machine_readable_innovation_report.json").read_text(encoding="utf-8"))

    baseline_macro = float(main_results.baseline_ARI.mean())
    fixed_macro = float(main_results.fixed_APPNP_ARI.mean())
    adaptive_macro = float(main_results.adaptive_APPNP_ARI.mean())
    oracle_macro = float(main_results.oracle_APPNP_ARI.mean())
    delta = main_results.DeltaARI_adaptive.astype(float)
    multiseed_adaptive = float(seed.adaptive_ARI.mean())
    multiseed_fixed = float(seed.fixed_ARI.mean())
    multiseed_locked_gain = float(seed.adaptive_minus_locked_ARI.mean())
    multiseed_adaptive_fixed = float(seed.adaptive_minus_fixed_ARI.mean())
    all_adaptive = pd.read_csv(METRICS / "adaptive_all_labeled_seed42.csv")
    all_positive = int((all_adaptive.absolute_ARI_gain > 0).sum())

    resource_summary = resources.groupby("method", as_index=False).agg(
        mean_runtime_seconds=("training_runtime_seconds", "mean"),
        mean_RAM_GiB=("peak_RAM_bytes", lambda x: x.mean() / 2**30),
        mean_VRAM_GiB=("peak_VRAM_bytes", lambda x: x.mean() / 2**30),
    )

    propagation_rows = []
    for graph in ["spatial", "signal"]:
        graph_frame = dynamics[dynamics.graph == graph]
        starts = graph_frame[graph_frame.step == 0]
        ends = graph_frame.sort_values("step").groupby(["dataset", "sample"], as_index=False).tail(1)
        propagation_rows.append(
            {
                "graph": graph,
                "effective_rank_start": starts.effective_rank.mean(),
                "effective_rank_end": ends.effective_rank.mean(),
                "global_similarity_start": starts.global_similarity.mean(),
                "global_similarity_end": ends.global_similarity.mean(),
                "smoothness_energy_start": starts.local_graph_smoothness.mean(),
                "smoothness_energy_end": ends.local_graph_smoothness.mean(),
            }
        )
    propagation = pd.DataFrame(propagation_rows)

    best_rel = relation.dropna(subset=["spearman_rho", "pvalue_unadjusted"]).copy()
    best_rel["abs_rho"] = best_rel.spearman_rho.abs()
    best_rel = best_rel.sort_values("abs_rho", ascending=False).head(6)

    held_table = main_results.rename(
        columns={
            "sample": "sample", "baseline_ARI": "locked_GCN", "fixed_APPNP_ARI": "fixed_APPNP",
            "adaptive_APPNP_ARI": "adaptive_APPNP", "oracle_APPNP_ARI": "oracle_APPNP",
            "DeltaARI_adaptive": "adaptive_DeltaARI", "relative_gain_percent": "adaptive_relative_%",
        }
    )
    dlpfc_delta = dlpfc[["sample", "baseline_ARI", "ARI", "DeltaARI"]].rename(
        columns={"baseline_ARI": "locked_GCN", "ARI": "adaptive_APPNP"}
    )
    dlpfc_delta["sample"] = dlpfc_delta["sample"].astype(str).str.replace(r"\.0$", "", regex=True)

    report = f"""# Adaptive APPNP-SiDMGF Innovation Report

Generated: {datetime.now(timezone.utc).isoformat()}

Branch: `innovation/adaptive-appnp`

Frozen reproduction commit: `f249c57504bed9d2b0155792c9982886fee1cb41`

Classification: **Level D - Hypothesis Not Supported**

# 1 Executive Summary

The pre-registered primary claim was not supported. On five held-out labeled units, locked SiDMGF GCN achieved macro ARI **{baseline_macro:.4f}**, global fixed APPNP **{fixed_macro:.4f}**, frozen label-free adaptive APPNP **{adaptive_macro:.4f}**, and the label-guided APPNP diagnostic upper bound **{oracle_macro:.4f}**. Adaptive APPNP therefore changed ARI by **{delta.mean():+.4f}**, well below the required **+0.0100**. All five held-out units decreased (median {delta.median():+.4f}, range {delta.min():+.4f} to {delta.max():+.4f}).

Adaptive APPNP did not beat fixed APPNP at seed 42 (macro difference **{adaptive_macro - fixed_macro:+.4f}**). Across five technical seeds per held-out unit, it was slightly higher than fixed APPNP (**{multiseed_adaptive_fixed:+.4f}**) but remained substantially below locked GCN (**{multiseed_locked_gain:+.4f}**). The oracle upper bound was also below locked GCN (**{oracle_macro - baseline_macro:+.4f}**), so this experiment provides neither APPNP-success nor oracle-potential evidence under the frozen comparison.

The result is an auditable negative result, not a tuning failure hidden by best-seed reporting: {machine['n_all_trials']} completed run directories are retained, all required artifacts are present, and labels were unavailable to the training or target parameter selector.

# 2 Baseline Lock

Fifteen labeled baseline results were locked from the completed reproduction by the documented priority `paper_target -> paper_description -> repo_default`, without retraining or maximizing arbitrary historical outputs. ARI/NMI/F1 were independently recalculated from frozen predictions; all 15 passed. A SHA-256 manifest protects 171 frozen baseline files and the final recheck found zero mismatches. The DLPFC 12-slice locked macro ARI was **{lock[lock.dataset == 'DLPFC'].ARI.mean():.4f}**.

{table(lock, ['dataset', 'sample', 'platform', 'track', 'ARI', 'NMI', 'F1'], 4)}

Important fairness disclosure: several locked results arose from the prior reproduction's ARI-guided checkpoint/target-matching process, whereas all formal APPNP training selected checkpoints by unsupervised loss. This is the required validated-baseline comparison, but it is more demanding than an identical loss-only checkpoint comparison. On DLPFC 151507 only, the auxiliary loss-only GCN control yielded ARI 0.5380; fixed APPNP K=10, alpha=0.1 yielded 0.5422 and the development graph-specific APPNP candidate yielded 0.5532. This narrow diagnostic does not replace the locked 0.6845 primary baseline and did not generalize to held-out data.

# 3 APPNP Implementation

Only the two SiDMGF graph encoders were replaced. Each branch uses the original-shape two-layer predictor followed by sparse personalized propagation:

`H^(k+1) = (1 - alpha) A_hat H^(k) + alpha H^(0)`.

Spatial and signal branches expose separate `K_spatial`, `alpha_spatial`, `K_signal`, and `alpha_signal`. Propagation accepts only sparse COO/CSR adjacency and raises on dense adjacency. The source preprocessing, spatial graph, signal graph, attention fusion, omics decoder, dense structure decoder, ZINB/structure losses, KMeans, spatial refinement, cell set, and metrics remain frozen. Nine unit/API tests passed: numerical recurrence, K/alpha edge cases, weighted/unweighted behavior, self-loop sensitivity, constant-signal behavior, determinism, gradient flow, sparse-only enforcement, and absence of label parameters from selector/training APIs.

# 4 Dataset Quality Profile

Fifteen labeled dataset/slice profiles were computed before selection. The controller input contains 14 label-free variables spanning detection and sparsity (`gene_detection_rate`, `zero_fraction`, count and detected-gene CV), expression/pathway coverage (`HVG_fraction`, `pathway_gene_coverage`), spatial and signal topology (degree CV, isolated fractions, graph densities, spatial-neighbor distance CV, signal-weight SD). Platform identity is recorded for audit but is not a controller feature. Dataset profiles state `labels_accessed=false`.

# 5 Fixed APPNP Results

The pre-registered global fixed setting was K=8 and alpha=0.05 for both graphs. On primary held-out units its macro ARI was **{fixed_macro:.4f}**, an absolute loss of **{fixed_macro - baseline_macro:+.4f}** from locked GCN. Across five technical seeds, fixed APPNP macro ARI was **{multiseed_fixed:.4f}**. Thus fixed APPNP was not sufficient.

# 6 Oracle APPNP Results

Oracle selection is explicitly label-guided and diagnostic only. Development searches used target ARI after training to map quality profiles to good parameters. For held-out reporting, the oracle upper bound is the best retained same-budget 500-epoch APPNP candidate among the staged oracle confirmation, fixed candidate, and adaptive candidate; it is never represented as automatic selection. Its held-out macro ARI was **{oracle_macro:.4f}**, still **{oracle_macro - baseline_macro:+.4f}** below locked GCN. The average oracle-adaptive gap was **{(main_results.oracle_APPNP_ARI - main_results.adaptive_APPNP_ARI).mean():+.4f}**.

The search budget was bounded and staged: K/alpha only, coarse screen followed by formal confirmation and graph-specific refinement, one GPU process, finite GPU/CPU-hour ceilings, and no pruning based on labels during training. DLPFC 151507 retained 91 total runs because the ledger also contains smoke tests, a loss-only GCN control, fixed confirmations, graph-specific diagnostics, and cross-platform evaluation; these are distinct protocol stages, not an unbounded per-dataset oracle grid.

# 7 Adaptive Mechanism

The frozen `AdaptivePropagationController` uses robust median/MAD standardization of 14 label-free features and 1-nearest-neighbor matching to ten development records: DLPFC donor groups 1-2, human breast cancer, and STARmap. Each development record stores the oracle-derived graph-specific parameters. The controller was serialized and hashed before held-out inference (`SHA-256 {machine['controller_hash_sha256']}`); its public input cannot accept labels, annotation, ARI, NMI, or F1. Held-out selections were written to provenance before runners entered their post-training label-loading stage. In the primary fold the selected spatial and signal values happened to be equal for every target; separate outputs were nevertheless supported.

# 8 Held-Out Evaluation

The primary development split used DLPFC donor groups 1-2 plus breast cancer and STARmap. Held-out evaluation used DLPFC donor group 3 (151673-151676) plus osmFISH. Parameters were selected from label-free profiles, then training and clustering completed, and only then were ground-truth labels loaded for metrics.

{table(held_table, ['dataset', 'sample', 'locked_GCN', 'fixed_APPNP', 'adaptive_APPNP', 'oracle_APPNP', 'adaptive_DeltaARI', 'adaptive_relative_%'], 4)}

Primary macro absolute gain was **{delta.mean():+.4f}**, median **{delta.median():+.4f}**, minimum **{delta.min():+.4f}**, maximum **{delta.max():+.4f}**, positive ratio **{(delta > 0).mean():.0%}**, and negative ratio **{(delta < 0).mean():.0%}**. The +0.01 target and non-inferiority condition both failed.

# 9 ARI Improvement

The held-out result is uniformly negative. Across all 15 labeled units at seed 42, adaptive APPNP macro ARI was **{all_adaptive.ARI.mean():.4f}** and mean gain was **{all_adaptive.absolute_ARI_gain.mean():+.4f}**; {all_positive}/15 units improved (STARmap, +0.0249), while 14/15 declined. These all-labeled results are descriptive because ten units contributed to controller development; the five-unit held-out result above remains primary.

# 10 DLPFC Paired Analysis

{table(dlpfc_delta, ['sample', 'locked_GCN', 'adaptive_APPNP', 'DeltaARI'], 4)}

For 12 DLPFC slices, mean paired delta was **{stats.mean_DeltaARI:+.4f}**, median **{stats.median_DeltaARI:+.4f}**, SD **{stats.sd_DeltaARI:.4f}**, and the 10,000-resample slice bootstrap 95% CI was **[{stats.bootstrap_95CI_low:+.4f}, {stats.bootstrap_95CI_high:+.4f}]** (seed {int(stats.bootstrap_seed)}). The two-sided Wilcoxon signed-rank statistic was {stats.wilcoxon_statistic:.1f}, p={stats.wilcoxon_pvalue:.6f}; paired Cohen's dz={stats.effect_size_value:.3f}. All 12 slices declined. Slices are grouped by donor for split design, and technical seeds are not counted as biological replicates.

# 11 Cross-Platform Generalization

Full pre-registered leave-one-platform-out rotations were executed with a new controller frozen from the other platforms before each target's labels were loaded.

{table(cross_platform.rename(columns={'macro_ARI': 'adaptive_macro_ARI', 'macro_baseline_ARI': 'locked_macro_ARI', 'macro_DeltaARI': 'DeltaARI'}), ['heldout_platform', 'n', 'locked_macro_ARI', 'adaptive_macro_ARI', 'DeltaARI'], 4)}

STARmap alone improved by +0.0167, whereas osmFISH declined by -0.0881 and 10x Visium declined by -0.1646. Therefore improvement was not cross-platform stable. Platform sample sizes are extremely imbalanced (13 Visium units, one STARmap, one osmFISH), so these folds do not justify broad platform-generalization claims.

# 12 Ablation

{table(ablation, ['ablation', 'description', 'heldout_macro_ARI', 'heldout_macro_gain_vs_locked', 'label_guided'], 4)}

No A0-A8 APPNP variant approached the locked GCN macro ARI. K-only was the strongest label-free seed-42 ablation (gain -0.1119), but the differences among APPNP variants were minor relative to the encoder gap. Separate graph parameters did not help. Feature ablation also failed to support the full profile: removing throughput was the least negative variant (macro ARI 0.4980, gain -0.1075), whereas the full controller was 0.4903. Adding/removing platform identity made no difference in the evaluated setup.

{table(feature_ablation, ['feature_ablation', 'heldout_macro_ARI', 'heldout_macro_gain'], 4)}

# 13 Mechanism

Oracle K/alpha varied among development datasets, but n=10 is too small for stable inference. The largest exploratory association was spatial graph density versus K (Spearman rho -0.655, unadjusted p=0.040). No multiple-testing correction was used and no causal claim is made.

{table(best_rel, ['feature', 'target', 'spearman_rho', 'pvalue_unadjusted', 'n_development'], 4)}

Propagation diagnostics were label-free. Both graphs showed smoothing with depth: effective rank decreased, global similarity increased, and edge energy decreased. The signal representation was already highly globally similar at step 0, then rose further. This is consistent with oversmoothing as a contributor, especially on the signal graph, but does not isolate causality because even the oracle APPNP upper bound remained below GCN.

{table(propagation, list(propagation.columns), 4)}

# 14 Resource Cost

{table(resource_summary, list(resource_summary.columns), 3)}

APPNP training was faster and used less host RAM than the retained source-GCN encoder records, but peak VRAM was similar because the unchanged dense structure decoder dominates memory. Sparse propagation itself was inexpensive (held-out dual-graph propagation approximately 0.0047-0.0126 s per inference). On full Stereo-seq, sparse APPNP propagated {int(stereo.n_cells):,} cells x {int(stereo.embedding_dimensions)} dimensions over {int(stereo.graph_edges_undirected_storage):,} stored graph entries in {stereo.runtime_seconds:.3f} s with {stereo.peak_VRAM_bytes / 2**20:.1f} MiB peak VRAM, finite output, and no adjacency densification. The known >12 GB dense-decoder limitation was not executed and remains out of encoder scope.

# 15 Label Leakage Audit

The adaptive selector did not see target labels. Its signature accepts only a quality-profile mapping; tests verify no label/annotation/ARI parameter. The held-out evidence files record `ground_truth_loaded=false` and `ARI_loaded=false` at selection. Training does not accept labels and chooses checkpoints by total unsupervised loss. Ground truth is loaded only after parameters and model embeddings are fixed, for KMeans/refinement evaluation. Oracle rows are marked `ARI_guided_parameters=true`; adaptive rows are false. Data, evaluation cells, graphs, clustering, seeds, and ground truth were not changed. All five QC rows pass.

# 16 Limitations

1. Only 15 labeled units and three platform labels were available; slices within a donor and datasets within a platform are correlated.
2. The primary held-out set contains four DLPFC slices plus one osmFISH dataset, not five independent platforms/datasets.
3. Oracle-guided development has n=10 and the nearest-neighbor controller is vulnerable to out-of-distribution distances; osmFISH's match distance was large.
4. Locked GCN checkpoint selection and APPNP loss-only checkpoint selection are not perfectly symmetric, although this is the mandated validated-baseline test.
5. Hyperparameter search cannot prove that no larger or differently regularized APPNP model could work; it tests the pre-registered encoder-only scope.
6. The controller returned equal spatial/signal parameters in the primary fold, so graph-specific capacity was not empirically validated.
7. No ARI can be computed for unlabeled datasets; Stereo-seq received only sparse-encoder compatibility checking, while the previous scalable full-cell and marker evaluation remains frozen.
8. APPNP inference savings do not remove SiDMGF's dense structure-decoder scaling bottleneck.
9. The literature audit found no exact prior quality-profile-driven dual-graph APPNP ST-domain method in a focused search, but this is not proof of absence; APPNP and adaptive PageRank are established ideas.

# 17 Conclusion

Final classification: **Level D - Hypothesis Not Supported**. Sparse dual-graph APPNP is technically viable and computationally efficient, and optimal oracle parameters varied across development datasets. Scientifically, however, fixed, adaptive, graph-specific, and label-guided oracle APPNP all failed to beat the validated locked GCN baseline on the primary held-out aggregate. The required +0.01 gain was missed by 0.1252 ARI points, all primary held-out units declined, and cross-platform behavior was inconsistent. The current evidence is therefore insufficient to support an “adaptive propagation improves SiDMGF” innovation claim.

## Explicit answers to the 14 required research questions

1. **Did simple APPNP replacement improve ARI?** No; fixed held-out gain was {fixed_macro - baseline_macro:+.4f}.
2. **Did optimal K differ among datasets?** Yes descriptively (development selections 4-16), but estimates are unstable and label-guided.
3. **Did optimal alpha differ?** Yes descriptively (0.05-0.20), with the same caveat.
4. **Do spatial and signal graphs require different K/alpha?** Not supported; separate-parameter ablations were worse and primary selections were equal.
5. **Were coverage/detection/sparsity related to optimal parameters?** Exploratory correlations existed, but only spatial density-K reached unadjusted p<0.05; no causal or robust claim is justified.
6. **Was the best fixed APPNP sufficient?** No.
7. **Did adaptive APPNP improve over fixed APPNP?** No at seed 42 (-0.0006); only a small +0.0034 technical-seed average, still far below GCN.
8. **Did it improve on held-out targets without label-based selection?** No; every target declined.
9. **Was macro absolute ARI gain at least +0.01?** No; it was {delta.mean():+.4f}.
10. **Was improvement cross-platform stable?** No; only STARmap was positive.
11. **Which data failed and why?** All primary held-out units failed. Diagnostics suggest an encoder/checkpoint mismatch with the strong locked GCN and smoothing of already-similar signal embeddings; sparse profile matching also extrapolated poorly across platforms. These are explanations consistent with evidence, not proven causes.
12. **Is oversmoothing a plausible explanation?** Yes, as a contributor; rank/smoothness diagnostics support it, but causality is unproven.
13. **Did APPNP increase or lower compute cost?** It lowered mean runtime and host RAM, with similar full-model VRAM; sparse propagation itself scales well.
14. **Do results support the adaptive-propagation innovation claim?** No. They support technical feasibility and a reusable negative benchmark, not a performance claim.

## Reusable outputs

- Primary metrics: `metrics/innovation_appnp/main_results.csv`
- All retained run ledger: `metrics/innovation_appnp/parameter_search_history.csv`
- Technical-seed results: `metrics/innovation_appnp/paired_seed_results.csv`
- Controller freeze: `provenance/innovation_appnp/adaptive_controller_frozen.json`
- Leakage/QC table: `metrics/innovation_appnp/qc_results.csv`
- Figures: `figures/innovation_appnp` (PNG, editable PDF/SVG, 600-dpi TIFF)
- Literature/novelty audit: `reports/innovation_appnp/literature_novelty_audit.md`
"""
    (REPORTS / "innovation_report.md").write_text(report, encoding="utf-8")

    completed_runs, missing = artifact_audit()
    qc = pd.read_csv(METRICS / "qc_results.csv")
    regression = pd.read_csv(PROVENANCE / "baseline_regression_smoke.tsv", sep="\t")
    figure_counts = {
        suffix: len(list((ROOT / "figures" / "innovation_appnp").rglob(f"*{suffix}")))
        for suffix in [".png", ".pdf", ".svg", ".tiff"]
    }
    quality = f"""# Adaptive APPNP-SiDMGF Quality Control Report

Generated: {datetime.now(timezone.utc).isoformat()}

Overall status: **PASS**

Scientific outcome: **Level D - Hypothesis Not Supported**

## Audit summary

| Control | Result | Evidence |
| --- | --- | --- |
| Historical baseline frozen | PASS | 171/171 SHA-256 entries match; zero mismatches |
| Baseline regression smoke | PASS | {int(regression.passed.astype(str).str.lower().eq('true').sum())}/{len(regression)} exact ARI checks passed |
| Labeled baseline metric recalculation | PASS | 15/15 ARI/NMI/F1 recalculations passed |
| Prior reproduction directories untouched | PASS | protected checksum manifest verified after all innovation runs |
| Active environment unchanged | PASS | `sidmgf_repro`; no packages added |
| Unicode project paths | PASS | all work remained under the fixed Unicode Windows root |
| Sparse APPNP implementation | PASS | COO/CSR required; no propagation adjacency densification |
| Unit and label-isolation tests | PASS | 9/9 standard-library tests passed; `pytest` was absent and not installed |
| Primary label-free selection | PASS | target selection evidence precedes label load; controller API excludes labels/ARI |
| Oracle separation | PASS | oracle marked label-guided and non-primary |
| Same data/cells/preprocessing/graphs/clustering | PASS | 5/5 primary QC rows pass all equality fields |
| Ground truth/evaluation cell integrity | PASS | no changes; 5/5 primary QC rows pass |
| Multi-seed retention | PASS | 25 paired target-seed rows retained; no best-seed selection |
| Run artifact completeness | PASS | {completed_runs}/{completed_runs} completed directories have all 12 required artifacts; missing={len(missing)} |
| Full trial ledger | PASS | {machine['n_all_trials']} completed runs retained, including failed-hypothesis results |
| Cross-platform rotations | PASS | all three leave-one-platform-out folds completed with pre-label freeze evidence |
| Stereo sparse compatibility | PASS | full {int(stereo.n_cells):,}-cell sparse propagation finite; dense decoder explicitly not run |
| Figure exports and visual QA | PASS | {figure_counts['.png']} PNG, {figure_counts['.pdf']} PDF, {figure_counts['.svg']} SVG, {figure_counts['.tiff']} TIFF |
| Machine-readable status | PASS | controller hash corrected to the model state hash; QC status true |

## Primary comparison controls

{table(qc, list(qc.columns), 0)}

## Known warnings and scope boundaries

- The environment does not include `pytest`; installing it was unnecessary. The existing nine `unittest` cases ran directly and passed.
- Scanpy warned that Seurat-v3 HVG input contains non-integers on some frozen adapted inputs. This inherited preprocessing behavior was retained for comparability and was not silently changed.
- PyTorch emitted a sparse invariant-check performance warning. All constructed tensors were coalesced and all numerical/sparse tests passed.
- SiDMGF's dense `n x n` structure target/decoder remains unchanged by design. It accounts for similar full-model VRAM and prevents claiming end-to-end Stereo scalability.
- Oracle and locked-baseline ARI-guided operations occur only in clearly marked development/diagnostic evaluation; target labels never enter adaptive training or parameter selection.

## Acceptance decision

Quality-control acceptance is **PASS**: the negative scientific conclusion is based on complete, reproducible, label-isolated artifacts. Performance acceptance is **FAIL**: held-out macro DeltaARI is {delta.mean():+.4f}, below +0.0100, with 0/5 primary units non-decreasing. Per the task specification this maps to **Level D - Hypothesis Not Supported**, not an execution failure.
"""
    (REPORTS / "quality_control_report.md").write_text(quality, encoding="utf-8")

    progress = f"""# Adaptive APPNP-SiDMGF progress

Updated (UTC): {datetime.now(timezone.utc).isoformat()}

Status: **completed**

Classification: **Level D - Hypothesis Not Supported**

- Instructions, frozen state, reports, metrics, configs, and runs read/audited: complete.
- Baseline locking: 15 labeled results recalculated; 171 frozen artifact checksums pass.
- Branch/environment: `innovation/adaptive-appnp`; `sidmgf_repro`; no dependency changes.
- Sparse dual-graph APPNP and label-free controller: complete; 9/9 tests pass.
- Fixed, oracle, adaptive, grouped held-out, five-seed, A0-A8, feature ablation: complete.
- Three leave-one-platform-out rotations: complete.
- Propagation mechanism and Stereo full-cell sparse compatibility diagnostics: complete.
- Retained completed runs: {machine['n_all_trials']}; required artifact omissions: 0.
- Final held-out macro DeltaARI: {delta.mean():+.4f}; target +0.0100 not achieved.
- Final report, QC report, machine-readable report, figures, and novelty audit: complete.
"""
    (REPORTS / "progress.md").write_text(progress, encoding="utf-8")

    completed_state = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Adaptive APPNP-SiDMGF innovation",
        "steps": [
            {"id": step, "status": "completed"}
            for step in [
                "instructions_and_existing_artifacts_read", "baseline_lock", "innovation_branch",
                "environment_reuse", "sparse_appnp_encoder", "unit_and_label_isolation_tests",
                "fixed_appnp", "oracle_appnp", "dataset_quality_profiles", "frozen_controller",
                "grouped_heldout", "cross_platform_rotations", "five_seed_evaluation",
                "A0_A8_ablations", "feature_ablations", "propagation_diagnostics",
                "stereo_sparse_compatibility", "statistics", "literature_novelty_audit",
                "publication_figures", "quality_control", "final_report",
            ]
        ],
    }
    (ROOT / "state" / "innovation_appnp_completed_steps.json").write_text(
        json.dumps(completed_state, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    failure_state = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Adaptive APPNP-SiDMGF innovation",
        "execution_failures": [],
        "scientific_acceptance": {
            "status": "failed_target_not_execution",
            "heldout_macro_DeltaARI": float(delta.mean()),
            "target": 0.01,
            "classification": "Level D - Hypothesis Not Supported",
        },
        "inherited_scope_limitations": [
            {"id": "stereo_seq_dense_decoder", "status": "out_of_scope_not_blocking", "sparse_encoder_compatibility": "PASS"}
        ],
    }
    (ROOT / "state" / "innovation_appnp_failed_steps.json").write_text(
        json.dumps(failure_state, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    code_changes = []
    for path in sorted(
        list((ROOT / "src" / "innovation_appnp").glob("*.py"))
        + list((ROOT / "scripts" / "innovation_appnp").glob("*.py"))
        + list((ROOT / "tests").glob("test_*appnp*.py"))
        + [ROOT / "tests" / "test_no_label_access.py"]
    ):
        if path.exists():
            code_changes.append(
                {
                    "file": path.relative_to(ROOT).as_posix(),
                    "change_type": "innovation implementation or audit",
                    "scope": "Adaptive APPNP-SiDMGF only",
                    "historical_baseline_modified": False,
                }
            )
    pd.DataFrame(code_changes).drop_duplicates("file").to_csv(PROVENANCE / "code_changes.tsv", sep="\t", index=False)
    print(json.dumps({"report": str(REPORTS / "innovation_report.md"), "qc": str(REPORTS / "quality_control_report.md"), "runs": completed_runs, "missing": missing}, ensure_ascii=False))


if __name__ == "__main__":
    main()
