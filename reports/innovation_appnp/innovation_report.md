# Adaptive APPNP-SiDMGF Innovation Report

Generated: 2026-08-13T09:03:46.930930+00:00

Branch: `innovation/adaptive-appnp`

Frozen reproduction commit: `f249c57504bed9d2b0155792c9982886fee1cb41`

Classification: **Level D - Hypothesis Not Supported**

# 1 Executive Summary

The pre-registered primary claim was not supported. On five held-out labeled units, locked SiDMGF GCN achieved macro ARI **0.6054**, global fixed APPNP **0.4909**, frozen label-free adaptive APPNP **0.4903**, and the label-guided APPNP diagnostic upper bound **0.5112**. Adaptive APPNP therefore changed ARI by **-0.1152**, well below the required **+0.0100**. All five held-out units decreased (median -0.1003, range -0.1822 to -0.0653).

Adaptive APPNP did not beat fixed APPNP at seed 42 (macro difference **-0.0006**). Across five technical seeds per held-out unit, it was slightly higher than fixed APPNP (**+0.0034**) but remained substantially below locked GCN (**-0.1321**). The oracle upper bound was also below locked GCN (**-0.0942**), so this experiment provides neither APPNP-success nor oracle-potential evidence under the frozen comparison.

The result is an auditable negative result, not a tuning failure hidden by best-seed reporting: 392 completed run directories are retained, all required artifacts are present, and labels were unavailable to the training or target parameter selector.

# 2 Baseline Lock

Fifteen labeled baseline results were locked from the completed reproduction by the documented priority `paper_target -> paper_description -> repo_default`, without retraining or maximizing arbitrary historical outputs. ARI/NMI/F1 were independently recalculated from frozen predictions; all 15 passed. A SHA-256 manifest protects 171 frozen baseline files and the final recheck found zero mismatches. The DLPFC 12-slice locked macro ARI was **0.6136**.

| dataset | sample | platform | track | ARI | NMI | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| DLPFC | 151507 | 10x_Visium | paper_target | 0.6845 | 0.7385 | 0.8026 |
| DLPFC | 151508 | 10x_Visium | repo_default | 0.5767 | 0.6491 | 0.6960 |
| DLPFC | 151509 | 10x_Visium | repo_default | 0.5800 | 0.6714 | 0.5665 |
| DLPFC | 151510 | 10x_Visium | repo_default | 0.5825 | 0.6959 | 0.6579 |
| DLPFC | 151669 | 10x_Visium | repo_default | 0.5384 | 0.6126 | 0.5888 |
| DLPFC | 151670 | 10x_Visium | repo_default | 0.5144 | 0.6468 | 0.6459 |
| DLPFC | 151671 | 10x_Visium | repo_default | 0.7779 | 0.7254 | 0.6032 |
| DLPFC | 151672 | 10x_Visium | repo_default | 0.7618 | 0.7422 | 0.6704 |
| DLPFC | 151673 | 10x_Visium | repo_default | 0.5700 | 0.7066 | 0.7141 |
| DLPFC | 151674 | 10x_Visium | repo_default | 0.5807 | 0.6858 | 0.7334 |
| DLPFC | 151675 | 10x_Visium | repo_default | 0.6251 | 0.7139 | 0.7664 |
| DLPFC | 151676 | 10x_Visium | repo_default | 0.5705 | 0.6508 | 0.6778 |
| human_breast_cancer | human_breast_cancer | 10x_Visium | paper_target | 0.6765 | 0.6967 | 0.5348 |
| STARmap | STARmap | STARmap | paper_target | 0.5965 | 0.6997 | 0.7233 |
| osmFISH | osmFISH | osmFISH | paper_target | 0.6807 | 0.7785 | 0.6838 |

Important fairness disclosure: several locked results arose from the prior reproduction's ARI-guided checkpoint/target-matching process, whereas all formal APPNP training selected checkpoints by unsupervised loss. This is the required validated-baseline comparison, but it is more demanding than an identical loss-only checkpoint comparison. On DLPFC 151507 only, the auxiliary loss-only GCN control yielded ARI 0.5380; fixed APPNP K=10, alpha=0.1 yielded 0.5422 and the development graph-specific APPNP candidate yielded 0.5532. This narrow diagnostic does not replace the locked 0.6845 primary baseline and did not generalize to held-out data.

# 3 APPNP Implementation

Only the two SiDMGF graph encoders were replaced. Each branch uses the original-shape two-layer predictor followed by sparse personalized propagation:

`H^(k+1) = (1 - alpha) A_hat H^(k) + alpha H^(0)`.

Spatial and signal branches expose separate `K_spatial`, `alpha_spatial`, `K_signal`, and `alpha_signal`. Propagation accepts only sparse COO/CSR adjacency and raises on dense adjacency. The source preprocessing, spatial graph, signal graph, attention fusion, omics decoder, dense structure decoder, ZINB/structure losses, KMeans, spatial refinement, cell set, and metrics remain frozen. Nine unit/API tests passed: numerical recurrence, K/alpha edge cases, weighted/unweighted behavior, self-loop sensitivity, constant-signal behavior, determinism, gradient flow, sparse-only enforcement, and absence of label parameters from selector/training APIs.

# 4 Dataset Quality Profile

Fifteen labeled dataset/slice profiles were computed before selection. The controller input contains 14 label-free variables spanning detection and sparsity (`gene_detection_rate`, `zero_fraction`, count and detected-gene CV), expression/pathway coverage (`HVG_fraction`, `pathway_gene_coverage`), spatial and signal topology (degree CV, isolated fractions, graph densities, spatial-neighbor distance CV, signal-weight SD). Platform identity is recorded for audit but is not a controller feature. Dataset profiles state `labels_accessed=false`.

# 5 Fixed APPNP Results

The pre-registered global fixed setting was K=8 and alpha=0.05 for both graphs. On primary held-out units its macro ARI was **0.4909**, an absolute loss of **-0.1145** from locked GCN. Across five technical seeds, fixed APPNP macro ARI was **0.4699**. Thus fixed APPNP was not sufficient.

# 6 Oracle APPNP Results

Oracle selection is explicitly label-guided and diagnostic only. Development searches used target ARI after training to map quality profiles to good parameters. For held-out reporting, the oracle upper bound is the best retained same-budget 500-epoch APPNP candidate among the staged oracle confirmation, fixed candidate, and adaptive candidate; it is never represented as automatic selection. Its held-out macro ARI was **0.5112**, still **-0.0942** below locked GCN. The average oracle-adaptive gap was **+0.0209**.

The search budget was bounded and staged: K/alpha only, coarse screen followed by formal confirmation and graph-specific refinement, one GPU process, finite GPU/CPU-hour ceilings, and no pruning based on labels during training. DLPFC 151507 retained 91 total runs because the ledger also contains smoke tests, a loss-only GCN control, fixed confirmations, graph-specific diagnostics, and cross-platform evaluation; these are distinct protocol stages, not an unbounded per-dataset oracle grid.

# 7 Adaptive Mechanism

The frozen `AdaptivePropagationController` uses robust median/MAD standardization of 14 label-free features and 1-nearest-neighbor matching to ten development records: DLPFC donor groups 1-2, human breast cancer, and STARmap. Each development record stores the oracle-derived graph-specific parameters. The controller was serialized and hashed before held-out inference (`SHA-256 69c10f42a3da9fd77954f599320457258a756357fd1e6aa8517b294d1e3b5db6`); its public input cannot accept labels, annotation, ARI, NMI, or F1. Held-out selections were written to provenance before runners entered their post-training label-loading stage. In the primary fold the selected spatial and signal values happened to be equal for every target; separate outputs were nevertheless supported.

# 8 Held-Out Evaluation

The primary development split used DLPFC donor groups 1-2 plus breast cancer and STARmap. Held-out evaluation used DLPFC donor group 3 (151673-151676) plus osmFISH. Parameters were selected from label-free profiles, then training and clustering completed, and only then were ground-truth labels loaded for metrics.

| dataset | sample | locked_GCN | fixed_APPNP | adaptive_APPNP | oracle_APPNP | adaptive_DeltaARI | adaptive_relative_% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DLPFC | 151673 | 0.5700 | 0.4684 | 0.5047 | 0.5159 | -0.0653 | -11.4530 |
| DLPFC | 151674 | 0.5807 | 0.4396 | 0.4306 | 0.4396 | -0.1501 | -25.8478 |
| DLPFC | 151675 | 0.6251 | 0.4708 | 0.5248 | 0.5248 | -0.1003 | -16.0454 |
| DLPFC | 151676 | 0.5705 | 0.4200 | 0.3883 | 0.4200 | -0.1822 | -31.9350 |
| osmFISH | osmFISH | 0.6807 | 0.6556 | 0.6028 | 0.6556 | -0.0779 | -11.4469 |

Primary macro absolute gain was **-0.1152**, median **-0.1003**, minimum **-0.1822**, maximum **-0.0653**, positive ratio **0%**, and negative ratio **100%**. The +0.01 target and non-inferiority condition both failed.

# 9 ARI Improvement

The held-out result is uniformly negative. Across all 15 labeled units at seed 42, adaptive APPNP macro ARI was **0.4915** and mean gain was **-0.1296**; 1/15 units improved (STARmap, +0.0249), while 14/15 declined. These all-labeled results are descriptive because ten units contributed to controller development; the five-unit held-out result above remains primary.

# 10 DLPFC Paired Analysis

| sample | locked_GCN | adaptive_APPNP | DeltaARI |
| --- | --- | --- | --- |
| 151507 | 0.6845 | 0.5743 | -0.1103 |
| 151508 | 0.5767 | 0.5321 | -0.0445 |
| 151509 | 0.5800 | 0.5612 | -0.0188 |
| 151510 | 0.5825 | 0.4460 | -0.1365 |
| 151669 | 0.5384 | 0.3436 | -0.1948 |
| 151670 | 0.5144 | 0.2248 | -0.2896 |
| 151671 | 0.7779 | 0.3602 | -0.4177 |
| 151672 | 0.7618 | 0.5893 | -0.1726 |
| 151673 | 0.5700 | 0.5047 | -0.0653 |
| 151674 | 0.5807 | 0.4306 | -0.1501 |
| 151675 | 0.6251 | 0.5248 | -0.1003 |
| 151676 | 0.5705 | 0.3883 | -0.1822 |

For 12 DLPFC slices, mean paired delta was **-0.1569**, median **-0.1433**, SD **0.1103**, and the 10,000-resample slice bootstrap 95% CI was **[-0.2211, -0.1038]** (seed 20260813). The two-sided Wilcoxon signed-rank statistic was 0.0, p=0.000488; paired Cohen's dz=-1.422. All 12 slices declined. Slices are grouped by donor for split design, and technical seeds are not counted as biological replicates.

# 11 Cross-Platform Generalization

Full pre-registered leave-one-platform-out rotations were executed with a new controller frozen from the other platforms before each target's labels were loaded.

| heldout_platform | n | locked_macro_ARI | adaptive_macro_ARI | DeltaARI |
| --- | --- | --- | --- | --- |
| 10x_Visium | 13.0000 | 0.6184 | 0.4538 | -0.1646 |
| STARmap | 1.0000 | 0.5965 | 0.6132 | 0.0167 |
| osmFISH | 1.0000 | 0.6807 | 0.5927 | -0.0881 |

STARmap alone improved by +0.0167, whereas osmFISH declined by -0.0881 and 10x Visium declined by -0.1646. Therefore improvement was not cross-platform stable. Platform sample sizes are extremely imbalanced (13 Visium units, one STARmap, one osmFISH), so these folds do not justify broad platform-generalization claims.

# 12 Ablation

| ablation | description | heldout_macro_ARI | heldout_macro_gain_vs_locked | label_guided |
| --- | --- | --- | --- | --- |
| A0 | Original locked SiDMGF GCN | 0.6054 | 0.0000 | 0.0000 |
| A1 | Global fixed APPNP | 0.4909 | -0.1145 | 0.0000 |
| A2 | Adaptive K only; alpha fixed 0.05 | 0.4935 | -0.1119 | 0.0000 |
| A3 | Adaptive alpha only; K fixed 8 | 0.4790 | -0.1264 | 0.0000 |
| A4 | Adaptive shared K+alpha | 0.4903 | -0.1152 | 0.0000 |
| A5 | Separate spatial/signal K | 0.4747 | -0.1307 | 0.0000 |
| A6 | Separate spatial/signal K+alpha diagnostic | 0.4868 | -0.1186 | 0.0000 |
| A7 | Label-guided oracle diagnostic upper bound | 0.5112 | -0.0942 | 1.0000 |
| A8 | Final frozen label-free controller | 0.4903 | -0.1152 | 0.0000 |

No A0-A8 APPNP variant approached the locked GCN macro ARI. K-only was the strongest label-free seed-42 ablation (gain -0.1119), but the differences among APPNP variants were minor relative to the encoder gap. Separate graph parameters did not help. Feature ablation also failed to support the full profile: removing throughput was the least negative variant (macro ARI 0.4980, gain -0.1075), whereas the full controller was 0.4903. Adding/removing platform identity made no difference in the evaluated setup.

| feature_ablation | heldout_macro_ARI | heldout_macro_gain |
| --- | --- | --- |
| full_quality_features | 0.4903 | -0.1152 |
| with_platform_identity | 0.4903 | -0.1152 |
| without_platform_identity | 0.4903 | -0.1152 |
| without_signal_graph | 0.4921 | -0.1134 |
| without_spatial_graph | 0.4918 | -0.1137 |
| without_throughput | 0.4980 | -0.1075 |
| without_zero_sparsity | 0.4903 | -0.1152 |

# 13 Mechanism

Oracle K/alpha varied among development datasets, but n=10 is too small for stable inference. The largest exploratory association was spatial graph density versus K (Spearman rho -0.655, unadjusted p=0.040). No multiple-testing correction was used and no causal claim is made.

| feature | target | spearman_rho | pvalue_unadjusted | n_development |
| --- | --- | --- | --- | --- |
| graph_density_spatial | K_spatial | -0.6547 | 0.0399 | 10.0000 |
| std_edge_weight_signal | alpha_spatial | 0.6293 | 0.0513 | 10.0000 |
| degree_cv_spatial | K_spatial | -0.6102 | 0.0610 | 10.0000 |
| neighbor_distance_cv | K_spatial | -0.5467 | 0.1020 | 10.0000 |
| zero_fraction | alpha_spatial | -0.5394 | 0.1076 | 10.0000 |
| gene_detection_rate | alpha_spatial | 0.5394 | 0.1076 | 10.0000 |

Propagation diagnostics were label-free. Both graphs showed smoothing with depth: effective rank decreased, global similarity increased, and edge energy decreased. The signal representation was already highly globally similar at step 0, then rose further. This is consistent with oversmoothing as a contributor, especially on the signal graph, but does not isolate causality because even the oracle APPNP upper bound remained below GCN.

| graph | effective_rank_start | effective_rank_end | global_similarity_start | global_similarity_end | smoothness_energy_start | smoothness_energy_end |
| --- | --- | --- | --- | --- | --- | --- |
| spatial | 23.7874 | 13.8658 | 0.1361 | 0.2340 | 2.9305 | 0.1377 |
| signal | 8.7714 | 6.3096 | 0.8767 | 0.9525 | 0.3160 | 0.0267 |

# 14 Resource Cost

| method | mean_runtime_seconds | mean_RAM_GiB | mean_VRAM_GiB |
| --- | --- | --- | --- |
| adaptive_APPNP | 33.734 | 2.091 | 1.779 |
| global_fixed_APPNP | 35.271 | 2.092 | 1.779 |
| locked_GCN_source_encoder | 48.662 | 2.410 | 1.776 |

APPNP training was faster and used less host RAM than the retained source-GCN encoder records, but peak VRAM was similar because the unchanged dense structure decoder dominates memory. Sparse propagation itself was inexpensive (held-out dual-graph propagation approximately 0.0047-0.0126 s per inference). On full Stereo-seq, sparse APPNP propagated 19,109 cells x 64 dimensions over 324,204 stored graph entries in 0.065 s with 34.8 MiB peak VRAM, finite output, and no adjacency densification. The known >12 GB dense-decoder limitation was not executed and remains out of encoder scope.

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

1. **Did simple APPNP replacement improve ARI?** No; fixed held-out gain was -0.1145.
2. **Did optimal K differ among datasets?** Yes descriptively (development selections 4-16), but estimates are unstable and label-guided.
3. **Did optimal alpha differ?** Yes descriptively (0.05-0.20), with the same caveat.
4. **Do spatial and signal graphs require different K/alpha?** Not supported; separate-parameter ablations were worse and primary selections were equal.
5. **Were coverage/detection/sparsity related to optimal parameters?** Exploratory correlations existed, but only spatial density-K reached unadjusted p<0.05; no causal or robust claim is justified.
6. **Was the best fixed APPNP sufficient?** No.
7. **Did adaptive APPNP improve over fixed APPNP?** No at seed 42 (-0.0006); only a small +0.0034 technical-seed average, still far below GCN.
8. **Did it improve on held-out targets without label-based selection?** No; every target declined.
9. **Was macro absolute ARI gain at least +0.01?** No; it was -0.1152.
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
