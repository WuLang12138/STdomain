# Adaptive APPNP-SiDMGF Quality Control Report

Generated: 2026-08-13T09:03:47.046003+00:00

Overall status: **PASS**

Scientific outcome: **Level D - Hypothesis Not Supported**

## Audit summary

| Control | Result | Evidence |
| --- | --- | --- |
| Historical baseline frozen | PASS | 171/171 SHA-256 entries match; zero mismatches |
| Baseline regression smoke | PASS | 3/3 exact ARI checks passed |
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
| Run artifact completeness | PASS | 392/392 completed directories have all 12 required artifacts; missing=0 |
| Full trial ledger | PASS | 392 completed runs retained, including failed-hypothesis results |
| Cross-platform rotations | PASS | all three leave-one-platform-out folds completed with pre-label freeze evidence |
| Stereo sparse compatibility | PASS | full 19,109-cell sparse propagation finite; dense decoder explicitly not run |
| Figure exports and visual QA | PASS | 11 PNG, 11 PDF, 11 SVG, 11 TIFF |
| Machine-readable status | PASS | controller hash corrected to the model state hash; QC status true |

## Primary comparison controls

| dataset | sample | same_data | same_cells | same_preprocessing | same_spatial_graph | same_signal_graph | same_clustering | same_seed | label_accessed_by_selector | ground_truth_changed | evaluation_cells_changed | baseline_verified | run_reproducible | propagation_sparse | all_required_run_artifacts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DLPFC | 151673 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
| DLPFC | 151674 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
| DLPFC | 151675 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
| DLPFC | 151676 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
| osmFISH | osmFISH | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |

## Known warnings and scope boundaries

- The environment does not include `pytest`; installing it was unnecessary. The existing nine `unittest` cases ran directly and passed.
- Scanpy warned that Seurat-v3 HVG input contains non-integers on some frozen adapted inputs. This inherited preprocessing behavior was retained for comparability and was not silently changed.
- PyTorch emitted a sparse invariant-check performance warning. All constructed tensors were coalesced and all numerical/sparse tests passed.
- SiDMGF's dense `n x n` structure target/decoder remains unchanged by design. It accounts for similar full-model VRAM and prevents claiming end-to-end Stereo scalability.
- Oracle and locked-baseline ARI-guided operations occur only in clearly marked development/diagnostic evaluation; target labels never enter adaptive training or parameter selection.

## Acceptance decision

Quality-control acceptance is **PASS**: the negative scientific conclusion is based on complete, reproducible, label-isolated artifacts. Performance acceptance is **FAIL**: held-out macro DeltaARI is -0.1152, below +0.0100, with 0/5 primary units non-decreasing. Per the task specification this maps to **Level D - Hypothesis Not Supported**, not an execution failure.
