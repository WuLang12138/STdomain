# 论文—仓库—目标轨道差异诊断

以下内容由 `provenance/paper_repo_discrepancy.tsv` 汇总，所有差异在配置中显式分轨。

| 组件 | 论文描述 | 仓库默认 | 本复现处理 |
|---|---|---|---|
| expression_preprocessing | Normalize, log-transform, and scale after retaining top 3000 HVGs. | normalize_total(target_sum=1e4) then scale(zero_center=False,max_value=10); no log1p call. | Methods p2 |
| pathway_scoring | R GSVA with Poisson kernels over KEGG pathways; activity in [-1,1]. | Python gseapy.ssgsea with sample_norm_method=rank, min_size=10, max_size=500. | Methods p2 |
| signal_graph | Weighted KNN graph with cosine similarity between pathway activity vectors. | KNN connectivity from sklearn; distance mode converts cosine distance to 1-distance and symmetrizes by maximum. | Methods p2 |
| spatial_graph | Unweighted radius graph; r selected using a Squidpy-derived strategy. | Fixed radius=300 for 151507 in the tutorial; generic helper default is 150. | Methods p2 and p10 |
| clustering | Leiden implemented by Scanpy. | KMeans with n_clusters equal to the number of unique ground-truth labels. | Methods p4 |
| label_use | Method is presented as unsupervised; labels are described for evaluation. | Ground truth determines KMeans cluster count and per-epoch ARI selects the retained embedding; BestMap relabels predictions for F1. | Methods p4 |
| loss_weighting | L = L_ZINB + lambda * L_spatial. | total_loss = alpha * zinb_loss + beta * structure_loss with alpha=1 and beta=0.1. | Methods Eq. 9 p4 |
| expression_target | ZINB is defined for count-based RNA-seq data. | Scaled, normalized HVG features are passed as the ZINB target rather than raw counts. | Methods Eq. 6-8 p3-4 |
| graph_decoder | Sigmoid of reconstructed adjacency is used in binary cross-entropy. | Cosine similarity output is passed to BCEWithLogitsLoss as if it were an unconstrained logit. | Methods p3 |
| postprocessing | No label-guided spatial refinement is specified in the main Methods. | A 20-neighbor spatial refinement step is applied, then BestMap uses ground truth to relabel clusters. | Methods p4 |
| implementation_history | Published method describes R GSVA. | Commit 56fa9219 replaced GSVA_scores.R/rpy2 with gseapy ssGSEA before fixed commit b418d3e9. | Methods p2 |
