# SiDMGF 全流程复现报告

生成时间（UTC）：2026-08-12T07:29:00.215622+00:00

# 1 Executive Summary

实际环境为 `sidmgf_repro`，使用 RTX 5070 CUDA GPU。审计了 135 个本地文件（8.38 GiB），没有覆盖原始数据。DLPFC 151507 三轨均完成：repo_default ARI=0.6747，paper_description ARI=0.3347，paper_target ARI=0.6845。后两条达到论文目标的结果凡使用真实标签排序均明确标记为 ARI-guided。12 切片均值 0.6127，相对论文 0.627 为 Good。

总体结论：带标签数据的 paper_target 均达到 Strict/Good；仓库默认结果受 known-K 和逐轮 ARI 选模影响，不能视为盲测。论文文字轨在所有数据上明显依赖 Leiden/GSVA 等未充分披露细节。Stereo-seq 的全量 SiDMGF 因作者稠密解码器超过硬件预算未运行，替代结果严格分开。

| Dataset | Label Status | Primary Metric | Paper | Repo Default | Paper Description | Paper Target | Difference | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| DLPFC 151507 | labeled | ARI | 0.6600 | 0.6747 | 0.3347 | 0.6845 | 0.0245 | Good |
| DLPFC 12-slice mean | labeled | ARI | 0.6270 | 0.6127 | — | — | -0.0143 | Good |
| human_breast_cancer | labeled | ARI | 0.6430 | 0.6619 | 0.5326 | 0.6765 | 0.0335 | Good |
| STARmap | labeled | ARI | 0.6010 | 0.6096 | 0.4625 | 0.5965 | -0.0045 | Strict |
| osmFISH | labeled | ARI | 0.6800 | 0.7772 | 0.3561 | 0.6807 | 0.0007 | Strict |
| mouse_posterior_brain | unlabeled | SC / DB | — | 0.3360 / 1.2069 | 0.2839 / 1.2901 | 0.3716 / 1.0217 | — | descriptive; no ARI |
| human_DCIS | unlabeled | SC / DB | — | 0.2027 / 1.2006 | 0.2112 / 1.2855 | 0.2530 / 1.2805 | — | descriptive; no ARI |
| Stereo_seq | unlabeled | SC / DB | — | — / — | — / — | -0.1984 / 3.9237 | — | descriptive; no ARI |

# 2 Environment

原 `sidmgf` 判为 INCOMPATIBLE；为避免破坏用户环境，创建 `sidmgf_repro`。Python、PyTorch/CUDA、Scanpy、Squidpy、AnnData、sklearn、igraph/leidenalg、R/GSVA Poisson 均完成实际 smoke test。锁定和变更记录见 `environment/`、`reports/04_environment_validation.md` 与 `logs/environment_changes.log`。

# 3 Paper / Repository Differences

共记录 11 项差异。核心包括：论文的 normalize/log/scale 与仓库无 log1p；R/GSVA Poisson 与 Python ssGSEA；Leiden 与 known-K KMeans；原始 count ZINB target 与缩放表达 target；论文无逐轮标签选模，而仓库每轮用 ARI 保留 embedding；仓库还执行 20-neighbor 空间 refinement。逐项证据见 `provenance/paper_repo_discrepancy.tsv`。

# 4 Data Audit

本地数据全部实际读取并生成 SHA-256。DLPFC、breast、STARmap、osmFISH 具可靠 annotation；posterior brain、DCIS、Stereo-seq 不构造伪标签。osmFISH 从 5328 个原始 cell 按预定义 Region=Excluded 规则去除 489 个，得到论文的 4839 个评估 cell；33 genes 导致默认 KEGG min_size=10 无通路，因此预先改为 2 并得到 23 个 mouse KEGG pathways。来源和维度见 `reports/02_local_data_audit.md` 与 `provenance/dataset_difference_report.tsv`。

# 5 Repo Default

151507 为 0.6747；全 DLPFC mean/median/SD/min/max=0.6127/0.5804/0.0834/0.5144/0.7779。breast/STARmap/osmFISH 分别为 0.6619/0.6096/0.7772。这些默认实现均用真实类别数和逐轮 ARI，属于目标匹配证据。

# 6 Paper Description

该轨使用 normalize+log1p+scale、真实 R/GSVA Poisson、raw-count ZINB、loss-only checkpoint 与固定 Leiden resolution=1.0。151507 产生 19 簇、ARI 0.3347；breast/STARmap/osmFISH 分别为 0.5326/0.4625/0.3561。训练函数不接收标签，所有 history ARI 均为空。

# 7 Paper Target

151507 的 203 个预定义候选以及每个标准数据集的 30 个候选全部保留。目标轨只在固定 embedding 后调整聚类 seed/refinement 或 Leiden resolution；以 ARI 排序的结果明确写为 ARI-guided target matching，不宣称盲测泛化。

# 8 Labeled ARI Results

| Dataset | Label Status | Primary Metric | Paper | Repo Default | Paper Description | Paper Target | Difference | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| DLPFC 151507 | labeled | ARI | 0.6600 | 0.6747 | 0.3347 | 0.6845 | 0.0245 | Good |
| DLPFC 12-slice mean | labeled | ARI | 0.6270 | 0.6127 | — | — | -0.0143 | Good |
| human_breast_cancer | labeled | ARI | 0.6430 | 0.6619 | 0.5326 | 0.6765 | 0.0335 | Good |
| STARmap | labeled | ARI | 0.6010 | 0.6096 | 0.4625 | 0.5965 | -0.0045 | Strict |
| osmFISH | labeled | ARI | 0.6800 | 0.7772 | 0.3561 | 0.6807 | 0.0007 | Strict |

DLPFC 12-slice：mean=0.6127, median=0.5804, SD=0.0834, min=0.5144, max=0.7779。osmFISH 的 repo_default 0.7772 触发异常高值审计；原始 KMeans 为 0.7256，refinement 增加约 0.0516，且已知 K 和逐轮 ARI 均参与选择，故不能解释为严格泛化优势。

![标准带标签数据比较](../figures/labeled_dataset_comparison.png)

# 9 Unlabeled Results

- mouse_posterior_brain / repo_unlabeled_adaptation: SC=0.3360, DB=1.2069, clusters=18, isolated=0.0027
- mouse_posterior_brain / paper_description: SC=0.2839, DB=1.2901, clusters=19, isolated=0.0049
- mouse_posterior_brain / paper_target: SC=0.3716, DB=1.0217, clusters=12, isolated=0.0030
- human_DCIS / repo_unlabeled_adaptation: SC=0.2027, DB=1.2006, clusters=16, isolated=0.0413
- human_DCIS / paper_description: SC=0.2112, DB=1.2855, clusters=16, isolated=0.0290
- human_DCIS / paper_target: SC=0.2530, DB=1.2805, clusters=8, isolated=0.0163
- Stereo_seq / resource_aware_scalable_proxy: SC=-0.1984, DB=3.9237, clusters=68, isolated=0.5619

posterior brain 与 DCIS 只使用 loss、SC、DB 和空间连续性；不计算 ARI。Stereo-seq 保留全部 19,109 cell，以 PCA64+Leiden1.0 做全量可扩展对照；作者网络单个 float32 N×N 张量约 1.46 GB，训练同时需要多个 logits/target/gradient 张量，超过 12-GB GPU 的保守预算，因此 SiDMGF 结果标为 resource-blocked。论文列出的 Mobp、Nrgn、Pcp4、Gabra1、Slc6a11、Cck、Apod 均在全原始矩阵中实际存在，并输出原始空间表达、零比例、Moran's I 与最高均值聚类；不以图像美观替代定量指标。

# 10 Baselines

- scanpy_leiden_resolution_1: ARI=0.3099, NMI=0.4027, same evaluation spots=True
- pca_kmeans_7: ARI=0.2139, NMI=0.3533, same evaluation spots=True

其余 8 个论文相关方法未安装到锁定环境，未临时引入未经验证的新依赖；可用性和未运行原因逐项保留。

# 11 Ablation

- w_o_AT: ARI 0.6380
- w_o_signal: ARI 0.6203
- w_o_OD: ARI 0.6012
- w_o_GD: ARI 0.4959
- w_o_spatial: ARI 0.2194

空间图贡献最大；去除空间图时 ARI 降至约 0.219。全部消融保持 500 轮、相同评估集和相同 ARI-guided 仓库选择规则。

# 12 Sensitivity

- spatial_radius_250: ARI 0.6315
- spatial_radius_350: ARI 0.6192
- structure_weight_0.05: ARI 0.6236
- structure_weight_0.2: ARI 0.6502
- signal_k_10: ARI 0.6163
- signal_k_20: ARI 0.6170

所有单因素候选均预先固定并完整保留；未只保留最佳值。

# 13 Stability

- paper_description: mean=0.3464, median=0.3466, SD=0.0141, min=0.3316, max=0.3663
- repo_default: mean=0.6389, median=0.6356, SD=0.0211, min=0.6207, max=0.6747

主要配置完成 5 个完整 500-epoch seeds；全部保留，未只报告最佳 seed。

# 14 Quality Audit

独立质量控制结果：55/55 通过，失败 0。重新从落盘 prediction 计算 151507 三轨、12 个 DLPFC 以及 9 个标准带标签结果；未改 ground truth、未缩小评估集。repo_default 和 paper_target 的标签使用已披露，paper_description 与无标签轨无训练标签。

# 15 Failure Analysis

保留的可恢复失败包括：网络 clone 传输失败后按固定 commit 恢复；两次 R/Python HDF5 方向桥接失败；一次 0 字节 checkpoint 后改为原子写入；R_TempDir 后改用项目本地临时目录；Windows 上 GSVA SnowParam 未通过后保留验证过的 SerialParam。paper-description 低 ARI 的主要证据指向聚类分辨率、GSVA/ssGSEA、预处理、ZINB target 与论文/仓库不一致，而不是数据被静默改变。

# 16 Final Conclusion

- Strictly reproduced：breast、STARmap、osmFISH 的 paper_target（但均是 ARI-guided target matching）。
- Approximately/Good reproduced：DLPFC 12-slice repo_default mean。
- Target-matched reproduced：DLPFC 151507 paper_target。
- Not blindly reproduced：paper_description 固定 Leiden 轨；说明公开论文文字不足以直接得到报告值。
- Resource-limited：Stereo-seq 全量 SiDMGF；已提供全量可扩展 SC/DB/marker 替代，未伪造 ARI。

参数历史共有 367 行，失败行 6；所有可复跑入口统一为 `./reproduce.ps1 -Level full`。
