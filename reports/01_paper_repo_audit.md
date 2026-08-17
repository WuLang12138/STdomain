# 论文与作者仓库审计

## 固定对象

- 论文：*Signal-based spatial domain identification of spatially resolved transcriptomics with multigraph fusion*，Briefings in Bioinformatics 27(1), bbag052，DOI `10.1093/bib/bbag052`。
- 本地论文：`paper/sidmgf_paper.pdf`，12 页，已完成逐页文本抽取和关键页渲染核验。
- 作者仓库：`https://github.com/xkmaxidian/SIDMGF`，默认分支 `master`。
- 固定提交：`b418d3e9fd494120b5a5acdc06c40411b9162fb2`（2026-04-05，`update readme`）。
- 获取方式：常规 Git 传输两次失败后，从该固定提交的 `raw.githubusercontent.com` 逐文件还原核心代码与 DLPFC 教程。`vendor/SIDMGF` 不是伪装的 Git checkout；这一限制已明确记录。

## 完整性核验

固定提交的 README、LICENSE、`model/`、`process/` 和 `Tutorials/SiDMGF_DLPFC.ipynb` 均已保存。核心 Python 文件保持作者原文，复现兼容代码另写在 `src/` 与 `scripts/`，不静默修改 vendor 源码。

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| README.md | 1,398 | `6E09AF386D8AB5FC4CBE1E88AF90770E474F138C789A207387EF10A8253D32C3` |
| model/SiDMGF.py | 2,871 | `A8C627A52C8F79D2BE4828788C6D666C109ADDAB52A01006221A09C117097343` |
| model/decoders.py | 3,427 | `2C789707350E81214D0AA14B6560BAA33A895DE83C3A487CB3D4E62804352C4C` |
| model/encoder.py | 1,266 | `5BE9F099CD8A20043D6896CA82F6548B56D05CA123FDE7AE4FC759C67AE8B917` |
| model/layers.py | 1,654 | `2EC050A5E911158C3F4A6219F86816B58DEC9E88AE4235B579EDBB7682BEC70D` |
| model/utils.py | 1,028 | `10129C30B9E5B0D9F122BDC442B18E60FE9E862995287A8ED3D74D4B32760487` |
| process/utils.py | 5,981 | `CDA741266503E5ACA73AEE6F184E8DB2147BA349194D0DC4A38D1414667BC4EA` |
| process/gene_programs.py | 8,450 | `092D485D85C57D5082F1A39E76778946E2B1A404CFF09E23FE18FBE7B791088B` |
| Tutorials/SiDMGF_DLPFC.ipynb | 5,732,007 | `91DCCC7C724F7D6AD8C1C5E1BAD954E418AEBF42E62CE5C673F09A5EE059081D` |

## 论文方法基线

论文要求保留 3,000 个高变基因，对表达进行归一化、log 转换和缩放；以人类 KEGG 的 356 个通路为输入，使用 R/GSVA 的 Poisson kernel 产生通路活性；构建半径空间图和按余弦相似度加权的 KNN 信号图；两个 GNN 编码器经注意力融合；图解码器与 ZINB 表达解码器联合约束；最终由 Scanpy Leiden 聚类。论文图 2 对 151507 报告的 SiDMGF ARI 为 **0.660**。

## 仓库默认行为

当前固定提交的 DLPFC 教程采用 3,000 HVG、总量归一化和非零中心缩放，但没有 `log1p`；通路活性由 Python `gseapy.ssgsea` 计算；151507 空间半径为 300，信号图 K=15；模型维度为 3000→128→64，NAdam 学习率 0.001、weight decay 5e-4，训练 500 epochs；损失权重为 ZINB 1.0、结构 0.1；每轮使用由真实标签类别数确定 K 的 KMeans，并以 ARI 选择最佳轮次；随后进行 20 邻域空间 refinement。

这意味着 repo_default 不是盲测：真实标签没有进入梯度或模型输入，但进入聚类数、最佳 epoch 选择和 BestMap 标签映射。因此所有 Track A 结果都标记为 **ARI-guided target matching**。

## 关键历史差异

仓库提交 `56fa9219` 删除了 `GSVA_scores.R`，并把 `process/utils.py` 从 R/GSVA 替换为 Python/ssGSEA。论文仍描述 R/GSVA Poisson kernel。该差异直接决定 Track A 与 Track B 的通路活性矩阵来源，属于关键复现分叉。

## 三轨执行边界

- Track A `repo_default`：保留固定提交教程的预处理、Python/ssGSEA、图构建、KMeans、训练中 ARI 选择和 refinement；所有标签引导步骤显式披露。
- Track B `paper_description`：加入 log1p；使用 R/GSVA Poisson；采用论文的 ZINB 原始计数目标和无标签表示学习；使用 Leiden；仅在最终评价阶段读取标签。
- Track C `paper_target`：从 Track B 出发，进行有限且完整记录的半径、信号图 K、损失权重、Leiden resolution 和 seed 搜索；如 ARI 用于选择配置，将明确标记为 ARI-guided。

完整逐项差异见 `provenance/paper_repo_discrepancy.tsv`。
