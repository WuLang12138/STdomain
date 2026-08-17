# Adaptive APPNP-SiDMGF 文献新颖性审计

审计日期：2026-08-13

检索范围：APPNP / personalized PageRank GNN、adaptive propagation depth、adaptive PageRank/GPR、spatial transcriptomics GNN、spatial domain identification、dual graph、platform/data-quality-aware propagation。

来源策略：优先正式会议/期刊与原始论文；T1 学术检索工具在本会话未提供，按项目的 `nature-academic-search` 工作流使用出版商、PMLR、OpenReview/arXiv 等原始来源进行交叉检索。检索结论是“截至本次聚焦检索未发现”，不是穷尽性不存在证明。

## 1. 直接相关先前工作

| 工作 | 年份/载体 | 已覆盖的核心思想 | 与本项目的边界 |
|---|---:|---|---|
| Predict then Propagate (APPNP) | ICLR 2019 | 将预测器与 personalized PageRank 传播解耦，使用可调传播范围和 teleport probability | 本项目的 sparse APPNP 编码器直接建立在这一既有思想上，APPNP 本身没有新颖性 |
| GPR-GNN | ICLR 2021 | 学习 generalized PageRank 权重，适应不同图频率/同配与异配结构 | 已经证明“自适应 PageRank/GPR 权重”不是新概念；其适应依赖任务训练信号，与本项目的跨数据集 label-free 质量画像控制器不同 |
| CAPGNN | 2021 预印本 | 用 PPR 初始系数和 attention 学习局部/高阶邻居的传播组合，并结合无标签自监督信号 | 已覆盖 learnable adaptive propagation；本项目不能声称首次自适应传播 |
| AdaGPR | ACML 2022 / PMLR 2023 | 在深层 GCNII 中逐层学习 generalized PageRank 系数并分析 oversmoothing | 已覆盖 layer-wise adaptive PageRank；并非 ST 特定，也不是双图数据质量控制器 |
| AP-DGNN | Pattern Recognition 2024 | 按节点和类别自适应组合不同传播距离 | 进一步削弱“adaptive propagation”本身的新颖性 |
| asGNN | Bioinformatics 2024 | 空间转录组中自适应细化空间图，用于由组织图像预测空间表达 | “adaptive spatial GNN in ST”已存在，但它适配图结构/图像预测，不是 APPNP K/alpha 的双图 label-free 选择 |
| SiDMGF | Briefings in Bioinformatics 2026 | 空间图与信号图、双 GNN encoder、attention、ZINB/结构解码与空间域识别 | 本项目严格以其冻结复现为基线，仅替换 encoder |
| SpatialDG | Briefings in Bioinformatics 2026 | 表达相似图与空间图的 dual-GNN、attention、ZINB 和对比学习 | 双图 ST 域识别本身也不是新概念 |

主要来源：

- Johannes Gasteiger, Aleksandar Bojchevski, Stephan Günnemann. *Predict then Propagate: Graph Neural Networks meet Personalized PageRank*. ICLR 2019. https://arxiv.org/abs/1810.05997
- Eli Chien et al. *Adaptive Universal Generalized PageRank Graph Neural Network*. ICLR 2021. https://arxiv.org/abs/2006.07988
- Jun Hu et al. *Contrastive Adaptive Propagation Graph Neural Networks for Efficient Graph Learning*. https://arxiv.org/abs/2112.01110
- Kishan Wimalawarne, Taiji Suzuki. *Layer-wise Adaptive Graph Convolution Networks Using Generalized Pagerank*. PMLR 189:1117–1132. https://proceedings.mlr.press/v189/wimalawarne23a.html
- Wei Chen, Wenxu Yan, Wenyuan Wang. *Adaptive propagation deep graph neural networks*. Pattern Recognition 154:110607. https://doi.org/10.1016/j.patcog.2024.110607
- *Predicting spatially resolved gene expression via tissue morphology using adaptive spatial GNNs*. Bioinformatics 40(Suppl 2):ii111. https://academic.oup.com/bioinformatics/article/40/Supplement_2/ii111/7749079
- *Signal-based spatial domain identification of spatially resolved transcriptomics with multigraph fusion*. https://academic.oup.com/bib/article/doi/10.1093/bib/bbag052/8472822
- *SpatialDG: a novel spatial domain identification method ... based on dual-graph neural network*. https://doi.org/10.1093/bib/bbag145

## 2. 对四个强制问题的回答

1. **APPNP 是否已经用于 spatial transcriptomics domain identification？** 本次精确短语、PPR+ST、adaptive propagation+ST 的聚焦检索没有找到一篇明确以 APPNP encoder 完成 ST spatial-domain identification 的正式论文。检索找到了 ST 中的自适应图细化、PPR 用于其他生物网络任务、以及多个 GCN/GAT/dual-graph 域识别方法。这支持“直接组合可能较少见”，但不是不存在证明。

2. **是否已有根据 sequencing/data quality 自动调整 APPNP propagation 的方法？** 未找到直接根据 gene coverage、detection/throughput、sparsity 和 graph topology，在新 ST 数据集上 label-free 选择 APPNP K/alpha 的工作。已有 GPR-GNN、CAPGNN、AdaGPR 和 AP-DGNN 会学习传播组合，但机制、监督来源和适用任务不同。

3. **是否已有针对 spatial/signal dual graph 分别选择 K/alpha 的工作？** 检索到多种 dual/multi-graph ST 方法，但未找到分别为 spatial graph 与 pathway/signal graph选择 APPNP `(K, alpha)` 的明确先例。现有 dual-graph 新工作意味着“双图”不能单独构成新颖性。

4. **真正可能新增的部分是什么？** 只可能是这一窄组合：在 SiDMGF 冻结的双图无监督框架内，以不读取目标标签的数据质量/图拓扑画像，为两个图分别提出可审计的 APPNP 参数选择，并以 grouped/held-out/cross-platform 协议验证。但当前实验的 held-out ARI 结果为负，所以这仍是**未被性能证据支持的方法假设**，不能称为已验证创新。

## 3. 审计结论

本项目不得使用“首次 adaptive propagation”“首次 PageRank GNN”或“首次 dual-graph ST”之类表述。可以准确描述为：**一项针对 SiDMGF 的、质量画像驱动双图 APPNP 参数选择的复现性探索**。是否具备可发表的新颖性还需更系统的数据库检索与、最关键的、独立 held-out 正向结果；本阶段严格实验未提供后者。
