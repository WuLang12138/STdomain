# Adaptive APPNP-SiDMGF Innovation Task

# 基于已完成 SiDMGF 复现的 APPNP 自适应编码器创新实验

# 目标 + 实现 + 实验设计 + ARI 验收 + 防过拟合质检一体化规范

---

# 0. 任务性质

本任务是已经基本完成的 SiDMGF 论文复现项目的第二阶段创新实验。

不得重新从零开始整个复现项目。

必须首先读取并理解现有：

* AGENTS.md
* REPRODUCTION_TASK.md
* state/
* reports/
* metrics/
* configs/
* runs/
* provenance/
* vendor/SIDMGF/
* 已有模型、embedding、预测标签和实验日志

然后在已经验证过的 SiDMGF 基线基础上继续开发。

本阶段的工作名称暂定为：

AdaAPPNP-SiDMGF

该名称仅作为代码和实验代号。

在完成文献检索之前，不得声称其具有论文意义上的“首次提出”或“全新方法”。

---

# 1. 已知项目状态

上一阶段 SiDMGF 复现已经基本完成。

在开始创新实现前，必须自行从项目中的：

reports/reproduction_report.md

reports/quality_control_report.md

metrics/

runs/

state/

重新核实实际完成状态。

已知特殊情况：

Stereo-seq 全量 SiDMGF 因原模型稠密解码器超过约 12 GB GPU 显存预算，没有完成原始全量 dense-decoder 路径。

但已有：

* 全部约 19,109 cells 的可扩展替代评价；
* 七个论文 marker gene 的验证。

本阶段的主要研究目标是：

有 Spot/cell 级可靠标签、能够计算 ARI 的数据。

因此：

Stereo-seq 不属于本阶段 ARI 优化的主要数据集。

不得因为 Stereo-seq dense decoder 问题阻塞 APPNP 创新实验。

Stereo-seq 后续只需要：

1. 保证新 encoder 不产生明显可扩展性退化；
2. 在已有 scalable evaluation 路径上做兼容性 smoke test；
3. 如资源允许再进行扩展；
4. 不要求为了本阶段创新强行恢复 full dense decoder。

---

# 2. 核心研究假设

本阶段要检验以下核心假设：

不同空间转录组测序平台之间存在明显的数据属性差异，例如：

* 可测基因总数不同；
* 每个 spot/cell 检出的基因数不同；
* library size 不同；
* count depth 不同；
* zero/dropout fraction 不同；
* gene detection rate 不同；
* 表达矩阵稀疏度不同；
* 技术噪声水平不同；
* pathway coverage 不同；
* 空间分辨率不同；
* spatial graph 拓扑不同；
* signal graph 拓扑不同。

这些数据差异可能意味着：

固定传播深度的 GCN 并不是所有数据集的最优 encoder。

APPNP 将预测变换和图传播解耦，可以通过传播步数 K 和 teleport/residual 参数 alpha 控制有效传播范围。

因此，本研究假设：

“根据每个数据集自身的测序和图结构特征，自适应地确定 APPNP 的传播参数，可能比固定 GCN encoder 或固定 APPNP 参数获得更适合该数据集的空间表示，并最终提高空间域识别 ARI。”

需要通过严格实验验证该假设。

不得预设假设一定成立。

---

# 3. 关于“测序准确度”的定义

用户所说的“不同平台基因通量准确度不同”不能在没有外部 ground truth 的情况下直接被定义成真实 sequencing accuracy。

因此代码和报告中不得把无法直接观测的量写成：

sequencing_accuracy

除非确实存在外部 QC ground truth。

本项目使用以下可观测 proxy 描述 measurement quality / sequencing depth：

* genes measured per platform；
* median detected genes per cell/spot；
* median total counts；
* mean total counts；
* library size CV；
* zero fraction；
* non-zero fraction；
* gene detection rate；
* cell detection rate；
* expression sparsity；
* dispersion；
* HVG fraction；
* low-count fraction；
* pathway gene coverage；
* pathway count；
* expression entropy；
* optional technical-noise proxies。

统一称为：

measurement_quality_features

而不是未经验证的：

sequencing_accuracy

---

# 4. 不得破坏上一阶段复现结果

上一阶段的：

runs/repo_default

runs/paper_description

runs/paper_target

metrics/

reports/

必须视为冻结的研究基线。

不得：

* 覆盖；
* 删除；
* 重新命名；
* 修改历史 CSV；
* 修改原始结果；
* 用创新实验覆盖旧 checkpoint。

创新实验必须使用新的独立路径。

建议：

runs/innovation_appnp/

metrics/innovation_appnp/

configs/innovation_appnp/

reports/innovation_appnp/

figures/innovation_appnp/

models/innovation_appnp/

logs/innovation_appnp/

provenance/innovation_appnp/

---

# 5. Git 隔离

开始修改代码前：

执行 git status。

保存当前 commit。

如工作区干净，则建立独立分支：

innovation/adaptive-appnp

如果工作区存在未提交的复现工作：

先安全保存 checkpoint commit 或 patch。

不得丢失历史复现结果。

记录：

provenance/innovation_appnp/baseline_git_commit.txt

provenance/innovation_appnp/innovation_branch.txt

---

# 6. 锁定 SiDMGF 基线

开始任何 APPNP 实验之前，必须建立：

provenance/innovation_appnp/baseline_lock.json

对每个 labeled dataset / slice 记录：

* dataset；
* sample；
* platform；
* baseline track；
* baseline config；
* baseline seed；
* baseline ARI；
* baseline NMI；
* baseline F1；
* preprocessing config；
* graph config；
* clustering config；
* model config；
* source run directory；
* source metric file；
* source commit；
* checksum。

基线优先顺序：

1. 上一阶段最终通过 QC 的 paper_target；
2. 若某数据没有 paper_target，则使用 paper_description；
3. 再没有才使用 repo_default。

但不得简单取历史中任意最高 ARI。

必须选择上一阶段最终报告中已经认定为：

validated reproduction result

的配置。

这个配置称为：

LOCKED_GCN_BASELINE

创新实验所有提升都必须相对于它计算。

---

# 7. 基线重新确认

由于代码随后会修改，在正式 APPNP 实验前：

至少抽取：

* DLPFC 151507；
* 一个额外 DLPFC slice；
* STARmap 或 osmFISH 中至少一个；

重新运行 LOCKED_GCN_BASELINE smoke verification。

检查新的代码分支是否仍能得到与历史基线基本一致的 ARI。

允许随机误差。

若出现明显差异：

先修复 baseline regression。

不得在 baseline 已经被代码修改破坏的情况下比较 APPNP。

---

# 8. 主要目标数据

本阶段只把具有可靠 Spot/cell 级人工标签、能够计算 ARI 的数据纳入主要创新验收。

优先包括：

## Human DLPFC

12 slices。

DLPFC 151507 是核心示例，但最终不能只在 151507 上判断成功。

---

## Human Breast Cancer

有可靠 pathologist annotation 的样本。

---

## STARmap Mouse Visual Cortex

有人工 cortical layer annotation。

---

## osmFISH Mouse Cortex

有人工 anatomical domain annotation。

---

## 其他上一阶段已经确认具有可靠 cell/spot-level labels 的数据

可以加入。

---

# 9. 非主要创新目标数据

以下无可靠 spot/cell-level ground truth 的数据：

不得纳入主要 ARI 优化。

例如：

* mouse posterior brain；
* Stereo-seq；
* 其他只有区域级参考而没有可靠 cell-level label 的样本。

这些数据可以作为：

* generalization；
* scalability；
* SC/DB；
* marker；
* biological consistency；

补充验证。

不能影响主要 APPNP 参数选择。

---

# 10. 创新模型的结构原则

原始 SiDMGF 的整体框架必须尽量保持不变。

保持：

1. expression preprocessing；
2. pathway activity / GSVA；
3. spatial graph；
4. signal graph；
5. dual-graph architecture；
6. attention fusion；
7. MLP fusion；
8. graph decoder；
9. omics/ZINB decoder；
10. combined training objective；
11. downstream clustering；
12. ARI evaluation。

本阶段第一原则：

只替换 encoder。

即：

Original:

Spatial Graph → GCN Encoder → Hs

Signal Graph → GCN Encoder → Ha

修改为：

Spatial Graph → APPNP Encoder → Hs_APPNP

Signal Graph → APPNP Encoder → Ha_APPNP

随后仍进入原来的：

Attention Fusion
→ MLP
→ Dual Decoder
→ Embedding
→ Clustering

这样才能合理评估：

GCN → APPNP

本身是否带来增益。

---

# 11. APPNP Encoder 定义

APPNP encoder 不应只是直接对原始高维表达反复传播。

建议结构：

Input X

→ feature predictor / projection MLP

→ H0

→ APPNP propagation

→ H_APPNP

基本传播形式按照标准 APPNP：

H^(0) = H0

H^(k) =
(1 - alpha) * A_norm * H^(k-1)

* alpha * H^(0)

最终：

H_APPNP = H^(K)

其中：

K：

propagation steps。

alpha：

teleport / initial residual coefficient。

必须核对具体实现的：

* adjacency normalization；
* self-loop；
* edge weight；
* dropout；
* caching；
* sparse implementation。

---

# 12. 两个图分别自适应

不得默认 spatial graph 和 signal graph 使用完全相同 APPNP 参数。

需要支持：

K_spatial

alpha_spatial

K_signal

alpha_signal

原因：

两张图表达的信息和拓扑性质不同。

Spatial graph：

主要表达物理邻域。

Signal graph：

主要表达 pathway activity 相似性，并可能具有 edge weight。

因此模型必须支持：

APPNP(
K_spatial,
alpha_spatial
)

和：

APPNP(
K_signal,
alpha_signal
)

独立设置。

第一阶段可以测试共享参数。

最终必须比较：

shared APPNP parameters

vs

graph-specific APPNP parameters

---

# 13. Signal Graph Edge Weight

signal graph 是 weighted graph 时：

APPNP 必须正确使用 edge_weight。

不得将 weighted signal graph 在无记录情况下变成 unweighted graph。

必须建立 unit test：

相同 graph：

weighted APPNP

和：

unweighted APPNP

输出应有可解释差异。

---

# 14. Sparse-First Implementation

APPNP 传播必须保持 sparse。

禁止：

将 N × N adjacency 转成 dense tensor。

尤其不得：

adj.to_dense()

用于正式数据传播。

原因：

这会重新引入 Stereo-seq 规模上的 O(N²) 内存问题。

实现优先级：

1. 复用项目现有 sparse graph representation；
2. 使用 torch sparse primitives；
3. 如果当前环境已有兼容 PyTorch Geometric，则可使用其 APPNP；
4. 如果加入 PyG 会破坏 sidmgf 环境，则自行实现 sparse APPNP。

不得仅为了 APPNP 强制破坏已经稳定的 sidmgf 环境。

---

# 15. APPNP Reference Test

建立：

tests/test_appnp_encoder.py

至少验证：

1. toy graph numerical correctness；
2. propagation K；
3. alpha；
4. self-loop；
5. normalization；
6. weighted edge；
7. gradient；
8. backward；
9. deterministic behavior；
10. sparse behavior；
11. no adjacency densification。

如果环境已有 PyG APPNP：

使用小型图比较自定义实现和 PyG APPNP。

误差必须在合理浮点范围内。

---

# 16. 缓存规则

如果采用 normalized adjacency cache：

必须保证：

cache 与当前 dataset / graph 唯一对应。

切换：

* slice；
* spatial graph；
* signal graph；
* r；
* KNN graph；

时必须正确失效缓存。

不得让前一个数据集的 graph cache 泄漏到下一数据集。

---

# 17. Dataset Quality Profile

必须为每个数据集自动生成：

dataset_quality_profile.json

以及总表：

metrics/innovation_appnp/dataset_quality_features.csv

至少包括以下 label-free 特征。

---

## 17.1 Basic Size

n_cells

n_spots

n_genes_raw

n_genes_after_filter

n_HVG

n_pathways

---

## 17.2 Detection / Throughput

median_genes_per_cell

mean_genes_per_cell

median_counts_per_cell

mean_counts_per_cell

counts_std

counts_cv

genes_per_cell_cv

zero_fraction

nonzero_fraction

gene_detection_rate

low_count_fraction

---

## 17.3 Expression Structure

mean_gene_variance

median_gene_variance

mean_dispersion

median_dispersion

HVG_fraction

expression_sparsity

expression_entropy

---

## 17.4 Pathway Coverage

pathway_count

genes_mapped_to_pathways

pathway_gene_coverage

mean_pathway_activity_variance

median_pathway_activity_variance

---

## 17.5 Spatial Graph

n_nodes_spatial

n_edges_spatial

mean_degree_spatial

median_degree_spatial

degree_cv_spatial

isolated_fraction_spatial

connected_components_spatial

graph_density_spatial

median_neighbor_distance

neighbor_distance_cv

---

## 17.6 Signal Graph

n_nodes_signal

n_edges_signal

mean_degree_signal

median_degree_signal

degree_cv_signal

isolated_fraction_signal

connected_components_signal

graph_density_signal

mean_edge_weight_signal

std_edge_weight_signal

median_edge_weight_signal

---

## 17.7 Platform Information

platform

organism

tissue

spatial_resolution_if_known

但 platform 名称只是辅助特征。

自适应模型应优先根据实际测量数据特征工作，而不是简单写死：

Visium → K=...

STARmap → K=...

osmFISH → K=...

否则难以证明真正具有数据自适应能力。

---

# 18. 第一阶段：固定 APPNP 基线

在设计复杂自适应算法之前：

必须先建立：

FIXED_APPNP

作为必要对照。

即：

所有 labeled datasets 使用相同：

K

alpha

或：

K_spatial

K_signal

alpha_spatial

alpha_signal。

目标：

回答：

“仅仅把 GCN 换成 APPNP 是否已经能够提升 ARI？”

如果固定 APPNP 已经提升：

必须继续验证自适应 APPNP 是否进一步提升。

否则不能把 APPNP 本身带来的提升误称为 adaptive mechanism 的贡献。

---

# 19. APPNP 初始候选范围

使用资源受限的 coarse-to-fine search。

第一阶段建议候选：

K：

2
4
6
8
10
12
16
20

必要时：

24

alpha：

0.05
0.10
0.15
0.20
0.30

传播 dropout：

首先固定为：

0

如果实验表明需要再测试：

0.05
0.10

不得一开始同时搜索大量维度。

第一阶段优先搜索：

K
alpha

其他网络参数保持 LOCKED_GCN_BASELINE 对应设置。

---

# 20. Search Budget

必须根据现有 GPU/CPU 和上一阶段运行时间建立：

configs/innovation_appnp/search_budget.yaml

包含：

max_trials_per_dataset

max_parallel_trials

max_GPU_hours

max_CPU_hours

early_pruning

coarse_grid

refinement_grid

禁止无边界搜索。

搜索策略：

coarse

→ identify promising region

→ local refinement

而不是完整笛卡尔积暴力搜索所有组合。

---

# 21. Oracle APPNP 仅作为诊断上界

允许在 labeled dataset 上使用 ARI 找：

每个 dataset 的最佳：

K

alpha

K_spatial

K_signal

alpha_spatial

alpha_signal

该结果命名为：

ORACLE_APPNP

作用：

回答：

“如果我们知道标签，APPNP 参数的理论可调空间是否足以提高 ARI？”

ORACLE_APPNP 很重要，但：

不得作为最终创新结果。

因为它使用了 target labels 选择参数。

必须明确标记：

LABEL-GUIDED ORACLE UPPER BOUND

不得把它称为：

automatic adaptive APPNP。

---

# 22. 真正的创新目标：Label-Free Adaptive APPNP

本项目最终主方法必须满足：

在目标数据集推理和参数选择阶段：

不使用真实 labels。

真实 labels 只能用于：

最终 ARI evaluation。

因此需要开发：

AdaptivePropagationController

输入：

dataset_quality_features

graph_statistics

expression_quality_features

pathway_quality_features

输出：

K_spatial

alpha_spatial

K_signal

alpha_signal

可选：

propagation_dropout

该 controller 必须在没有 target label 的情况下运行。

---

# 23. 自适应策略分阶段探索

不要立即构建复杂神经 meta-model。

当前 labeled datasets 数量有限。

优先研究低容量、可解释方法。

至少探索以下策略。

---

## Strategy A — Quality-Aware Rule

根据：

* n_genes；
* detection rate；
* zero fraction；
* counts CV；
* pathway coverage；
* graph degree；
* graph density；
* isolated fraction；

构建简单的：

quality score

graph propagation score

再映射到：

K

alpha。

要求规则可解释。

---

## Strategy B — Meta-Feature Predictor

使用 development datasets 中：

dataset_quality_features

预测：

best K / alpha

或各 candidate configuration 的 expected utility。

模型只能使用低复杂度模型，例如：

* regularized linear/ridge model；
* shallow decision tree；
* small random forest；
* nearest-neighbor in meta-feature space；

不得在少量 dataset 上训练复杂深度 meta-network。

---

## Strategy C — Label-Free Internal Selection

在目标 dataset 本身不看标签，使用以下内部指标选择 APPNP 参数：

* embedding cluster stability；
* seed stability；
* SC；
* DB；
* spatial continuity；
* reconstruction loss；
* graph reconstruction quality；
* expression reconstruction quality；
* embedding collapse / oversmoothing penalty；
* neighborhood consistency；
* local vs global variance preservation。

可以构建：

unsupervised_selection_score。

development data 上允许使用 ARI 研究：

哪些无监督 proxy 与 ARI 更相关。

但确定 proxy 计算公式后：

必须冻结。

held-out target dataset 上不得再根据 ARI 修改 proxy 权重。

---

# 24. Oversmoothing Monitoring

传播 K 增大可能导致表示逐渐平滑。

必须监控：

embedding variance

pairwise cosine similarity

edge-local similarity

global similarity

feature norm

Dirichlet-energy-like smoothness metric

effective rank

clusterability

每个 propagation step k 都可以记录：

H^(k)

的统计特征。

生成：

metrics/innovation_appnp/propagation_dynamics.csv

用于研究：

不同测序质量 / graph structure 下：

最佳传播深度为何不同。

这部分不仅服务调参，也服务后续论文机制解释。

---

# 25. Optional Adaptive Early Stopping of Propagation

允许开发：

Adaptive-K

而不是只从固定离散 K 中选择。

可采用：

从 k = 1 开始传播。

每步计算：

representation change

local consistency gain

oversmoothing penalty

当：

局部结构收益已经进入平台期，

同时继续传播开始显著损失表示多样性时：

停止传播。

最终：

K = adaptive stopping step。

该机制必须完全 label-free。

需要与：

fixed K

oracle K

进行对照。

---

# 26. Alpha Adaptation

不得只研究 K。

alpha 决定每次传播保留多少初始表示。

应研究：

数据质量较低或 graph noise 较高时：

是否需要更大的 initial residual；

数据特征可靠且 graph structure 清晰时：

是否可以允许更强传播。

这只是研究假设。

必须由实验验证。

不得硬编码为结论。

支持：

adaptive alpha_spatial

adaptive alpha_signal。

---

# 27. Development / Validation / Test Separation

这是本阶段最关键的科学质检之一。

目标是最终声称：

“根据数据特性自动选择 APPNP 参数。”

因此不能：

在每个数据集上看 ARI 调 K，

再把最佳结果称为自适应方法。

必须建立开发和 held-out 验证机制。

---

# 28. DLPFC Split

DLPFC 有多个 slices。

优先根据：

donor / individual

进行 grouped evaluation。

如果 donor metadata 可用：

使用：

leave-one-donor-out

或类似 grouped cross-validation。

不得把同一 donor 的高度相关 slices 随机拆到 train/test 后声称完全独立。

如果 donor mapping 无法恢复：

至少按 slice 做预先固定 split。

split 必须在任何 adaptive rule 调整之前保存到：

configs/innovation_appnp/evaluation_split.yaml

---

# 29. Cross-Platform Validation

由于创新假设涉及平台差异：

必须增加 cross-platform evaluation。

在条件允许时执行：

Leave-One-Platform-Out

例如：

development：

Visium + STARmap

test：

osmFISH

然后轮换。

由于可用平台和 labeled dataset 数量有限：

报告中必须说明统计限制。

不能过度宣称泛化。

---

# 30. Main Adaptive Model Selection Rule

最终用于论文主结果的 adaptive controller：

必须只使用 development data 设计。

一旦结构、threshold、proxy weight 或 meta-model 确定：

必须冻结。

然后在 held-out dataset 上：

1. 读取数据；
2. 计算 label-free quality profile；
3. 自动输出 APPNP 参数；
4. 训练模型；
5. 完成 clustering；
6. 最后才加载 ground truth；
7. 计算 ARI。

必须保存时间顺序证据。

---

# 31. Ground Truth Isolation

最好在 held-out adaptive selection 阶段：

代码层面将 label 隔离。

例如：

parameter selector 函数不得接收：

labels

annotation

ARI

ground_truth。

建立测试：

tests/test_no_label_access.py

确认：

AdaptivePropagationController

的 API 中不存在 label 参数。

---

# 32. Primary Encoder-Only Comparison

第一类主结果必须保持除 encoder 外所有条件一致。

比较：

GCN_BASELINE

FIXED_APPNP

ADAPTIVE_APPNP

必须使用相同：

* raw data；
* preprocessing；
* HVGs；
* GSVA；
* spatial graph；
* signal graph；
* graph construction parameters；
* decoders；
* loss；
* optimizer framework；
* training budget；
* downstream clustering method；
* clustering configuration；
* evaluation cells。

如果 APPNP 需要不同 learning rate：

应首先固定 baseline learning rate。

只有后续 secondary optimization 才允许调整。

这组实验命名：

ENCODER_ONLY_COMPARISON

它是证明 encoder 创新贡献的核心。

---

# 33. Secondary System-Level Optimization

encoder-only 实验完成后：

允许进行第二类：

SYSTEM_OPTIMIZED_COMPARISON。

可针对 APPNP 调整：

* learning rate；
* dropout；
* lambda；
* embedding dimension；
* APPNP K；
* APPNP alpha。

但仍不得：

通过单独调整下游 clustering 来掩盖 embedding 较差的问题。

如果需要重新优化 clustering：

必须单独报告：

APPNP + clustering retuning

不能与 encoder-only improvement 混在一起。

---

# 34. Primary Improvement Definition

“ARI 提升 1%”在本项目中为了避免歧义，定义为：

ABSOLUTE ARI GAIN >= 0.01

即：

DeltaARI_abs =
ARI_APPNP - ARI_LOCKED_GCN_BASELINE

目标：

DeltaARI_abs >= +0.01

例如：

0.660 → 0.670

属于达到目标。

同时计算：

RelativeGainPercent =
(ARI_APPNP - ARI_BASELINE)
/
ARI_BASELINE

* 100%

但最终主要判据使用：

absolute ARI gain。

---

# 35. Dataset-Level Stretch Goal

理想目标：

每个主要 labeled dataset：

DeltaARI_abs >= +0.01

但由于不同数据性质不同：

不得通过不科学调参强行让每一个 dataset 达标。

因此分为：

PRIMARY AGGREGATE TARGET

和：

DATASET-LEVEL STRETCH TARGET。

---

# 36. Primary Aggregate Acceptance

Adaptive APPNP 的主要成功标准：

在预先确定的 held-out labeled evaluation set 上：

## MacroMean(ARI_APPNP)

MacroMean(ARI_LOCKED_GCN_BASELINE)

> = 0.01

并满足：

至少大多数主要 held-out dataset / slice 的 ARI 不下降。

同时报告：

mean gain

median gain

minimum gain

maximum gain

positive-improvement ratio

negative-improvement ratio。

---

# 37. Non-Inferiority Constraint

不得为了少数 dataset 大幅提高而牺牲其他数据。

建议主要约束：

任何主要 labeled dataset 的平均 ARI 不应出现：

DeltaARI < -0.02

如果出现：

必须分析原因。

如果 APPNP 平均提升 > 0.01，

但多个平台明显下降：

不能简单宣称获得普适改进。

---

# 38. DLPFC Specific Acceptance

DLPFC 不能只看 151507。

必须计算：

12 slice paired results。

对每个 slice：

ARI_GCN

ARI_APPNP

DeltaARI

并计算：

mean

median

SD

positive slice count

negative slice count。

目标：

DLPFC macro gain 尽量 >= 0.01。

DLPFC 151507：

作为重点可视化案例。

但不能作为唯一成功标准。

---

# 39. Multi-Seed Evaluation

每个最终候选配置：

至少 5 seeds。

如果计算资源允许：

10 seeds。

APPNP 与 GCN 比较尽可能使用相同 seed 集合。

保存：

metrics/innovation_appnp/paired_seed_results.csv

不得：

只选最佳 APPNP seed

然后与 GCN 平均值比较。

---

# 40. Statistical Analysis

对于 DLPFC 多 slices：

使用 paired comparison。

报告：

* mean DeltaARI；
* median DeltaARI；
* confidence interval；
* paired statistical test；
* effect size。

具体统计方法根据分布和样本量合理选择。

对于单个 dataset 多 seed：

seed 不是完全独立 biological replicate。

不得把 seed 数量伪装成 biological sample size。

报告时必须区分：

technical stochastic variation

和：

independent dataset evidence。

---

# 41. Required Ablation Study

必须至少运行：

## A0

Original SiDMGF GCN

## A1

Fixed APPNP

## A2

Adaptive K only

alpha fixed

## A3

Adaptive alpha only

K fixed

## A4

Adaptive K + alpha

## A5

Separate spatial/signal K

## A6

Separate spatial/signal K + alpha

## A7

Oracle APPNP

仅诊断上界。

## A8

Final label-free adaptive controller

主创新模型。

---

# 42. Adaptive Feature Ablation

必须测试：

Full quality features

去掉：

gene count / throughput features

去掉：

zero / sparsity features

去掉：

spatial graph features

去掉：

signal graph features

去掉：

platform identity

目标：

确认性能提升是否真的来自：

dataset-aware information。

---

# 43. Platform Label Ablation

非常重要：

训练一个 adaptive model：

使用 platform categorical label。

再训练：

不使用 platform name，

只使用实际 data statistics。

如果后者能够保持性能：

更能支持：

真正根据数据性质自适应，

而非简单记忆平台。

---

# 44. Fixed-Best APPNP Comparison

必须寻找：

GLOBAL_FIXED_BEST_APPNP

即：

所有 development datasets 使用一个全局最优固定 APPNP 配置。

最终比较：

GCN

GLOBAL_FIXED_BEST_APPNP

ADAPTIVE_APPNP

否则无法回答：

adaptive strategy 是否真的比“换成 APPNP + 一个好参数”更好。

---

# 45. Oracle Gap Analysis

计算：

OracleGain

AdaptiveGain

Oracle-Adaptive Gap

如果：

Oracle APPNP 明显能提高 ARI，

但 adaptive APPNP 达不到：

说明问题主要是参数 selector。

如果：

Oracle APPNP 本身无法超过 GCN：

说明 APPNP encoder 假设可能不适合该 dataset。

必须分别分析。

---

# 46. APPNP Propagation Diagnostics

对最终数据至少保存：

每一步 k 的：

* representation norm；
* effective rank；
* local graph smoothness；
* global similarity；
* clusterability proxy；
* SC；
* DB；
* reconstruction metrics。

然后生成：

figures/innovation_appnp/propagation_depth/

用于解释：

为什么某些数据需要较浅传播，

另一些需要较深传播。

---

# 47. Dataset Property vs Optimal K

生成：

dataset_property_vs_K.csv

分析：

optimal K

与以下变量关系：

n_genes

genes_per_cell

zero_fraction

count depth

pathway coverage

spatial graph degree

signal graph degree

graph density

neighbor distance

等。

绘制：

scatter

correlation heatmap

trend plot。

不得因为少量样本发现相关性就声称因果关系。

---

# 48. Dataset Property vs Alpha

同样分析：

optimal alpha

与：

measurement quality

graph structure

之间的关系。

区分：

spatial alpha

signal alpha。

---

# 49. Clustering Freeze Rule

为了确保改进来自 encoder：

ENCODER_ONLY_COMPARISON 中：

必须冻结上一阶段最终基线使用的 clustering pipeline。

不得使用 ARI 为每个 APPNP run 单独寻找最佳 Leiden resolution。

如果 baseline 当时采用一个确定的 resolution policy：

APPNP 也使用相同 policy。

---

# 50. Clustering-Retuned Result

可以额外运行：

APPNP_CLUSTER_RETUNED

但必须单独报告。

不能把：

encoder improvement

和：

clustering retuning improvement

混成一个数字。

---

# 51. No Data Filtering for Gain

不得为了提高 APPNP ARI：

* 删除边界 cells；
* 删除预测错误 spots；
* 改 QC threshold 后只保留更简单数据；
* 改 ground truth；
* 改评价 cell set。

ENCODER_ONLY_COMPARISON 必须与 LOCKED_GCN_BASELINE 使用完全相同 evaluation cells。

---

# 52. Dense Decoder Constraint

APPNP encoder 改造不得强制修改 decoder 作为第一阶段工作。

特别是：

Stereo-seq dense decoder 已知具有显存瓶颈。

本阶段：

不要把 decoder scalability 与 APPNP encoder innovation 混成同一个研究变量。

如果以后开发 sparse decoder：

必须作为独立创新任务。

---

# 53. Memory Measurement

APPNP 与 GCN 比较同时记录：

peak GPU memory

peak RAM

training time

inference time

parameter count

propagation time

APPNP 的 ARI 提升如果伴随极高计算代价：

必须报告。

---

# 54. Environment

继续读取上一阶段：

state/active_environment.json

优先使用已经通过复现验证的环境。

如果：

sidmgf

已经是 active environment：

首先尝试继续使用。

如果 APPNP 自定义 sparse implementation 能避免新依赖：

优先如此。

只有必须时才新增 dependency。

不得因为 APPNP 实验破坏上一阶段已经稳定的 environment。

任何新增包记录到：

logs/innovation_appnp/environment_changes.log

并重新导出 lock file。

---

# 55. Implementation Structure

建议创建：

src/innovation_appnp/
**init**.py
appnp_encoder.py
adaptive_controller.py
dataset_profile.py
propagation_diagnostics.py
adaptive_scoring.py
search.py

scripts/innovation_appnp/
00_lock_baselines.py
01_profile_datasets.py
02_test_appnp.py
03_run_fixed_appnp.py
04_run_oracle_search.py
05_build_adaptive_controller.py
06_run_heldout_adaptive.py
07_run_ablations.py
08_run_statistics.py
09_generate_figures.py
10_generate_report.py

configs/innovation_appnp/
baseline_lock.yaml
fixed_appnp.yaml
search_space.yaml
adaptive_controller.yaml
evaluation_split.yaml
search_budget.yaml

---

# 56. Innovation Run Structure

每个 run：

runs/innovation_appnp/<dataset>/<sample>/<run_id>/

必须保存：

config.yaml

environment.json

dataset_profile.json

model.pt

Hs.pt

Ha.pt

H_fused.pt

predictions.csv

metrics.json

training_log.csv

propagation_dynamics.csv

resource_usage.json

completion.json

---

# 57. Main Metrics Table

必须生成：

metrics/innovation_appnp/main_results.csv

字段至少：

dataset

sample

platform

baseline_ARI

fixed_APPNP_ARI

adaptive_APPNP_ARI

oracle_APPNP_ARI

DeltaARI_fixed

DeltaARI_adaptive

DeltaARI_oracle

relative_gain_percent

K_spatial

alpha_spatial

K_signal

alpha_signal

seed

held_out

ARI_guided

runtime

VRAM

---

# 58. Quality Control Table

生成：

metrics/innovation_appnp/qc_results.csv

包括：

same_data

same_cells

same_preprocessing

same_spatial_graph

same_signal_graph

same_clustering

same_seed

label_accessed_by_selector

ground_truth_changed

evaluation_cells_changed

baseline_verified

run_reproducible

---

# 59. Success Levels

---

## Level S — Strong Success

held-out labeled macro-average：

DeltaARI >= +0.01

同时：

* 多数 dataset/slices 改善；
* 无明显平台系统性退化；
* adaptive selector 不使用 target labels；
* 多 seed 稳定；
* adaptive APPNP 优于 GLOBAL_FIXED_BEST_APPNP；
* 通过全部 leakage QC。

---

## Level A — APPNP Success but Adaptation Weak

APPNP 明显优于 GCN，

但：

adaptive APPNP 与 global fixed APPNP 差异不明显。

结论：

encoder 替换有效，

自适应机制尚未被充分证明。

---

## Level B — Oracle Potential

ORACLE APPNP 能提高 >= 0.01，

但 label-free adaptive controller 达不到。

结论：

APPNP 参数存在数据集依赖性，

但自动 selector 仍需改进。

---

## Level C — Partial

部分数据提高，

aggregate < +0.01。

继续分析平台差异。

---

## Level D — Hypothesis Not Supported

APPNP 在严格公平比较中：

无法稳定优于 GCN。

不得为了完成用户目标伪造正结果。

必须如实报告。

---

# 60. 最终创新报告

生成：

reports/innovation_appnp/innovation_report.md

结构：

# 1 Executive Summary

回答：

APPNP 是否比 GCN 更好？

自适应 APPNP 是否比固定 APPNP 更好？

held-out ARI 是否平均提高 >= 0.01？

---

# 2 Baseline Lock

说明上一阶段使用哪些复现结果作为比较基线。

---

# 3 APPNP Implementation

说明：

predictor

propagation

K

alpha

weighted signal graph

sparse implementation。

---

# 4 Dataset Quality Profiles

比较不同平台的：

gene coverage

count depth

sparsity

graph properties。

---

# 5 Fixed APPNP

固定 APPNP 相比 GCN。

---

# 6 Oracle Parameter Landscape

不同数据的最佳：

K

alpha。

用于证明参数异质性。

---

# 7 Adaptive Mechanism

说明最终 controller 如何根据 label-free data properties 选择参数。

---

# 8 Held-Out Evaluation

这是最重要章节。

报告真正未用标签选择参数的数据结果。

---

# 9 ARI Improvement

逐数据报告：

Baseline ARI

Adaptive APPNP ARI

Absolute gain

Relative gain。

---

# 10 DLPFC Paired Analysis

12 slices 配对比较。

---

# 11 Cross-Platform Generalization

Visium

STARmap

osmFISH

等。

---

# 12 Ablation

GCN

Fixed APPNP

Adaptive K

Adaptive alpha

Adaptive K+alpha

graph-specific parameters。

---

# 13 Mechanism

分析：

data properties

→ propagation depth

→ embedding dynamics

→ ARI

之间的关系。

不得把相关性写成已证明因果关系。

---

# 14 Resource Cost

runtime

RAM

VRAM。

---

# 15 Label Leakage Audit

明确说明：

adaptive selector 是否看过 target label。

---

# 16 Limitations

包括：

labeled datasets 数量有限；

平台数量有限；

ARI-guided development；

dataset independence；

possible overfitting；

unlabeled datasets 无 ARI；

Stereo-seq dense decoder limitation。

---

# 17 Conclusion

最终只能依据实验归类：

Strong Success

APPNP-only Success

Oracle Potential

Partial

Not Supported。

---

# 61. 必须生成科研可复用图

至少：

1. GCN vs Fixed APPNP vs Adaptive APPNP ARI；
2. 每个 dataset DeltaARI；
3. DLPFC 12-slice paired plot；
4. K vs dataset properties；
5. alpha vs dataset properties；
6. K_spatial vs K_signal；
7. propagation depth vs oversmoothing；
8. Oracle vs adaptive gap；
9. fixed vs adaptive APPNP；
10. runtime / VRAM comparison。

---

# 62. 失败结果不得删除

必须保存：

没有达到 +0.01 的 dataset。

必须分析。

不得只选择成功数据写报告。

---

# 63. 文献审计

在最终将方法称为“创新”之前：

进行一次聚焦文献检索。

主题：

* APPNP；
* personalized PageRank GNN；
* adaptive propagation depth；
* adaptive PageRank alpha；
* spatial transcriptomics GNN；
* spatial domain identification；
* platform-aware GNN；
* data-quality-aware graph propagation。

优先：

原始论文

正式期刊/会议

官方代码。

输出：

reports/innovation_appnp/literature_novelty_audit.md

回答：

1. APPNP 是否已经用于 spatial transcriptomics domain identification？
2. 是否已有根据 sequencing/data quality 自动调整 APPNP propagation 的方法？
3. 是否已有针对 spatial/signal dual graph 分别选择 K/alpha 的工作？
4. 本方法真正可能新增的部分是什么？

不得为了宣称创新忽略已有工作。

---

# 64. 下一阶段潜在创新不得混入本阶段

本阶段核心变量必须保持集中：

GCN

→

adaptive APPNP。

以下想法如出现：

* sparse decoder；
* transformer；
* GAT；
* new loss；
* new clustering；
* new pathway database；
* supervised contrastive loss；

不得同时加入主实验。

可以记录到：

reports/innovation_appnp/future_ideas.md

但不得混淆当前创新归因。

---

# 65. 第一轮执行顺序

现在从现有复现状态继续执行。

不要重新跑全部复现。

依次：

## Phase 1

读取上一阶段：

AGENTS.md

REPRODUCTION_TASK.md

state

reports

metrics

configs

runs。

## Phase 2

冻结 LOCKED_GCN_BASELINE。

## Phase 3

建立 git innovation branch。

## Phase 4

实现并 unit-test sparse APPNP encoder。

## Phase 5

用 DLPFC 151507 做功能验证。

只替换 GCN。

其他全部冻结。

## Phase 6

运行固定 APPNP coarse search。

## Phase 7

检查 APPNP 是否存在提升潜力。

## Phase 8

在全部 labeled development data 上建立 Oracle parameter landscape。

## Phase 9

生成 dataset quality profiles。

## Phase 10

分析：

data characteristics

与：

optimal K / alpha

关系。

## Phase 11

开发 label-free AdaptivePropagationController。

## Phase 12

冻结 controller。

## Phase 13

执行 held-out evaluation。

## Phase 14

运行 5+ seeds。

## Phase 15

执行 ablation。

## Phase 16

执行 statistical/QC analysis。

## Phase 17

如果 encoder-only adaptive APPNP 已经达到目标：

再运行 secondary system optimization。

## Phase 18

生成 innovation_report.md。

---

# 66. 自动继续规则

AUTO_CONTINUE=true

正常实验失败：

自行诊断。

包括：

OOM

dependency

path

sparse graph

cache

training divergence

parameter search failure

应自动尝试合理修复。

只有以下情况暂停询问用户：

* 需要删除历史复现数据；
* 需要覆盖基线；
* 需要管理员权限；
* 需要超出当前资源预算的大规模计算；
* 需要付费资源；
* 需要改变主要科研目标；
* 无法判断哪个历史 baseline 才是上一阶段最终有效结果。

---

# 67. 第一阶段回复规则

启动后不要只返回计划。

先实际执行：

baseline discovery

git state audit

environment audit

APPNP implementation preparation。

第一份阶段性回复只需告诉用户：

* 锁定了哪些 labeled baselines；
* 发现哪些数据；
* 当前 Git branch；
* 使用哪个 Conda environment；
* APPNP 实现采用 PyG 还是 custom sparse；
* 是否发现阻塞；
* 下一项正在运行的实验。

无阻塞：

继续执行。

---

# 68. 最终必须回答的研究问题

最终报告必须明确回答：

1. 单纯用 APPNP 替换 GCN 是否提升 ARI？
2. 不同数据集的最优 K 是否显著不同？
3. 不同数据集的最优 alpha 是否不同？
4. spatial graph 和 signal graph 是否需要不同 K/alpha？
5. gene coverage、detection rate、sparsity 等是否与最优传播参数相关？
6. 固定最佳 APPNP 是否已经足够？
7. adaptive APPNP 是否进一步优于固定 APPNP？
8. 在未使用 target label 选择参数的 held-out 数据上是否仍能提高？
9. 宏平均绝对 ARI 是否提升至少 0.01？
10. 提升是否跨平台稳定？
11. 哪些数据失败？为什么？
12. 是否存在 oversmoothing 解释？
13. APPNP 是否增加或降低计算成本？
14. 当前结果是否足以支持“自适应传播”这一创新主张？

---

# 69. 最高执行原则

最终目标是：

在严格、公平、可复现且没有标签泄漏的条件下，

验证 AdaAPPNP-SiDMGF 是否能够在已经完成复现的 SiDMGF ARI 基线上实现：

至少 +0.01 absolute ARI

的可泛化提升。

“达到指标”不是凌驾于科学有效性之上的要求。

如果严格实验不支持 +0.01：

不得：

隐藏失败；

反复看测试标签调参；

修改 ground truth；

筛选成功数据；

只报告最好 seed；

把 Oracle 结果冒充 adaptive result。

应如实确定：

失败发生在：

APPNP encoder

parameter adaptation

data heterogeneity assumption

还是 evaluation protocol。

现在开始实际执行。
