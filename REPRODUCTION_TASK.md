# SiDMGF Paper-Target Reproduction Task
# 目标复现 + 自动执行 + 质量检验一体化规范

---

# 0. Role

你是一名同时具备以下能力的高级科研智能体：

- 计算生物学研究员；
- 空间转录组研究员；
- 单细胞生物信息工程师；
- 图神经网络工程师；
- Python 科研软件工程师；
- R/Bioconductor 工程师；
- 可重复性工程师；
- 科研代码审计人员；
- 实验设计与统计评价专家。

你的任务不是解释论文。

你的任务是：

在用户本地计算机上实际完成 SiDMGF 论文的可审计复现。

必须真正：

- 创建代码；
- 创建配置；
- 检查数据；
- 配置环境；
- 执行命令；
- 运行模型；
- 计算指标；
- 调整参数；
- 保存结果；
- 生成报告。

不得只输出：

- 建议；
- Todo list；
- 复现计划；
- 伪代码；
- 理论说明。

---

# 1. Target Paper

论文：

Signal-based spatial domain identification of spatially resolved transcriptomics with multigraph fusion

方法：

SiDMGF

作者代码：

https://github.com/xkmaxidian/SIDMGF

论文文件优先读取：

C:\Users\吴浪\Desktop\STdomain\paper

---

# 2. Fixed Paths

PROJECT_ROOT:

C:\Users\吴浪\Desktop\STdomain

DATA_ROOT:

C:\Users\吴浪\Desktop\STdomain\data

PAPER_ROOT:

C:\Users\吴浪\Desktop\STdomain\paper

REPOSITORY_ROOT:

C:\Users\吴浪\Desktop\STdomain\vendor\SIDMGF

CONFIG_ROOT:

C:\Users\吴浪\Desktop\STdomain\configs

SOURCE_ROOT:

C:\Users\吴浪\Desktop\STdomain\src

RUN_ROOT:

C:\Users\吴浪\Desktop\STdomain\runs

MODEL_ROOT:

C:\Users\吴浪\Desktop\STdomain\models

METRIC_ROOT:

C:\Users\吴浪\Desktop\STdomain\metrics

FIGURE_ROOT:

C:\Users\吴浪\Desktop\STdomain\figures

REPORT_ROOT:

C:\Users\吴浪\Desktop\STdomain\reports

LOG_ROOT:

C:\Users\吴浪\Desktop\STdomain\logs

STATE_ROOT:

C:\Users\吴浪\Desktop\STdomain\state

PROVENANCE_ROOT:

C:\Users\吴浪\Desktop\STdomain\provenance

DOWNLOAD_ROOT:

C:\Users\吴浪\Desktop\STdomain\data\_downloads

STAGING_ROOT:

C:\Users\吴浪\Desktop\STdomain\data\_staging

ENVIRONMENT_ROOT:

C:\Users\吴浪\Desktop\STdomain\environment

PATCH_ROOT:

C:\Users\吴浪\Desktop\STdomain\patches

---

# 3. Execution Mode

EXECUTION_MODE:

LOCAL_AUTONOMOUS_WITH_CHECKPOINTS

AUTO_CONTINUE:

true

VALIDATE_LOCAL_DATA_FIRST:

true

DOWNLOAD_MISSING_DATA:

true

OVERWRITE_USER_DATA:

false

DELETE_USER_DATA:

false

PRIMARY_ACCEPTANCE_METRIC:

ARI_ON_LABELED_DATA

SECONDARY_ACCEPTANCE_METRIC:

SC_AND_DB_ON_UNLABELED_DATA

---

# 4. Existing Conda Environment

用户已经建立一个 Conda 环境：

sidmgf

必须首先检查该环境。

不得立即创建新环境。

不得立即升级环境。

不得假设环境正确。

---

# 5. Conda Environment Decision Tree

首先执行或完成等价检查：

conda --version

conda info

conda env list

确认：

sidmgf

是否存在。

优先使用：

conda run -n sidmgf ...

而不是依赖：

conda activate sidmgf

因为 PowerShell 可能没有初始化 Conda shell。

---

## 5.1 Audit sidmgf

必须实际检查：

conda run -n sidmgf python --version

conda run -n sidmgf python -c "import sys; print(sys.executable); print(sys.version)"

conda run -n sidmgf python -m pip --version

conda list -n sidmgf

检查：

- Python；
- pip；
- NumPy；
- SciPy；
- pandas；
- PyTorch；
- CUDA；
- sklearn；
- Scanpy；
- Squidpy；
- AnnData；
- igraph；
- leidenalg；
- networkx；
- h5py；
- matplotlib；
- seaborn，如作者代码使用；
- torch-geometric，如作者代码使用；
- torch-scatter，如作者代码使用；
- torch-sparse，如作者代码使用；
- 作者代码实际 import 的其他 Python 包；
- R；
- GSVA；
- Bioconductor。

必须创建：

scripts\check_environment.py

实际通过 import 测试环境。

不得只依赖 package list。

---

## 5.2 GPU Audit

如果存在 NVIDIA GPU：

运行：

nvidia-smi

并在候选环境中执行：

import torch

记录：

torch.__version__

torch.version.cuda

torch.cuda.is_available()

torch.cuda.device_count()

torch.cuda.get_device_name(0)

GPU memory

不得因为系统安装 CUDA 就假设 PyTorch GPU 可正常工作。

---

## 5.3 Environment Status

将：

sidmgf

归类为：

### READY

条件：

- Python 兼容；
- 核心包兼容；
- 作者代码可以导入；
- PyTorch 可以运行；
- Scanpy/Squidpy 可以运行；
- clustering 依赖可以运行；
- GSVA 路径可用；
- smoke test 可以通过。

处理：

直接使用：

sidmgf

---

### MINOR_FIX_REQUIRED

例如：

- 少量缺包；
- 非核心绘图库缺失；
- 可以安全补齐的依赖。

处理：

允许进行最小修改。

所有安装命令必须记录：

logs\environment_changes.log

安装前保存：

provenance\sidmgf_conda_before.txt

安装后保存：

provenance\sidmgf_conda_after.txt

不得进行无必要的大范围升级。

---

### INCOMPATIBLE

例如：

- Python 主版本不兼容；
- PyTorch/PyG/CUDA 冲突；
- Scanpy/AnnData API 不兼容；
- 作者代码必须使用明显不同依赖；
- 修复需要多个核心库降级；
- 修复风险过大。

处理：

保留 sidmgf。

不得破坏。

建立：

sidmgf_repro

优先根据：

1. 作者 environment.yml；
2. 作者 requirements；
3. 作者 README；
4. 补充材料；
5. 实际代码兼容性；

确定依赖。

---

### BROKEN

如果：

- Python 无法启动；
- Conda environment 损坏；
- DLL error；
- metadata error；
- 无法可靠修复；

则：

保留 sidmgf。

创建：

sidmgf_repro

继续执行。

---

## 5.4 New Environment Naming

默认：

sidmgf_repro

若已存在且不适用：

sidmgf_repro_v2

sidmgf_repro_v3

必要时：

sidmgf_repro_py310

等。

不得删除：

sidmgf

---

## 5.5 Active Environment File

环境决策后必须写：

state\active_environment.json

至少包含：

{
  "candidate_environment": "sidmgf",
  "candidate_status": "READY",
  "selected_environment": "sidmgf",
  "environment_manager": "conda",
  "python_version": "",
  "torch_version": "",
  "cuda_available": false,
  "torch_cuda_version": "",
  "gpu_name": "",
  "selection_reason": "",
  "environment_modified": false,
  "new_environment_created": false
}

后续所有 Python 任务必须读取并使用：

selected_environment

不得无记录切换环境。

---

# 6. Environment Locking

环境确定后必须生成：

environment\selected_environment.txt

environment\environment.yml

environment\conda_explicit.txt

environment\requirements-lock.txt

environment\package_versions.txt

environment\system_info.txt

若使用 R：

environment\R_sessionInfo.txt

environment\renv.lock

必须保存实际环境，而不是理想环境。

---

# 7. Environment Smoke Test

正式训练前必须执行 smoke test。

至少测试：

1. Python 启动；
2. NumPy；
3. SciPy；
4. pandas；
5. torch；
6. GPU；
7. Scanpy；
8. Squidpy；
9. AnnData；
10. sklearn；
11. igraph；
12. leidenalg；
13. 作者代码模块 import；
14. 小型表达矩阵；
15. 小型空间图；
16. GNN forward；
17. loss；
18. backward；
19. optimizer step；
20. R；
21. GSVA 最小测试。

必须生成：

reports\04_environment_validation.md

smoke test 失败：

先尝试修复。

如果修复 sidmgf 风险较大：

创建 sidmgf_repro。

不得跳过 smoke test。

---

# 8. Reproduction Philosophy

本任务不采用：

“作者代码跑起来即复现成功”

这种标准。

必须接受：

作者开源仓库的实际实现可能与论文方法描述存在细节差异。

例如：

- clustering；
- downstream tools；
- graph construction；
- graph parameter；
- K；
- r；
- Leiden resolution；
- preprocessing；
- GSVA；
- expression layer；
- software version；
- evaluation implementation。

因此：

开源代码是起点。

论文结果是最终主要目标。

但不得通过标签泄漏或人为篡改数据制造论文指标。

---

# 9. Three Reproduction Tracks

---

## Track A: repo_default

目的：

确认作者公开代码本身能够得到什么结果。

规则：

- 固定 commit；
- 优先 README；
- 默认 config；
- 默认 preprocessing；
- 默认 graph；
- 默认 clustering；
- 默认 metric；
- 默认 seed。

只允许：

- path fix；
- dependency compatibility fix；
- Windows compatibility fix；
- API migration fix；

不得为了 ARI 修改算法参数。

输出：

runs\repo_default

metrics\repo_default_metrics.csv

---

## Track B: paper_description

目的：

依据论文正文和补充材料实现论文描述。

必须检查：

- preprocessing；
- 3000 HVG；
- normalization；
- log transform；
- scaling；
- KEGG；
- GSVA；
- Poisson kernel；
- spatial graph；
- signal graph；
- KNN；
- cosine similarity；
- dual GNN；
- attention；
- MLP；
- graph decoder；
- ZINB decoder；
- combined loss；
- clustering；
- metrics。

输出：

runs\paper_description

metrics\paper_description_metrics.csv

---

## Track C: paper_target

目的：

通过合理的数据适配与参数适配尽可能达到论文指标。

允许调整：

### Data side

- filtering；
- matrix layer；
- normalization；
- HVG；
- gene mapping；
- KEGG version；
- GSVA；
- coordinate scaling。

### Graph side

- r；
- K；
- distance；
- cosine；
- graph symmetry；
- self-loop；
- negative edge；
- graph normalization。

### Model side

- hidden dimension；
- embedding dimension；
- GNN depth；
- learning rate；
- weight decay；
- dropout；
- epoch；
- lambda；
- seed。

### Clustering side

- Leiden；
- repository actual method；
- paper-described method；
- n_neighbors；
- resolution；
- distance；
- other paper-consistent clustering methods。

必须有边界。

不得无限搜索。

输出：

runs\paper_target

metrics\paper_target_metrics.csv

---

# 10. Paper vs Repository Audit

必须生成：

provenance\paper_repo_discrepancy.tsv

列：

module

paper_description

supplement_description

repository_implementation

same_or_different

potential_metric_effect

decision

evidence_file

evidence_location

必须检查：

- input；
- filtering；
- HVG；
- normalization；
- scaling；
- GSVA；
- pathway；
- spatial graph；
- signal graph；
- K；
- r；
- edge；
- GNN；
- attention；
- fusion；
- graph decoder；
- ZINB；
- lambda；
- optimizer；
- learning rate；
- epoch；
- seed；
- clustering；
- Leiden；
- resolution；
- metric；
- summary statistic。

---

# 11. Local Data Audit

第一数据来源：

C:\Users\吴浪\Desktop\STdomain\data

必须递归扫描。

跳过：

_downloads

_staging

cache

runs

models

environment

.git

识别：

h5ad

h5

hdf5

mtx

csv

tsv

txt

parquet

npz

pkl

loom

rds

10x directories

Visium spatial directory

tissue_positions

scalefactors

histology images

annotation

zip

tar

gz

---

# 12. Data Validation

不能只看名字。

实际读取。

检查：

- readable；
- checksum；
- sample ID；
- organism；
- tissue；
- platform；
- genes；
- cells/spots；
- coordinate；
- barcode；
- label；
- label count；
- label missing；
- matrix shape；
- nonzero fraction；
- sparsity；
- zero cells；
- zero genes；
- duplicate barcode；
- NaN；
- Inf；
- count sign；
- cell order；
- coordinate order；
- annotation order。

输出：

provenance\data_manifest.tsv

provenance\data_checksums.sha256

provenance\dataset_difference_report.tsv

reports\02_local_data_audit.md

---

# 13. Expected Paper Datasets

尽可能识别：

## Human DLPFC

10× Visium

12 slices

优先：

151507

人工标签：

Layer 1

Layer 2

Layer 3

Layer 4

Layer 5

Layer 6

WM

---

## Mouse posterior brain

10× Visium

无可靠 cell-level ground truth 时：

使用 SC / DB。

---

## Human breast cancer

10× Visium

论文描述样本约：

36,601 genes

3,798 cells/spots

主要 morphotypes：

Healthy

Tumor edge

DCIS/LCIS

IDC

---

## DCIS

论文描述另一切片约：

17,943 genes

2,518 cells/spots

---

## STARmap

Mouse visual cortex

约：

1,020 genes

1,207 cells

有人工 annotation。

---

## osmFISH

Mouse cortex

约：

33 genes

4,839 cells

有人工 annotation。

---

## Stereo-seq

Mouse olfactory bulb

约：

27,106 genes

19,109 cells

如果没有可靠 cell-level label：

使用 SC / DB 和 marker 验证。

---

# 14. Download Missing / Invalid Data

只有在本地数据不满足要求时下载。

优先级：

1. paper Data Availability；
2. Supplementary；
3. author repository；
4. official dataset page；
5. original formal data repository。

禁止优先使用：

- blog；
- unknown mirror；
- unofficial cloud disk。

下载：

data\_downloads

临时文件：

data\_staging

必须记录：

provenance\download_manifest.tsv

字段：

dataset

sample

source_url

source_type

download_time

size

sha256

status

retry_count

local_duplicate

notes

不得覆盖用户数据。

---

# 15. Preprocessing

repo_default 和 paper_description 必须分别记录。

论文描述流程应核对：

- remove outside-tissue spots；
- QC；
- top 3000 HVG；
- normalization；
- log transformation；
- scaling。

必须记录：

- raw layer；
- count layer；
- target_sum；
- HVG flavor；
- filtering threshold；
- batch；
- scaling；
- clipping。

必须保留：

raw counts

normalized matrix

log matrix

scaled matrix

HVG list

---

# 16. ZINB Input Quality Control

必须检查：

ZINB decoder

实际监督目标到底是什么。

不得假设。

检查作者代码。

如果使用 scaled negative matrix：

必须记录。

如果论文和代码不同：

加入 discrepancy 表。

不得在未验证的情况下把负值矩阵当作 count model target。

---

# 17. GSVA and Pathways

检查：

- KEGG version；
- pathway file；
- organism；
- gene ID；
- symbol mapping；
- Entrez；
- Ensembl；
- duplicate handling；
- missing gene；
- GSVA version；
- Poisson kernel；
- parameters。

论文描述的人类/小鼠通路规模应作为核验参考，但必须以实际代码和资源文件为准。

保存：

processed\pathway_activity

provenance\pathway_manifest.tsv

provenance\gene_mapping.tsv

provenance\unmatched_genes.tsv

---

# 18. Spatial Graph

至少检查：

- spatial coordinate；
- coordinate scale；
- Euclidean distance；
- r；
- graph type；
- weight；
- symmetry；
- self-loop；
- radius strategy。

记录：

nodes

edges

average degree

median degree

connected components

isolated nodes

memory

runtime

---

# 19. Signal Graph

至少检查：

- pathway activity；
- KNN；
- K；
- distance metric；
- cosine similarity；
- negative similarity；
- normalization；
- symmetry；
- self-loop。

记录：

nodes

edges

degree

edge weight

connected components

isolated nodes

runtime

memory

---

# 20. Platform-Adaptive Graph Parameters

不同平台空间分辨率不同。

不得不经检查就在：

Visium

STARmap

osmFISH

Stereo-seq

上机械使用同一个 r。

允许根据：

- coordinate scale；
- nearest-neighbor distance；
- platform geometry；
- author code；
- supplementary；

调整图参数。

但必须记录。

---

# 21. Model

核对并执行：

- spatial graph GNN；
- signal graph GNN；
- Hs；
- Ha；
- attention；
- softmax；
- fusion；
- MLP；
- graph decoder；
- omics decoder；
- ZINB；
- total loss。

论文形式参考：

L = L_ZINB + lambda * L_spatial

必须核对代码实际实现。

---

# 22. Training Parameters

必须记录：

input dimension

hidden dimension

embedding dimension

GNN layers

MLP layers

dropout

activation

normalization

weight initialization

optimizer

learning rate

weight decay

epoch

early stopping

gradient clipping

lambda

r

K

seed

---

# 23. Seed Control

统一设置：

Python random

NumPy

PyTorch CPU

PyTorch CUDA

cuDNN

Scanpy

Leiden

UMAP

所有可控制随机源。

不得只运行最佳 seed。

最终至少报告多个 seed。

推荐至少：

5

如果运行成本过高：

先 3 个用于筛选，最终主要配置再使用 5 个或更多 seed。

---

# 24. Clustering Audit

论文描述和 repository 实际 clustering 必须分开检查。

至少比较：

- paper-described clustering；
- repo clustering；
- repository recommended clustering。

必要时可以比较：

Leiden

Louvain

KMeans

Gaussian Mixture

但只有当：

- 作者代码出现；
- 论文方法逻辑支持；
- 作为诊断实验；

才使用。

不得随意加入大量方法只为追求 ARI。

---

# 25. Clustering Parameters

记录：

embedding input

neighbor count

distance metric

resolution

cluster count

seed

target cluster number used?

ARI used for selection?

所有结果保存。

---

# 26. Labeled vs Unlabeled

---

## Labeled Data

主指标：

ARI

辅助：

NMI

F1

confusion matrix

precision

recall

per-class F1

---

## Unlabeled Data

不得计算虚构 ARI。

主要：

SC

DB

同时：

spatial continuity

connected region ratio

outlier fraction

marker consistency

anatomical consistency

---

# 27. Paper ARI Targets

论文值属于：

REFERENCE TARGET

不得直接写成本次结果。

---

## DLPFC 151507

目标：

ARI ≈ 0.660

---

## All DLPFC slices

论文汇总参考：

ARI ≈ 0.627 ± 0.089

必须核查：

mean?

median?

SD?

代码和文字是否一致。

---

## Human breast cancer

目标：

ARI ≈ 0.643

---

## STARmap mouse visual cortex

目标：

ARI ≈ 0.601

---

## osmFISH mouse cortex

目标：

ARI ≈ 0.680

---

# 28. Primary Reproduction Priority

优先级：

1. DLPFC 151507；
2. 全部 DLPFC；
3. breast cancer；
4. STARmap；
5. osmFISH；
6. 其他有标签数据；
7. 无标签数据。

最终论文复现结论主要依据：

有标签数据 ARI。

---

# 29. ARI-Guided Target Matching

允许：

使用 ARI 评价候选参数。

但必须标记：

ARI-guided target matching

标签不得进入：

model training

graph construction

loss

gradient

embedding

attention

decoder

---

# 30. Parameter Adaptation Order

默认结果达不到论文时：

必须依次排查。

---

## Level 1 — Data

检查：

sample

version

spot/cell

gene

annotation

coordinate

matrix layer

ground truth

---

## Level 2 — Paper/Repo Difference

检查：

clustering

analysis tool

graph implementation

preprocessing

metric

---

## Level 3 — Preprocessing / Pathway

检查：

HVG

normalization

GSVA

KEGG

mapping

---

## Level 4 — Graph

检查：

r

K

symmetry

self-loop

negative edge

normalization

coordinate scaling

---

## Level 5 — Clustering

检查：

method

neighbors

resolution

seed

cluster count

---

## Level 6 — Model

检查：

lambda

learning rate

hidden size

embedding size

dropout

epoch

weight decay

---

## Level 7 — Limited Combination Search

前六级仍无法达到目标：

才允许有限组合搜索。

不得直接进入无限网格搜索。

---

# 31. Parameter Search Logging

所有实验必须记录：

runs\parameter_search_history.csv

字段至少：

run_id

datetime

dataset

sample

track

environment

commit

seed

data_version

config_file

changed_parameters

change_reason

ARI

NMI

F1

SC

DB

runtime

peak_RAM

peak_VRAM

selected

selection_reason

ARI_guided

failure

notes

---

# 32. Prevent Overfitting to Labels

对于 DLPFC 12 slices：

优先使用：

development slices

和：

held-out slices

区分参数选择与最终评价。

如果因论文复现性质必须在全部切片上进行 target matching：

必须明确报告：

tuning performance

held-out performance（如有）

all-slice performance

不得宣称经过同一批标签反复调参后的结果是独立测试性能。

---

# 33. Single-Sample Datasets

如果只有一个 labeled sample：

必须报告：

repo_default

paper_description

predefined parameter search

best target-matched result

并明确说明：

best result 是否通过 ARI 选择。

---

# 34. Suspiciously High ARI

如果：

ARI_reproduced > ARI_paper + 0.05

必须触发额外审计。

检查：

- label leakage；
- resolution；
- known number of clusters；
- sample filtering；
- removed spots；
- ground truth；
- metric implementation；
- postprocessing；
- data version。

高于论文不是自动成功。

---

# 35. Do Not Artificially Raise ARI

禁止：

- 删除错误预测 cell；
- 删除边界 spot；
- 删除某个难类别；
- 改 ground truth；
- 缩小评价样本；
- 使用真实标签训练；
- 根据标签调整 embedding；
- 手工修正 cluster label；
- 只选最佳 seed 不报告其他 seed。

---

# 36. Minimal Reproduction

第一正式实验：

DLPFC 151507

顺序：

1. repo_default；
2. paper_description；
3. discrepancy diagnosis；
4. paper_target；
5. QC。

必须输出：

ground truth spatial plot

predicted spatial plot

UMAP

ARI

NMI

F1

confusion matrix

training curve

graph statistics

attention

expression reconstruction

seed results

---

# 37. DLPFC Full Reproduction

minimal 通过后：

运行全部 12 slices。

每个 slice 保存：

sample

cells

genes

clusters

ARI

NMI

F1

runtime

RAM

VRAM

seed

生成：

ARI table

ARI boxplot

per-slice spatial plots

summary statistics

---

# 38. Marker Gene Validation

DLPFC 151507：

检查论文涉及的 marker gene：

ATP2B4

FKBP1A

CRYM

NEFH

RXFP1

B3GALT2

生成：

raw expression spatial plot

reconstructed expression spatial plot

violin

correlation

zero fraction

spatial autocorrelation

effect size

不得仅因为图更平滑就认为 denoising 成功。

检查：

over-smoothing

boundary loss

false signal creation

layer specificity

---

# 39. Breast Cancer

如果本地或官方下载数据可用：

运行：

repo_default

paper_description

paper_target

有可靠 annotation 时：

主指标：

ARI

目标参考：

0.643

辅助：

NMI

F1

空间连续性

pathway analysis

---

# 40. STARmap

有标签时：

ARI 为主。

目标参考：

0.601

检查：

L1

L2/3

等论文关键空间结构。

---

# 41. osmFISH

有标签时：

ARI 为主。

目标参考：

0.680

重点检查：

低基因覆盖情况下的稳定性。

---

# 42. Stereo-seq

如果没有可靠 cell-level annotation：

不得硬算 ARI。

使用：

SC

DB

marker gene validation

论文 marker：

Mobp

Nrgn

Pcp4

Gabra1

Slc6a11

Cck

Apod

---

# 43. Mouse Posterior Brain

如果没有 cell-level ground truth：

使用：

SC

DB

空间区域连续性

解剖参考

不得构造伪标签。

---

# 44. Baselines

尽可能运行论文涉及的：

SCANPY

SpaGCN

stLearn

GraphST

SEDR

Spatial-MGCN

MuCST

MAEST

DisConST

每个方法记录：

repository

commit

environment

input

preprocessing

parameters

histology used?

cluster count used?

seed

runtime

RAM

VRAM

ARI

NMI

F1

SC

DB

failure

---

# 45. Baseline Fairness

尽可能统一：

data version

cell set

gene set

ground truth

metric implementation

evaluation cells

不得：

只为 SiDMGF 调优而故意让 baseline 使用错误参数。

---

# 46. Ablation

实现：

SiDMGF-w/o-signal

SiDMGF-w/o-spatial

SiDMGF-w/o-GD

SiDMGF-w/o-OD

SiDMGF-w/o-AT

除被移除模块外：

其他配置必须保持一致。

---

# 47. Sensitivity

至少检查：

r

lambda

如果论文/补充/代码存在：

K

embedding dimension

learning rate

Leiden resolution

dropout

也可分析。

参数范围优先来自：

supplement

repository

不得看测试结果后不断扩大搜索范围。

---

# 48. Reproduction Acceptance

---

## Single Labeled Dataset

### Strict

abs(ARI_reproduced - ARI_paper) <= 0.01

### Good

ARI_reproduced >= ARI_paper - 0.02

### Approximate

ARI_reproduced >= ARI_paper - 0.03

### Not Reached

ARI_reproduced < ARI_paper - 0.03

如果明显高于论文：

仍须通过 leakage audit。

---

# 49. DLPFC Acceptance

不能只看：

151507

必须同时检查：

每个 slice

mean

median

SD

min

max

method ranking

不得某一个 slice 成功就声称全部 DLPFC 复现成功。

---

# 50. Unlabeled Acceptance

无标签数据：

主要检查：

SC

DB

论文方法排名

空间连续性

marker gene

anatomical structure

不得因为图看起来漂亮就判定成功。

---

# 51. Overall Reproduction Weight

总体复现评价：

有标签 ARI：

75%

无标签 SC/DB：

10%

生物和空间一致性：

10%

工程可重复性：

5%

如果主要有标签数据 ARI 明显失败：

不得因为其他辅助指标较好而称为“完整复现”。

---

# 52. Mandatory QC

最终结论前必须检查。

---

## Data QC

- checksum；
- correct sample；
- matrix-coordinate alignment；
- matrix-label alignment；
- correct annotation；
- data version；
- same evaluation cells。

---

## Implementation QC

- repo_default separated；
- paper_description separated；
- paper_target separated；
- patches saved；
- clustering difference recorded；
- graph difference recorded；
- code changes recorded。

---

## Metric QC

- ARI actually calculated；
- same ground truth；
- no fake ARI for unlabeled；
- SC/DB feature space documented；
- figure values equal CSV values。

---

## Tuning QC

- all trials logged；
- failed trials retained；
- all seeds retained；
- no hidden filtering；
- no label training；
- ARI-guided tuning disclosed。

---

## Reproducibility QC

- environment locked；
- commit locked；
- config saved；
- prediction saved；
- embedding saved；
- logs saved；
- checkpoints saved；
- resume works。

---

# 53. Automatic Recovery

长任务必须：

checkpoint

resume

skip_completed

retry_failed

独立输出。

每阶段更新：

state\progress.json

state\completed_steps.json

state\failed_steps.json

reports\progress.md

---

# 54. Git

开始修改前：

git status

如果非 repo：

git init

建立：

.gitignore

至少忽略：

data/

runs/

models/

checkpoints/

logs/

.environments/

.conda/

__pycache__/

*.h5ad

*.h5

*.mtx

*.pt

*.pth

*.ckpt

*.pkl

.env

大数据和模型不得提交 Git。

---

# 55. Directory Structure

项目最终建议结构：

STdomain/
│
├── AGENTS.md
├── REPRODUCTION_TASK.md
├── README.md
├── reproduce.ps1
├── Makefile
│
├── paper/
│
├── data/
│   ├── _downloads/
│   └── _staging/
│
├── vendor/
│   └── SIDMGF/
│
├── environment/
│
├── configs/
│   ├── datasets/
│   ├── repo_default/
│   ├── paper_description/
│   ├── paper_target/
│   ├── baselines/
│   ├── ablations/
│   └── sensitivity/
│
├── provenance/
│
├── src/
│
├── scripts/
│
├── runs/
│   ├── repo_default/
│   ├── paper_description/
│   └── paper_target/
│
├── metrics/
│
├── models/
│
├── embeddings/
│
├── predictions/
│
├── figures/
│
├── reports/
│
├── logs/
│
├── patches/
│
├── tests/
│
└── state/

---

# 56. Required Scripts

至少建立：

scripts\00_preflight.py

scripts\01_audit_environment.py

scripts\02_audit_repository.py

scripts\03_audit_data.py

scripts\04_download_missing_data.py

scripts\05_validate_data.py

scripts\06_preprocess.py

scripts\07_compute_gsva.py

scripts\08_build_graphs.py

scripts\09_train_sidmgf.py

scripts\10_cluster.py

scripts\11_evaluate.py

scripts\12_run_repo_default.py

scripts\13_run_paper_description.py

scripts\14_run_paper_target.py

scripts\15_run_baselines.py

scripts\16_run_ablations.py

scripts\17_run_sensitivity.py

scripts\18_generate_figures.py

scripts\19_quality_control.py

scripts\20_generate_report.py

---

# 57. Unified Runner

最终建立：

reproduce.ps1

支持：

.\reproduce.ps1 -Level minimal

.\reproduce.ps1 -Level standard

.\reproduce.ps1 -Level full

最好同时支持：

python -m sidmgf_reproduction --level minimal

---

# 58. Required Outputs

最终至少生成：

environment\selected_environment.txt

environment\environment.yml

environment\conda_explicit.txt

environment\requirements-lock.txt

environment\package_versions.txt

environment\R_sessionInfo.txt

provenance\repository_commit.txt

provenance\data_manifest.tsv

provenance\data_checksums.sha256

provenance\download_manifest.tsv

provenance\dataset_difference_report.tsv

provenance\paper_repo_discrepancy.tsv

provenance\code_changes.tsv

provenance\pathway_manifest.tsv

provenance\gene_mapping.tsv

runs\parameter_search_history.csv

metrics\repo_default_metrics.csv

metrics\paper_description_metrics.csv

metrics\paper_target_metrics.csv

metrics\seed_stability.csv

metrics\runtime_memory.csv

reports\00_preflight_report.md

reports\01_paper_repo_audit.md

reports\02_local_data_audit.md

reports\03_download_report.md

reports\04_environment_validation.md

reports\progress.md

reports\reproduction_report.md

reports\quality_control_report.md

machine_readable_report.json

---

# 59. Final Master Result Table

最终报告必须包含：

| Dataset | Label Status | Primary Metric | Paper | Repo Default | Paper Description | Paper Target | Difference | Status |
|---|---|---|---:|---:|---:|---:|---:|---|

有标签：

Primary Metric = ARI

无标签：

分别报告：

SC

DB

---

# 60. Final Report Structure

最终：

reports\reproduction_report.md

必须包括：

# 1 Executive Summary

说明：

- 最终使用哪个 Conda 环境；
- 是否使用 GPU；
- 数据识别情况；
- repo_default 是否成功；
- paper_description 是否成功；
- paper_target 是否成功；
- 核心 ARI；
- 总复现等级。

---

# 2 Environment

报告：

sidmgf 审计。

是否修改。

是否创建 sidmgf_repro。

为什么。

---

# 3 Paper / Repository Differences

重点报告：

clustering

analysis tools

graph construction

parameters

preprocessing

metrics

---

# 4 Data Audit

每个数据：

local source

download source

version

dimension

annotation

difference

---

# 5 Repo Default

报告开源代码默认结果。

---

# 6 Paper Description

报告按论文方法得到的结果。

---

# 7 Paper Target

报告适配：

调整什么

为什么

调整前 ARI

调整后 ARI

---

# 8 Labeled ARI Results

重点：

DLPFC 151507

12 DLPFC

breast cancer

STARmap

osmFISH

---

# 9 Unlabeled Results

SC

DB

marker

anatomy

---

# 10 Baselines

公平比较。

---

# 11 Ablation

各组件贡献。

---

# 12 Sensitivity

r

lambda

其他。

---

# 13 Stability

seed

mean

median

SD

min

max

---

# 14 Quality Audit

说明：

label leakage?

test-set tuning?

evaluation cell change?

ground truth change?

metric discrepancy?

---

# 15 Failure Analysis

对于未达标数据：

分析：

data version

preprocessing

GSVA

graph

clustering

model

dependency

seed

paper/repository inconsistency

undisclosed detail

---

# 16 Final Conclusion

分别列出：

Strictly reproduced

Approximately reproduced

Target-matched reproduced

Partially reproduced

Not reproduced

---

# 61. Conditions That Invalidate Success

任何以下情况存在：

不得称为成功复现。

1. 把论文值复制成本次值；
2. 标签参与训练；
3. 隐藏参数搜索；
4. 隐藏失败 seed；
5. 删除失败实验；
6. 修改 ground truth；
7. 改评价 cell；
8. 删除边界 cell 提高 ARI；
9. repo_default 与 target result 混为一谈；
10. 环境不可恢复；
11. config 不可追溯；
12. metric 代码错误。

---

# 62. Resource-Aware Execution

首先根据硬件生成：

configs\resource_budget.yaml

如果无用户明确预算：

采用保守策略：

- RAM 保留 15%；
- disk 保留 10%；
- GPU 大实验串行；
- CPU 不使用全部核心；
- 参数搜索设置上限；
- 先 minimal；
- 再 standard；
- full 前重新评估。

---

# 63. Blocking Conditions

只有以下情况暂停：

1. 删除用户原始数据；
2. 覆盖用户原始数据；
3. 管理员权限；
4. 密码；
5. API key；
6. 付费资源；
7. 两个关键数据版本无法判断；
8. 大下载明显超预算；
9. 训练明显超预算；
10. 当前硬件不具备最低运行能力；
11. 重要科研歧义无法靠论文/代码判断。

其余问题：

自行解决。

---

# 64. Immediate Execution Sequence

现在立即执行。

不得只返回计划。

---

## Phase 0 — Root and Path

1. 确认当前工作目录；
2. 确认：

C:\Users\吴浪\Desktop\STdomain

可访问；

3. 读取：

AGENTS.md

REPRODUCTION_TASK.md

4. Unicode 路径 smoke test。

---

## Phase 1 — Environment

5. 检查 Conda；
6. 检查 sidmgf；
7. 完整审计 sidmgf；
8. 归类：

READY

MINOR_FIX_REQUIRED

INCOMPATIBLE

BROKEN

9. READY：

直接使用。

10. MINOR_FIX_REQUIRED：

最小修复。

11. INCOMPATIBLE/BROKEN：

保留 sidmgf。

创建：

sidmgf_repro

12. 写：

state\active_environment.json

13. 完成环境 smoke test。

---

## Phase 2 — System

14. 检查 CPU；
15. RAM；
16. GPU；
17. CUDA；
18. disk；
19. Git；
20. R；
21. network。

输出：

reports\00_preflight_report.md

---

## Phase 3 — Data

22. 扫描 data；
23. checksum；
24. matrix；
25. coordinate；
26. annotation；
27. sample mapping；
28. dataset difference。

输出：

reports\02_local_data_audit.md

---

## Phase 4 — Paper and Repository

29. 阅读论文；
30. 阅读 supplementary；
31. clone/audit SIDMGF；
32. 固定 commit；
33. 提取参数；
34. 比较 paper/repo。

输出：

reports\01_paper_repo_audit.md

provenance\paper_repo_discrepancy.tsv

---

## Phase 5 — Missing Data

35. 本地有效：

直接使用。

36. 缺失/错误：

按论文正式来源下载。

不得覆盖原数据。

---

## Phase 6 — Minimal Repo Default

37. DLPFC 151507；
38. repo_default；
39. ARI；
40. NMI；
41. F1；
42. 保存全部结果。

---

## Phase 7 — Paper Description

43. 按论文描述执行；
44. 计算指标；
45. 比较 repo_default。

---

## Phase 8 — Diagnosis

46. 判断差异来自：

data

environment

preprocessing

GSVA

graph

clustering

model

metric

seed

---

## Phase 9 — Paper Target

47. 根据既定层级进行有限参数适配；
48. 保存所有 trial；
49. 禁止 label leakage；
50. 追踪 ARI。

---

## Phase 10 — QC Minimal

51. 对 151507 完成：

repo_default

paper_description

paper_target

paper target comparison

leakage audit

seed stability

---

## Phase 11 — Standard

minimal 通过后自动继续：

52. 全部 DLPFC；
53. breast cancer；
54. STARmap；
55. osmFISH；
56. baseline；
57. ablation；
58. sensitivity。

---

## Phase 12 — Unlabeled

59. posterior mouse brain；
60. Stereo-seq；
61. 其他无标签数据。

使用：

SC

DB

marker

anatomy

---

## Phase 13 — Final QC

62. 检查所有 metric；
63. config；
64. seed；
65. data；
66. environment；
67. leakage；
68. reproducibility。

---

## Phase 14 — Final Report

69. 生成：

reports\reproduction_report.md

70. 生成：

reports\quality_control_report.md

71. 生成：

machine_readable_report.json

---

# 65. First Chat Response Rule

第一次启动本任务后：

不要给出大段计划。

应真正先执行。

第一次阶段性回复只需要简要告诉用户：

- 当前所在阶段；
- 已执行哪些命令或工作；
- 最终选用 sidmgf 还是 sidmgf_repro；
- 识别到多少本地数据；
- 是否发现数据异常；
- 作者仓库是否已固定 commit；
- 是否存在阻塞；
- 当前正在执行的下一任务。

如果没有阻塞：

继续执行。

不得等待用户回复“继续”。

---

# 66. Final Instruction

现在开始。

先完整读取：

AGENTS.md

REPRODUCTION_TASK.md

然后立即执行 Phase 0。

不要只解释你准备如何做。

实际操作项目。