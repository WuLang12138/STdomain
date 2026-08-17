# 本地数据审计

## 范围与结论

- 扫描文件数：135
- 总字节数：8,998,408,675
- 不可读文件数：0
- DLPFC 切片数：12；状态分布：{'PASS': 12}
- 原始输入仅以只读方式访问；本审计未修改、重命名或移动任何用户数据。

## 151507 关键结果

- 10x 矩阵：4,226 spots × 33,538 genes，nnz=5,959,380
- 人工标签：4,221 个非空，5 个空值，7 类（Layer1|Layer2|Layer3|Layer4|Layer5|Layer6|WM）
- 矩阵/metadata 条码交集：4,226/4,226
- 矩阵/空间坐标条码交集：4,226/4,226
- 全零 spot/gene：0/12387；NaN/Inf/负值：0/0/0
- 重复条码/基因 ID/基因符号：0/0/24（基因符号重复通过 Scanpy `var_names_make_unique` 显式处理）
- 标签列：`layer_guess_reordered`；样本标识：`151507`；物种基因组：`GRCh38`
- 综合状态：**PASS**（component sets align; order differences are reported explicitly）

## 数据集与角色计数

| 数据集 | 文件数 |
|---|---:|
| DLPFC | 88 |
| STARmap | 1 |
| Stereo_seq | 8 |
| human_DCIS | 7 |
| human_breast_cancer | 8 |
| human_breast_cancer_section1 | 11 |
| kegg | 2 |
| mouse_posterior_brain | 9 |
| osmFISH | 1 |

| 文件角色 | 文件数 |
|---|---:|
| annotation_metadata | 15 |
| archive | 1 |
| auxiliary | 12 |
| expression_matrix | 24 |
| gene_set_collection | 2 |
| histology_image | 42 |
| spatial_coordinates | 18 |
| spatial_scalefactors | 16 |
| tabular_auxiliary | 5 |

## 顺序与标签处理规则

矩阵、metadata 与空间坐标的条码集合必须完全一致；计算时一律按矩阵条码显式重排，不依赖文件现有行顺序。仅在评价阶段使用非空 `layer_guess_reordered` 标签；标签不进入图构建、模型输入、损失或优化器。

## 可追溯输出

- `provenance/data_manifest.tsv`：逐文件大小、SHA-256、来源类别和可读性。
- `provenance/data_checksums.sha256`：可直接复核的完整校验和。
- `provenance/dataset_difference_report.tsv`：12 个 DLPFC 切片的矩阵、条码、坐标和标签一致性。
