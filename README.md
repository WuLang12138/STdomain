# SiDMGF 自动化复现

本项目已完成 DLPFC 151507 三轨、12 个 DLPFC 切片、breast、STARmap、osmFISH、无标签数据、baseline、ablation、sensitivity 和独立质量控制。

核心结果与科学边界见 [复现报告](reports/reproduction_report.md)，逐项检查见 [质量控制报告](reports/quality_control_report.md)。统一复跑：

```powershell
.\reproduce.ps1 -Level full
```

`data/` 是只读原始输入。repo_default 和 paper_target 中凡使用 ARI/真实类别数的结果均明确标为 ARI-guided，不应解读为盲测性能。
