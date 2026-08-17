# osmFISH 高 ARI 额外审计

触发条件：repo_default ARI 0.7772 > 论文 0.680 + 0.05。

- 评价集：原始 5328 cells；按预定义规则删除 `Region=Excluded` 的 489 cells，得到论文所述 4839 cells、11 个解剖域。
- checkpoint 原始 KMeans ARI：0.7256；20-neighbor refinement 后：0.7772；refinement 增量：+0.0516。
- 仓库默认使用真实类别数 K=11，并以逐 epoch ARI 选择 embedding；标签未进入 loss/gradient，但该结果不是盲测。
- paper_description loss-only ARI：0.3561。
- 预定义 paper_target ARI：0.6807，与论文差 +0.0007；该值仍是 ARI-guided 后验选择。
- osmFISH 只有 33 genes，默认 min_size=10 时没有可用 KEGG 集；本复现预先将该数据的 min_size 调为 2，得到 23 个 mouse KEGG pathways，并单独披露。

结论：高于论文的 repo_default 值主要不能解释为独立泛化优势，因为 known-K 与 epoch-wise ARI 共同参与选择；不据此宣称严格优于论文。
