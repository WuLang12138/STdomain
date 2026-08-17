# 环境验证报告

## 决策

- 原始候选环境：`sidmgf`
- 审计分类：`INCOMPATIBLE`
- 实际环境：`sidmgf_repro`
- 原环境是否修改：否
- 项目环境：`D:\Anaconda\envs\sidmgf_repro`

原环境缺少 Squidpy 与 Bioconductor GSVA，并存在 Windows 原生线程库和临时目录兼容问题。为保护用户已有环境，复制出独立项目环境后补齐依赖；所有变动记录在 `logs/environment_changes.log`。

## 功能验证

- Python 3.10.20：通过
- PyTorch 2.11.0+cu128：通过
- CUDA 与 NVIDIA GeForce RTX 5070：通过
- Scanpy 1.10.3、AnnData 0.10.9：通过
- Squidpy：独立进程导入通过
- sklearn、igraph、leidenalg：通过
- R 与 Bioconductor GSVA 2.0.7：Poisson 小型功能测试通过
- Unicode 根路径读写：通过

## 已知约束

- Windows 下 Scanpy/Squidpy 与 sklearn 的本地线程库需在入口处应用项目线程隔离；运行器已经自动配置。
- R 使用项目内 `tmp/r_temp`，避免系统临时目录导致 `R_TempDir` 失败。
- Stereo-seq 的 19,109 个细胞会使作者稠密结构解码器产生多个 19,109×19,109 张量；全量 SiDMGF 超出保守 12-GB GPU 预算，改用全量可扩展替代评估并单独披露。

完整锁定文件位于 `environment/`，活动环境机器可读记录位于 `state/active_environment.json`。
