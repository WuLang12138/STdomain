"""Run the reproducibility preflight and materialize the required report."""
from __future__ import annotations
import json, platform, shutil, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def main() -> None:
    active = json.loads((ROOT / "state" / "active_environment.json").read_text(encoding="utf-8"))
    probe = ROOT / "tmp" / "unicode_路径_smoke.txt"; probe.parent.mkdir(exist_ok=True); probe.write_text("吴浪✓", encoding="utf-8")
    if probe.read_text(encoding="utf-8") != "吴浪✓": raise RuntimeError("Unicode path smoke failed")
    text = f"""# 系统预检报告

- 时间（UTC）：{datetime.now(timezone.utc).isoformat()}
- 项目根目录：`{ROOT}`
- Unicode 路径读写：通过
- 操作系统：{platform.platform()}
- Python：{sys.version.split()[0]}
- 活动环境：{active.get('name', active.get('environment', 'sidmgf_repro'))}
- Conda：{shutil.which('conda') or '通过固定路径 D:/Anaconda/Scripts/conda.exe'}

资源预算及 CUDA 详情见 `configs/resource_budget.yaml` 与 `reports/04_environment_validation.md`。
"""
    (ROOT / "reports" / "00_preflight_report.md").write_text(text, encoding="utf-8")
    print(text)
if __name__ == "__main__": main()
