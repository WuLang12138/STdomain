"""Record the download decision without modifying original inputs."""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main()->None:
    manifest=ROOT/"provenance"/"download_manifest.tsv"
    required=["DLPFC","human_breast_cancer_section1","STARmap","osmFISH","mouse_posterior_brain","human_DCIS","Stereo_seq"]
    missing=[x for x in required if not (ROOT/"data"/x).exists()]
    report=f"# 下载审计报告\n\n- 时间：{datetime.now(timezone.utc).isoformat()}\n- 需要下载：{'是' if missing else '否'}\n- 缺失：{', '.join(missing) if missing else '无'}\n- 原始数据未修改。\n- 明细：`provenance/download_manifest.tsv`。\n"
    (ROOT/"reports"/"03_download_report.md").write_text(report,encoding="utf-8")
    if missing: raise RuntimeError(f"missing datasets: {missing}")
    print(report)
if __name__=="__main__": main()
