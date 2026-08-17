"""Validate mandatory data-audit artifacts and all recorded read checks."""
from __future__ import annotations
import pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main()->None:
    frame=pd.read_csv(ROOT/"provenance"/"data_manifest.tsv",sep="\t")
    if len(frame)<100 or not frame["readable"].astype(str).str.lower().eq("true").all(): raise RuntimeError("data audit is incomplete")
    print({"files":len(frame),"bytes":int(frame["bytes"].sum()),"all_readable":True})
if __name__=="__main__": main()
