"""Verify all expected figure families and write an index."""
from __future__ import annotations
import pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main()->None:
    files=sorted((ROOT/"figures").rglob("*.png")); rows=[{"relative_path":p.relative_to(ROOT).as_posix(),"bytes":p.stat().st_size} for p in files]
    pd.DataFrame(rows).to_csv(ROOT/"figures"/"figure_index.tsv",sep="\t",index=False)
    if len(files)<20 or any(x["bytes"]==0 for x in rows):raise RuntimeError("figure generation incomplete")
    print({"figures":len(files)})
if __name__=="__main__":main()
