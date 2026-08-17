"""Reproduce and verify the DLPFC 151507 preprocessing contract."""
from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from sidmgf_repro.data import load_dlpfc_151507,preprocess
def main()->None:
    rows=[]
    for name,log1p in (("repo_default",False),("paper_description",True)):
        a=preprocess(load_dlpfc_151507(),log1p=log1p); rows.append({"track":name,"spots":a.n_obs,"genes":a.n_vars,"log1p":log1p,"zero_cells":int((a.layers['counts'].sum(axis=1)==0).sum())})
    out=ROOT/"processed"/"preprocessing_validation.json";out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(rows,indent=2),encoding="utf-8");print(rows)
if __name__=="__main__":main()
