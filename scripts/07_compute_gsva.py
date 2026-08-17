"""Validate cached pathway activities and their metadata."""
from __future__ import annotations
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main()->None:
    metas=list((ROOT/"processed"/"pathway_activity").rglob("*.meta.json"))
    invalid=[]
    for p in metas:
        obj=json.loads(p.read_text(encoding="utf-8")); invalid += [str(p)] if int(obj.get("pathways",0))<1 else []
    if not metas or invalid: raise RuntimeError(f"pathway cache validation failed: {invalid}")
    print({"validated_caches":len(metas),"invalid":invalid})
if __name__=="__main__":main()
