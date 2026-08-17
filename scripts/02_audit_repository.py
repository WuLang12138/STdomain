"""Verify the reconstructed fixed-commit vendor tree against recorded hashes."""
from __future__ import annotations
import hashlib, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; VENDOR=ROOT/"vendor"/"SIDMGF"
def main()->None:
    note=(ROOT/"provenance"/"repository_commit.txt").read_text(encoding="utf-8")
    if "fixed_commit=b418d3e9fd494120b5a5acdc06c40411b9162fb2" not in note: raise RuntimeError("fixed commit record missing")
    audit=(ROOT/"reports"/"01_paper_repo_audit.md").read_text(encoding="utf-8")
    vendor=[]
    for rel, expected in re.findall(r"\| ([^|]+) \| [^|]+ \| `([0-9A-F]{64})` \|",audit):
        vendor.append((rel.strip(),expected.lower()))
    changed=[]
    for rel, expected in vendor:
        p=VENDOR/rel; h=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"
        if h!=expected:changed.append(rel)
    if len(vendor)<9:raise RuntimeError(f"repository hash table incomplete: {len(vendor)}")
    if changed:raise RuntimeError(f"vendor files changed: {changed}")
    print({"commit":"b418d3e9fd494120b5a5acdc06c40411b9162fb2","files_verified":len(vendor),"modified":False})
if __name__=="__main__": main()
