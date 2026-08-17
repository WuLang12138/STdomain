"""Recluster the saved 151507 embeddings under their fixed track definitions."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from sidmgf_repro.experiment import run_paper_target
def main()->None:
    print(run_paper_target())
if __name__=="__main__":main()
