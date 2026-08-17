"""Build and audit the two DLPFC 151507 graph inputs."""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from sidmgf_repro.data import graph_stats,load_dlpfc_151507,preprocess,spatial_graph,signal_graph,compute_ssgsea
def main()->None:
    a=preprocess(load_dlpfc_151507(),log1p=False);activity=compute_ssgsea(a,ROOT/"processed"/"pathway_activity"/"repo_default"/"151507.csv")
    out={"spatial":graph_stats(spatial_graph(np.asarray(a.obsm['spatial']),300)),"signal":graph_stats(signal_graph(activity,15))}
    p=ROOT/"processed"/"graph_validation_151507.json";p.write_text(json.dumps(out,indent=2),encoding="utf-8");print(out)
if __name__=="__main__":main()
