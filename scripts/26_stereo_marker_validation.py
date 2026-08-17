"""Validate paper-listed Stereo-seq markers on the full raw gene matrix."""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from sidmgf_repro.runtime import patch_threadpoolctl
patch_threadpoolctl()
import scanpy as sc
from sidmgf_repro.data import spatial_graph
from sidmgf_repro.evaluation import morans_i

def main()->None:
    source=ROOT/"data"/"Stereo_seq"/"mouse_olfactory_bulb_raw_19109.h5ad"
    adata=sc.read_h5ad(source);adata.var_names_make_unique();coords=np.asarray(adata.obsm["spatial"],dtype=float)
    pred=pd.read_csv(ROOT/"runs"/"resource_aware"/"Stereo_seq"/"predictions.tsv",sep="\t",dtype=str).set_index("barcode").loc[adata.obs_names,"prediction"].to_numpy()
    graph=spatial_graph(coords,100.37304938295432)
    markers=["Mobp","Nrgn","Pcp4","Gabra1","Slc6a11","Cck","Apod"]
    fig,axes=plt.subplots(2,4,figsize=(16,8),squeeze=False);rows=[]
    for axis,marker in zip(axes.flat,markers):
        present=marker in adata.var_names
        row={"marker":marker,"present_in_raw_matrix":present}
        if present:
            idx=int(adata.var_names.get_loc(marker)); values=adata.X[:,idx].toarray().ravel() if sp.issparse(adata.X) else np.asarray(adata.X[:,idx]).ravel()
            levels=np.unique(pred);means={level:float(values[pred==level].mean()) for level in levels};best=max(means,key=means.get);others=values[pred!=best]
            row.update({"nonzero_cells":int((values>0).sum()),"zero_fraction":float((values==0).mean()),"maximum":float(values.max()),"morans_i":morans_i(values,graph),"highest_mean_cluster":best,"highest_cluster_mean":means[best],"other_clusters_mean":float(others.mean()),"mean_difference":means[best]-float(others.mean())})
            pts=axis.scatter(coords[:,0],-coords[:,1],c=values,s=2,cmap="viridis",linewidths=0);fig.colorbar(pts,ax=axis,fraction=.04)
        rows.append(row);axis.set_title(marker);axis.axis("off");axis.set_aspect("equal")
    axes.flat[-1].axis("off");fig.tight_layout();out=ROOT/"figures"/"resource_aware"/"Stereo_seq"/"markers_raw_full_matrix.png";out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=220,bbox_inches="tight");plt.close(fig)
    pd.DataFrame(rows).to_csv(ROOT/"runs"/"resource_aware"/"Stereo_seq"/"marker_validation.tsv",sep="\t",index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=="__main__":main()
