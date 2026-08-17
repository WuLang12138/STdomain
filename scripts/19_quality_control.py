"""Independent file-based QC over every completed reproduction phase."""
from __future__ import annotations
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageStat
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from sidmgf_repro.evaluation import map_clusters
from sklearn.metrics import f1_score

def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def main()->None:
    checks=[]; recalculated=[]
    def record(category:str,name:str,ok:bool,details:str)->None:
        checks.append({"category":category,"check":name,"status":"PASS" if ok else "FAIL","details":details})

    manifest=pd.read_csv(ROOT/"provenance"/"data_manifest.tsv",sep="\t")
    sums=[x for x in (ROOT/"provenance"/"data_checksums.sha256").read_text(encoding="utf-8").splitlines() if x.strip()]
    record("data","manifest and checksums complete",len(manifest)==135 and len(sums)==135,f"manifest={len(manifest)} checksums={len(sums)}")
    record("data","all audited files readable",manifest["readable"].astype(str).str.lower().eq("true").all(),f"failed={(~manifest['readable'].astype(str).str.lower().eq('true')).sum()}")
    critical=manifest[manifest["role"].isin(["expression_matrix","annotation_metadata","spatial_coordinates"])]
    changed=[]
    for row in critical.itertuples(index=False):
        p=ROOT/str(row.relative_path)
        if not p.exists() or sha256(p)!=str(row.sha256):changed.append(str(row.relative_path))
    record("data","critical original inputs unchanged",not changed,"changed="+("none" if not changed else ",".join(changed)))
    record("provenance","pathway manifest present",len(pd.read_csv(ROOT/"provenance"/"pathway_manifest.tsv",sep="\t"))==2,"human and mouse GMT")
    mapping=pd.read_csv(ROOT/"provenance"/"gene_mapping.tsv",sep="\t")
    record("provenance","gene mapping covers analyzed datasets",len(mapping)>=18 and (mapping["usable_pathway_count"]>0).all(),f"rows={len(mapping)} min_usable={mapping['usable_pathway_count'].min()}")

    # Exact independent recalculation from saved predictions for all labeled outputs.
    for track in ("repo_default","paper_description","paper_target"):
        reported=pd.read_csv(ROOT/"metrics"/f"{track}_metrics.csv").iloc[0]
        pred=pd.read_csv(ROOT/"predictions"/track/"151507_predictions.tsv",sep="\t",dtype=str)
        truth=pred["ground_truth"].to_numpy(); labels=pred["prediction_primary"].to_numpy()
        ari=adjusted_rand_score(truth,labels); nmi=normalized_mutual_info_score(truth,labels); mapped,_=map_clusters(truth,labels); f1=f1_score(truth,mapped,average="macro")
        for key,value in (("ARI",ari),("NMI",nmi),("F1_macro_hungarian",f1)):
            delta=abs(value-float(reported[key]));record("metric",f"151507 {track} {key}",delta<1e-8,f"delta={delta:.3g}")
        recalculated.append({"dataset":"DLPFC","sample":"151507","track":track,"ARI":ari,"NMI":nmi,"F1":f1})
        archive=np.load(ROOT/"embeddings"/track/"151507.npz")
        record("array",f"151507 {track} finite arrays",archive["embedding"].shape==(4221,64) and np.isfinite(archive["embedding"]).all() and np.isfinite(archive["mean"]).all(),f"embedding={archive['embedding'].shape} mean={archive['mean'].shape}")

    dlpfc=pd.read_csv(ROOT/"metrics"/"dlpfc_all_slices_metrics.csv")
    record("scope","all 12 DLPFC slices",len(dlpfc)==12 and dlpfc["sample"].nunique()==12,f"rows={len(dlpfc)}")
    for row in dlpfc.itertuples(index=False):
        if str(row.sample)=="151507":continue
        run=ROOT/"runs"/"repo_default"/"DLPFC_all"/str(row.sample)/f"repo_default_DLPFC_{row.sample}_seed42"
        pred=pd.read_csv(run/"predictions.tsv",sep="\t",dtype=str); ari=adjusted_rand_score(pred["ground_truth"],pred["prediction"])
        delta=abs(ari-float(row.ARI));record("metric",f"DLPFC {row.sample} ARI",delta<1e-8,f"delta={delta:.3g}")
        recalculated.append({"dataset":"DLPFC","sample":row.sample,"track":"repo_default","ARI":ari})

    standard=pd.read_csv(ROOT/"metrics"/"standard_labeled_metrics.csv")
    record("scope","three labeled datasets x three tracks",len(standard)==9 and standard["dataset"].nunique()==3,f"rows={len(standard)}")
    for row in standard.itertuples(index=False):
        pred_path=ROOT/"runs"/str(row.track)/str(row.dataset)/(f"{row.track}_{row.dataset}_seed42" if row.track!="paper_target" else f"paper_target_{row.dataset}_bounded")/"predictions.tsv"
        pred=pd.read_csv(pred_path,sep="\t",dtype=str); ari=adjusted_rand_score(pred["ground_truth"],pred["prediction"])
        delta=abs(ari-float(row.ARI));record("metric",f"{row.dataset} {row.track} ARI",delta<1e-8,f"delta={delta:.3g}")
        recalculated.append({"dataset":row.dataset,"sample":row.sample,"track":row.track,"ARI":ari})

    history_path=ROOT/"runs"/"parameter_search_history.csv"
    with history_path.open(encoding="utf-8",newline="") as f: raw=list(csv.reader(f))
    widths={len(x) for x in raw}
    history=pd.read_csv(history_path)
    record("search","parameter history rectangular",widths=={25},f"widths={sorted(widths)} rows={len(raw)-1}")
    record("search","failures retained",history["failure"].notna().sum()>=4,f"failures={history['failure'].notna().sum()}")
    target_trials=sum(len(pd.read_csv(p)) for p in (ROOT/"runs"/"paper_target").rglob("parameter_trials.csv"))
    record("search","bounded candidates retained",target_trials>=293,f"candidate rows={target_trials}")
    record("diagnostics","ablation suite",len(pd.read_csv(ROOT/"metrics"/"ablation_metrics.csv"))==5,"five component ablations; full model stored in repo_default_metrics.csv")
    record("diagnostics","sensitivity suite",len(pd.read_csv(ROOT/"metrics"/"sensitivity_metrics.csv"))>=6,"default + five changes")
    record("diagnostics","baseline audit",len(pd.read_csv(ROOT/"metrics"/"baseline_availability.csv"))>=7,"availability and runnable baselines recorded")
    seed_frame=pd.read_csv(ROOT/"metrics"/"seed_stability.csv")
    record("stability","five seeds per primary track",(seed_frame.groupby("track")["seed"].nunique()==5).all(),seed_frame.groupby("track")["seed"].apply(list).__str__())
    high=json.loads((ROOT/"reports"/"05_suspicious_high_ari_audit.json").read_text(encoding="utf-8"))
    high_raw=float(high["repo_raw"]["ARI"]); high_refined=float(high["repo_after_20_neighbor_refinement"]["ARI"]); high_target=float(high["paper_target_predeclared_ARI"])
    record("leakage","osmFISH suspicious-high audit",high_refined>high_target and high_raw<high_refined,f"raw={high_raw:.4f} refined={high_refined:.4f}")
    repo=pd.read_csv(ROOT/"metrics"/"repo_default_metrics.csv").iloc[0]; paper=pd.read_csv(ROOT/"metrics"/"paper_description_metrics.csv").iloc[0]
    record("leakage","151507 label use disclosed",bool(repo["ARI_guided"]) and not bool(paper["ARI_guided"]),"repo ARI-guided; paper-description loss-only")
    paper_hist=pd.read_csv(ROOT/"runs"/"paper_description"/"151507"/"paper_description_151507_seed42"/"training_history.csv")
    record("leakage","paper-description history has no training ARI",paper_hist["ari"].isna().all(),f"non-null={paper_hist['ari'].notna().sum()}")

    unlabeled=ROOT/"metrics"/"unlabeled_metrics.csv"
    if unlabeled.exists():
        u=pd.read_csv(unlabeled); record("scope","unlabeled datasets covered",u["dataset"].nunique()==3 and u["ARI"].isna().all(),f"rows={len(u)} datasets={u['dataset'].nunique()}")
        record("leakage","no pseudo ARI for unlabeled",u[["ARI","NMI","F1"]].isna().all().all(),"all external label metrics empty")
        stereo=u[u["dataset"]=="Stereo_seq"].iloc[0]; record("resource","Stereo full-data proxy disclosed",stereo["track"]=="resource_aware_scalable_proxy",str(stereo["track"]))
        marker=pd.read_csv(ROOT/"runs"/"resource_aware"/"Stereo_seq"/"marker_validation.tsv",sep="\t")
        record("biology","Stereo paper markers validated",len(marker)==7 and marker["present_in_raw_matrix"].all() and np.isfinite(marker["morans_i"]).all(),f"present={int(marker['present_in_raw_matrix'].sum())}/7")
    else: record("scope","unlabeled datasets covered",False,"metrics/unlabeled_metrics.csv missing")

    figures=list((ROOT/"figures").rglob("*.png")); bad=[]
    for p in figures:
        try:
            with Image.open(p) as im:
                if im.width<300 or im.height<250 or ImageStat.Stat(im.convert("L")).var[0]<=1:bad.append(str(p))
        except Exception:bad.append(str(p))
    record("figure","rendered figures nonblank",len(figures)>=40 and not bad,f"figures={len(figures)} bad={len(bad)}")
    required=[
        "README.md","environment/environment.yml","environment/conda_explicit.txt","environment/requirements-lock.txt","environment/package_versions.txt","environment/R_sessionInfo.txt","environment/selected_environment.txt",
        "provenance/repository_commit.txt","provenance/data_manifest.tsv","provenance/data_checksums.sha256","provenance/download_manifest.tsv","provenance/dataset_difference_report.tsv","provenance/paper_repo_discrepancy.tsv","provenance/code_changes.tsv","provenance/pathway_manifest.tsv","provenance/gene_mapping.tsv",
        "metrics/repo_default_metrics.csv","metrics/paper_description_metrics.csv","metrics/paper_target_metrics.csv","metrics/seed_stability.csv","metrics/runtime_memory.csv","reports/00_preflight_report.md","reports/01_paper_repo_audit.md","reports/02_local_data_audit.md","reports/03_download_report.md","reports/04_environment_validation.md","state/active_environment.json",
    ]+[f"scripts/{i:02d}_{name}" for i,name in enumerate(["preflight.py","audit_environment.py","audit_repository.py","audit_data.py","download_missing_data.py","validate_data.py","preprocess.py","compute_gsva.py","build_graphs.py","train_sidmgf.py","cluster.py","evaluate.py","run_repo_default.py","run_paper_description.py","run_paper_target.py","run_baselines.py","run_ablations.py","run_sensitivity.py","generate_figures.py","quality_control.py","generate_report.py"])]
    missing=[x for x in required if not (ROOT/x).exists()];record("deliverable","mandatory output and scripts",not missing,"missing="+("none" if not missing else ",".join(missing)))

    frame=pd.DataFrame(checks);(ROOT/"reports").mkdir(exist_ok=True);frame.to_csv(ROOT/"reports"/"quality_control_checks.tsv",sep="\t",index=False);pd.DataFrame(recalculated).to_csv(ROOT/"reports"/"independent_metric_recalculation.tsv",sep="\t",index=False)
    failed=frame[frame.status=="FAIL"]; passed=len(frame)-len(failed)
    lines=["# SiDMGF 复现质量控制报告","",f"结论：**{'通过' if failed.empty else '未通过'}**。共 {len(frame)} 项检查，{passed} 项通过，{len(failed)} 项失败。","","## 独立检查范围","","- 原始关键数据重新计算 SHA-256。","- 151507 三轨、12 个 DLPFC 切片和 9 个标准数据轨结果从落盘预测独立重算 ARI。","- 检查标签泄漏披露、失败历史、全部候选、无标签空 ARI、图像非空、通路和基因映射来源。","","## 失败项","",*( ["无。"] if failed.empty else [f"- `{r.category}/{r.check}`：{r.details}" for r in failed.itertuples(index=False)]),"","逐项证据见 `reports/quality_control_checks.tsv`；指标重算见 `reports/independent_metric_recalculation.tsv`。"]
    (ROOT/"reports"/"quality_control_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"checks":len(frame),"passed":passed,"failed":len(failed)},ensure_ascii=False))
    if not failed.empty:raise SystemExit(1)
if __name__=="__main__":main()
