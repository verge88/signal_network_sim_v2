"""Paired feature/source ablation of the final RF + report recurrence detector."""
import argparse
import json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from diameter_training_v1 import (
    TrainingConfig, DataPipeline, CascadeCompromiseDetector, MS_FEATURES,
    calibrate_cascade_across_domains, combine_cascade_scores,
    select_supervised_threshold, evaluate_model,
)
from diameter_report_recurrence import report_recurrence, PROFILE_COLUMNS

D = DataPipeline
CU = set(D.CU_FEATURES) | {"integrity_fail_rate", "dev_integrity_fail_rate_vs_zone"}
ZONE = set(D.ZONE_FEATURES)
HISTORY = set(D.TEMPORAL_FEATURES + D.Z_FEATURES) | {
    "dev_integrity_fail_rate_vs_zone", "dev_var_total_vs_zone"}
COUNTS = set(D.REPORTED_COUNTS) | {
    "z_obs_total_messages", "z_obs_s6a_count", "var_obs_total_messages",
    "autocorr_obs_total_messages", "dev_total_messages_vs_zone",
    "dev_s6a_count_vs_zone", "dev_gx_count_vs_zone", "dev_var_total_vs_zone"}
PROFILE = set(D.S6A_RATIO_FEATURES + D.GX_RATIO_FEATURES) | {
    "obs_s6a_dominance_ratio", "obs_s6a_top2_ratio", "obs_s6a_gini",
    "z_obs_s6a_dominance_ratio", "z_obs_ratio_s6a_ulr", "z_obs_ratio_s6a_idr",
    "var_obs_s6a_dominance_ratio"}
MS_CLOSED = set(MS_FEATURES) | set(D.Z_FEATURES)
REPORT = set(D.REPORTED_COUNTS + D.REPORTED_STATS + D.S6A_RATIO_FEATURES +
             D.GX_RATIO_FEATURES + D.Z_FEATURES + D.TEMPORAL_FEATURES + D.ZONE_FEATURES)

def variants():
    # Factorial: CU diagnostics in RF (delivery still needed by recurrence),
    # zone context, RF history, and recurrence independently switched.
    result = []
    for c,z,h,r in product((1,0), repeat=4):
        drop = (set() if c else CU) | (set() if z else ZONE) | (set() if h else HISTORY)
        name = "full" if (c,z,h,r)==(1,1,1,1) else f"cu{c}_zone{z}_hist{h}_rec{r}"
        result.append((name, drop, bool(r)))
    result += [
        ("no_counts", COUNTS, True),
        ("no_profiles_rf", PROFILE, True),
        ("no_profiles_all", PROFILE, False),
        ("legacy_ms", set(MS_FEATURES), True),
        ("ms_closed", MS_CLOSED, True),
        ("ms_closed_no_rec", MS_CLOSED, False),
        ("role_only", REPORT | CU, False),
    ]
    return result

def run(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    base = 100000 + args.rep * 10000
    paths = [str(Path(args.data)/f"sim-{base+i*1000}.csv.gz") for i in range(5)]
    cfg = TrainingConfig(seed=20000+args.rep*1000, data_path=paths[0],
                         validation_path=paths[1], stack_path=paths[2],
                         test_path=paths[3], additional_test_paths=(paths[4],))
    pipe = DataPipeline(cfg)
    train, val, stack, test = pipe.load_and_prepare()
    Xt, yt = pipe.get_features_labels(train, fit=True)
    Xv, yv = pipe.get_features_labels(val)
    Xs, ys = pipe.get_features_labels(stack)
    Xe, ye = pipe.get_features_labels(test)
    cv = val.attack_type.eq("node_compromise").to_numpy().astype(int)
    cs = stack.attack_type.eq("node_compromise").to_numpy().astype(int)
    av, ast, ae = [report_recurrence(d) for d in (val, stack, test)]
    attack = test.attack_type.to_numpy()
    cols = pipe.feature_cols
    assert len(cols)==56 and len(ye)==172800, (len(cols),len(ye))
    assert set(cols) == (CU | ZONE | HISTORY | REPORT | {"node_type_enc"})
    assert set(PROFILE_COLUMNS) <= set(cols)
    assert not any(c.startswith("gt_") for c in cols)
    cache = {}; rows=[]; attacks=[]; manifests={}
    def emit(name, score, threshold, info, kept, rec, policy):
        a = evaluate_model(name, score, ye, attack, threshold=threshold)
        row = {k:a[k] for k in ("auc_roc","auc_pr","f1","fpr","tp","fp","fn","tn")}
        row.update(rep=args.rep, variant=name, policy=policy,
                   recall=a["tp"]/(a["tp"]+a["fn"]),
                   precision=a["tp"]/max(1,a["tp"]+a["fp"]),
                   compromise_recall=a["per_attack"]["node_compromise"][2]/100,
                   features=len(kept))
        rows.append(row)
        for k,(hit,total,pct) in a["per_attack"].items():
            attacks.append(dict(rep=args.rep,variant=name,policy=policy,attack=k,
                                tp=int(hit),total=int(total),recall=pct/100))
        manifests[name] = dict(columns=kept, recurrence=rec, calibration=info, policy=policy)
    def safe_cut(p,y,budget):
        cut=select_supervised_threshold(p,y,budget)[0]
        if (p[y==0]>=cut).mean()>budget:
            cut=float(np.nextafter(np.max(p),np.inf))
        return cut
    full_cuts=None
    for name,drop,rec in variants():
        kept = [c for c in cols if c not in drop]
        assert not set(kept)&drop
        if name=="role_only": assert kept==["node_type_enc"], kept
        key=tuple(kept)
        if key not in cache:
            idx=[cols.index(c) for c in kept]
            rf=CascadeCompromiseDetector(cfg,cfg.seed).stage1_rf
            rf.fit(Xt[:,idx],yt)
            cache[key]=tuple(rf.predict_proba(X[:,idx])[:,1] for X in (Xv,Xs,Xe))
        pv,ps,pe=cache[key]
        if rec:
            info=calibrate_cascade_across_domains(
                [("validation",pv,av,yv,cv),("stack",ps,ast,ys,cs)],
                cfg,cfg.recurrence_calibration_budget)
            cuts=info["thresholds"]
            if any(m["benign_fpr"]>cfg.recurrence_calibration_budget+1e-9 for m in info["per_simulation"].values()):
                # Conservative fallback for degenerate/tied scores in reduced RFs.
                assert name!="full", info
                cut=max(safe_cut(p,y,cfg.compromise_general_fpr_budget) for p,y in ((pv,yv),(ps,ys)))
                rs=[]
                for p,r,y in ((pv,av,yv),(ps,ast,ys)):
                    benign=y==0; base=p>=cut
                    remaining=max(0,int(np.floor(cfg.recurrence_calibration_budget*benign.sum()))-int((base&benign).sum()))
                    q=np.sort(r[benign&~base])
                    rc=float(np.nextafter(q[-remaining],np.inf)) if 0<remaining<len(q) else (1.0000000000000002 if remaining==0 or len(q)==0 else 1e-12)
                    rs.append(rc)
                cuts=[cut,max(rs)]
                info={"thresholds":cuts,"fallback":"conservative_ties","per_simulation":{n:{"benign_fpr":float((combine_cascade_scores(p,r,*cuts)[y==0]>=1).mean())} for n,p,r,y in (("validation",pv,av,yv),("stack",ps,ast,ys))}}
            score=combine_cascade_scores(pe,ae,*cuts)
            if name=="full": full_cuts=cuts
        else:
            # Give the remaining branch the same TOTAL budget, not the smaller
            # branch allocation. Fit only on training, calibrate on both days.
            budget=cfg.recurrence_calibration_budget
            cuts=[safe_cut(p,y,budget) for p,y in ((pv,yv),(ps,ys))]
            cut=max(cuts)
            info={"thresholds":[cut], "calibration_fpr_budget":budget,
                  "per_simulation":{n:{"benign_fpr":float((p[y==0]>=cut).mean())}
                    for n,p,y in (("validation",pv,yv),("stack",ps,ys))}}
            score=pe/max(cut,1e-12)
        for m in info["per_simulation"].values():
            assert m["benign_fpr"] <= cfg.recurrence_calibration_budget + 1e-9, (name,info)
        emit(name,score,1.,info,kept,rec,"refit")
    # Exact frozen removal of recurrence from full reference: same RF and cutoff.
    pv,ps,pe=cache[tuple(cols)]
    emit("no_rec_frozen",pe/max(full_cuts[0],1e-12),1.,
         {"thresholds":[full_cuts[0]],"source":"full"},cols,False,"frozen")
    emit("zero_control",np.zeros(len(ye)),1.,{},[],False,"fixed")
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(attacks).to_csv(out/"attacks.csv",index=False)
    (out/"manifest.json").write_text(json.dumps(manifests,indent=2))
    print("ABLATION COMPLETE", len(rows), flush=True)

def aggregate(args):
    src=Path(args.data); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    metrics=pd.concat([pd.read_csv(p) for p in sorted(src.rglob("metrics.csv"))])
    attacks=pd.concat([pd.read_csv(p) for p in sorted(src.rglob("attacks.csv"))])
    names=[v[0] for v in variants()]+["no_rec_frozen","zero_control"]
    assert set(metrics.variant)==set(names)
    assert len(metrics)==len(names)*args.rep
    assert metrics.groupby("variant").rep.nunique().eq(args.rep).all()
    assert not metrics.duplicated(["variant","rep"]).any()
    assert (metrics.tp+metrics.fn).eq(7340).all()
    assert (metrics.tn+metrics.fp).eq(165460).all()
    metrics.to_csv(out/"paired_metrics.csv",index=False)
    attacks.to_csv(out/"paired_attacks.csv",index=False)
    fields=["recall","compromise_recall","f1","fpr","precision","auc_roc","auc_pr"]
    summary=metrics.groupby("variant")[fields].agg(["mean","std"]).reindex(names)
    summary.to_csv(out/"summary.csv")
    attacks.groupby(["variant","attack"]).recall.agg(["mean","std"]).to_csv(out/"attack_summary.csv")
    rng=np.random.default_rng(42); contrasts=[]
    for f in fields:
        w=metrics.pivot(index="rep",columns="variant",values=f)
        idx=rng.integers(0,len(w),size=(10000,len(w)))
        for n in names[1:]:
            delta=(w["full"]-w[n]).to_numpy()
            ci=np.quantile(delta[idx].mean(axis=1),[.025,.975])
            p=1. if np.all(delta==0) else float(wilcoxon(delta).pvalue)
            contrasts.append(dict(metric=f,variant=n,delta=delta.mean(),
                                  ci_low=ci[0],ci_high=ci[1],p=p))
    d=pd.DataFrame(contrasts)
    for f,g in d.groupby("metric"):
        order=g.p.sort_values().index; m=len(order)
        d.loc[order,"p_holm"]=np.minimum(1,np.maximum.accumulate(
            d.loc[order,"p"].to_numpy()*np.arange(m,0,-1)))
    d.to_csv(out/"paired_contrasts.csv",index=False)
    # Main effects (averaged within repetition across paired factorial cells).
    fact=metrics[metrics.variant.isin(names[:16])].copy()
    fact["bits"]=fact.variant.map(lambda n:"1111" if n=="full" else
                                   "".join(x[-1] for x in n.split("_")))
    effect=[]
    for f in fields:
        for i,k in enumerate(["CU","zone","history","recurrence"]):
            fact["on"]=fact.bits.str[i].eq("1")
            w=fact.groupby(["rep","on"])[f].mean().unstack()
            delta=(w[True]-w[False]).to_numpy()
            idx=rng.integers(0,len(delta),size=(10000,len(delta)))
            ci=np.quantile(delta[idx].mean(axis=1),[.025,.975])
            effect.append(dict(metric=f,factor=k,delta=delta.mean(),ci_low=ci[0],ci_high=ci[1]))
    pd.DataFrame(effect).to_csv(out/"factorial_main_effects.csv",index=False)
    for f,label in [("compromise_recall","Полнота компрометации, %"),("f1","F1"),("fpr","FPR, %")]:
        scale=1 if f=="f1" else 100
        fig,ax=plt.subplots(figsize=(9,8))
        y=np.arange(len(names))
        ax.barh(y,summary[(f,"mean")]*scale,xerr=summary[(f,"std")].fillna(0)*scale,
                color=["#333333"]+["#aaaaaa"]*(len(names)-1),capsize=2)
        ax.set_yticks(y,names); ax.invert_yaxis(); ax.set_xlabel(label)
        fig.tight_layout()
        for ext in ("svg","png"): fig.savefig(out/f"{f}.{ext}",dpi=200)
        plt.close(fig)
    print(summary.to_string(),flush=True)
    print(d.to_string(index=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["run","aggregate"])
    p.add_argument("--rep",type=int,required=True)
    p.add_argument("--data",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    (run if a.mode=="run" else aggregate)(a)
