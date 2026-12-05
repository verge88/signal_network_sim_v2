"""Joint validation-only calibration of the gated two-head SIP diagnosis.

The detection gate is fixed first. Joint search evaluates final decisions
after uncertainty and the guard, rather than optimizing intermediate labels.
"""
import numpy as np
from sip_fault_calibration import (CLASSES, MIN_CLASS_RECALL, MIN_HEAD_RECALL,
                                  MIN_RETENTION, diagnosis_metrics, apply_gate)
from sip_fault_multilabel import combine_states
from sip_fault_stable import StableDetector, budget_threshold

THRESHOLDS=(.05,.1,.2,.35,.5,.65,.8,.9,.95,.975,.99)
MARGINS=(0.,.025,.05)


def boundaries():
    return [(t,m) for t in THRESHOLDS for m in MARGINS
            if t-m>0 and t+m<1-1e-12]


def states_at(p,t,m,alarm):
    s=np.where(p>=t+m,1,np.where(p<t-m,0,-1))
    return np.where((~alarm)&(s==1),-1,s)


def joint_search(p,y,alarm,family,ratio,dist,silence,policies,unsupported,
                 max_false_security=.05, use_guard=True, grid=None):
    """Exhaustive search over a finite grid, with cached sufficient counts.

    All positive cause states are gated. Normal predictions require two
    negative states and no alarm. Guard may defer positive security only.
    No test labels or test statistics enter this routine.
    """
    p=np.asarray(p,float); y=np.asarray(y); alarm=np.asarray(alarm,bool)
    family=np.asarray(family)
    ratio=np.asarray(ratio,float); dist=np.asarray(dist,float); silence=np.asarray(silence,bool)
    if p.shape!=(len(y),2) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Expected finite two-head scores in [0,1]")
    if any(len(x)!=len(y) for x in (alarm,family,ratio,dist,silence)):
        raise ValueError("Inconsistent validation lengths")
    yi=np.array([CLASSES.index(c) for c in y])
    support=np.bincount(yi,minlength=4)
    if np.any(support==0):
        raise ValueError("Validation requires four classes")
    grid=boundaries() if grid is None else list(grid)
    if not grid or any(t-m<=0 or t+m>=1-1e-12 or m<0 for t,m in grid):
        raise ValueError("Unreachable decision boundary")
    # Positive labels occur only on alarmed rows; normal predictions occur
    # only on non-alarmed rows. Factor the confusion matrix accordingly.
    live=np.flatnonzero(alarm)
    quiet=np.flatnonzero(~alarm)
    yl=yi[live]; yq=yi[quiet]
    fs=np.column_stack([states_at(p[:,1],t,m,alarm) for t,m in grid])
    fp=(fs[live]==1).astype(np.float32)
    fn=(fs[live]==0).astype(np.float32)
    qn=(fs[quiet]==0).astype(np.float32)
    # Matrix columns are grouped by ground-truth class, then threshold.
    fp_by=[fp*(yl==c)[:,None] for c in range(4)]
    fn_by=[fn*(yl==c)[:,None] for c in range(4)]
    qn_by=[qn*(yq==c)[:,None] for c in range(4)]
    family_masks=[(yl==2)&(family[live]==f) for f in sorted(set(family[yi==2]))]
    family_support=np.array([np.sum((yi==2)&(family==f))
                              for f in sorted(set(family[yi==2]))])
    fault_head_pure=fp_by[2].sum(axis=0)/support[2]
    fault_head_mixed=fp_by[3].sum(axis=0)/support[3]
    fault_head_on_attack=fp_by[1].sum(axis=0)/support[1]
    # Deduplicate policies that have the same outcome on alarmed rows.
    unique={}
    if not use_guard:
        policies=[(0.,np.inf,1.01)]
    for policy in policies:
        keep=(~unsupported(ratio[live],dist[live],silence[live],p[live,0],policy)
              if use_guard else np.ones(len(live),bool))
        unique.setdefault(np.packbits(keep).tobytes(),(policy,keep))
    if not unique:
        raise ValueError("No guard policies")
    best=None
    n_eval=0
    feasible_count=0
    for ai,(at,am) in enumerate(grid):
        a=states_at(p[:,0],at,am,alarm)
        neg=(a[live]==0).astype(np.float32)
        neg_q=(a[quiet]==0).astype(np.float32)
        pos=a[live]==1
        den=np.array([np.sum(pos&(yl==c)) for c in (1,3)])
        # Predictions normal and fault do not depend on the guard.
        normal_counts=np.stack([neg_q@v for v in qn_by])
        fault_counts=np.stack([neg@v for v in fp_by])
        # Batched policy masks; deduplicate again for the current attack
        # threshold (a policy can only change a positive attack state).
        effective={}
        for policy,keep in unique.values():
            k=pos&keep
            effective.setdefault(np.packbits(k).tobytes(),(policy,k))
        pol=[v[0] for v in effective.values()]
        keep=np.stack([v[1] for v in effective.values()])
        km=keep.astype(np.float32)
        attack_counts=np.stack([km@v for v in fn_by],axis=1)
        mixed_counts=np.stack([km@v for v in fp_by],axis=1)
        a_pure=keep[:,yl==1].sum(axis=1)/support[1]
        a_mixed=keep[:,yl==3].sum(axis=1)/support[3]
        false_sec=keep[:,yl==2].sum(axis=1)/support[2]
        worst=np.max(np.stack([keep[:,m].sum(axis=1)/n
                           for m,n in zip(family_masks,family_support)]),axis=0)
        retention=np.column_stack([keep[:,yl==c].sum(axis=1)/max(1,d)
                                   for c,d in zip((1,3),den)])
        for pi,policy in enumerate(pol):
            tp=np.stack([normal_counts[0],attack_counts[pi,1],
                         fault_counts[2],mixed_counts[pi,3]])
            pred_counts=np.stack([normal_counts.sum(axis=0),attack_counts[pi].sum(axis=0),
                                  fault_counts.sum(axis=0),mixed_counts[pi].sum(axis=0)])
            rec=tp/support[:,None]
            min_class=rec.min(axis=0)
            min_head=np.minimum(np.minimum(fault_head_pure,fault_head_mixed),
                                min(a_pure[pi],a_mixed[pi]))
            min_ret=float(retention[pi].min())
            recall_ok=(min_class>=MIN_CLASS_RECALL)&(min_head>=MIN_HEAD_RECALL)
            if use_guard:
                recall_ok &= min_ret>=MIN_RETENTION
            risk=float(worst[pi] if use_guard else false_sec[pi])
            security_ok=risk<=max_false_security
            violation=max(0.,risk-max_false_security)
            macro=(2*tp/np.maximum(support[:,None]+pred_counts,1)).mean(axis=0)
            coverage=pred_counts.sum(axis=0)/len(y)
            rel=np.minimum(min_class/MIN_CLASS_RECALL,min_head/MIN_HEAD_RECALL)
            if use_guard:
                rel=np.minimum(rel,min_ret/MIN_RETENTION)
            n_eval+=len(grid)
            feasible_count+=int(np.sum(recall_ok&security_ok))
            for fi,(ft,fm) in enumerate(grid):
                live_ok=min_class[fi]>0 and min_head[fi]>0
                # Preserve the non-degeneracy fix and explicitly prefer
                # recall-feasible solutions when the risk bound conflicts.
                key=(bool(recall_ok[fi] and security_ok),bool(recall_ok[fi]),
                     bool(live_ok),-violation if recall_ok[fi] else float(rel[fi]),
                     float(macro[fi]),float(min_class[fi]),-violation,float(coverage[fi]))
                if best is None or key>best[0]:
                    best=(key,[at,ft],[am,fm],policy,risk,
                          retention[pi].tolist(),den.tolist(),float(fault_head_on_attack[fi]))
    key,t,m,policy,risk,ret,den,false_fault=best
    z=np.column_stack([states_at(p[:,i],t[i],m[i],alarm) for i in range(2)])
    if use_guard:
        defer=(z[:,0]==1)&unsupported(ratio,dist,silence,p[:,0],policy)
        z[defer,0]=-1
    report=diagnosis_metrics(y,z,alarm)
    report.update(feasible=bool(key[0]),recall_feasible=bool(key[1]),
        security_feasible=bool(risk<=max_false_security),nondegenerate=bool(key[2]),
        fallback=not bool(key[0]),worst_fault_family_rate=float(max(
            (z[(yi==2)&(family==f),0]==1).mean() for f in set(family[yi==2]))),
        attack_positive_retention=ret[0],mixed_positive_retention=ret[1],
        retention_denominators=den,attack_only_false_fault=false_fault,
        min_class_target=MIN_CLASS_RECALL,min_head_target=MIN_HEAD_RECALL,
        retention_target=MIN_RETENTION if use_guard else None,
        false_security_target=max_false_security,threshold=policy[0],
        distance_cap=float(policy[1]) if np.isfinite(policy[1]) else None,
        strong_score=policy[2],candidates_evaluated=n_eval,
        feasible_candidates=feasible_count,guard_enabled=bool(use_guard),
        thresholds=t,margins=m)
    # Verify the optimized sufficient-count calculation against inference.
    if not np.isclose(report["macro_f1"],key[4],atol=1e-7):
        raise AssertionError("Joint search confusion counts disagree with decisions")
    return np.asarray(t),m,policy,report


class JointStableDetector(StableDetector):
    def calibrate(self,validation,target_fpr=.01,max_fault_security_rate=.05):
        self.targets(validation)
        y=validation.incident_class.to_numpy()
        norm=y=="normal"
        score=self.stable_score(validation)
        hard=self.hard_flags(validation)
        groups=validation.run_id.to_numpy()
        self.stable_threshold,feasible=budget_threshold(
            score,hard,norm,groups,target_fpr,self.worst)
        alarm=hard|(score>self.stable_threshold)
        rates={str(g):float(alarm[norm&(groups==g)].mean()) for g in np.unique(groups)}
        self.stable_calibration=dict(threshold=self.stable_threshold if np.isfinite(self.stable_threshold) else None,
             feasible=bool(feasible),pooled_fpr=float(alarm[norm].mean()),
             worst_run_fpr=max(rates.values()),per_run_fpr=rates,
             anomaly_recall=float(alarm[~norm].mean()))
        p=self.scores(validation)
        r,dist,silence=self.support(validation)
        ref=dist[np.isin(y,["attack","mixed"])&alarm&~silence]
        caps=([float(np.quantile(ref,q)) for q in (.90,.95,.99,1.)] if len(ref) else [])+[np.inf]
        policies=[(r,c,s) for r in (0.,.35,.45,.5,.55,.65,.75,.9)
                  for c in caps for s in (.95,.99,.999,1.01)]
        self.thresholds,self.margin,self.policy,self.joint_calibration=joint_search(
            p,y,alarm,validation.fault_type.to_numpy(),r,dist,silence,policies,
            self._unsupported,max_fault_security_rate,self.use_guard)
        self.head_calibration=diagnosis_metrics(y,apply_gate(self._states(p),alarm,True),alarm)
        self.head_calibration["stage"]="pre_guard_joint_selection"
        self.guard_validation=self.joint_calibration
        self.validation_alarm_fpr=self.stable_calibration["pooled_fpr"]
        self.alarm_budget_feasible=bool(feasible)
        self.validation_security_constraint_feasible=self.joint_calibration["security_feasible"]
        self.validation_fault_security_rate=self.joint_calibration["false_security"]
        self.validation_coverage=self.joint_calibration["coverage"]
        d=self.predict_details(validation)
        self.final_calibration=diagnosis_metrics(y,np.column_stack((d["attack_state"],d["fault_state"])),d["alarm"])
        if not np.isclose(self.final_calibration["macro_f1"],self.joint_calibration["macro_f1"]):
            raise AssertionError("Calibration/inference mismatch")
        return self

    def predict_details(self,df):
        p=self.scores(df)
        score=self.stable_score(df)
        hard=self.hard_flags(df)
        alarm=hard|(score>self.stable_threshold)
        raw=self._states(p)
        states=apply_gate(raw,alarm,True)
        a,f=states[:,0].copy(),states[:,1].copy()
        r,dist,silence=self.support(df)
        deferred=((a==1)&self._unsupported(r,dist,silence,p[:,0],self.policy)
                  if self.use_guard else np.zeros(len(df),bool))
        a[deferred]=-1
        return dict(prediction=combine_states(a,f,alarm),alarm=alarm,matched_alarm=alarm,
            attack_state=a,fault_state=f,attack_score=p[:,0],fault_score=p[:,1],
            anomaly_score=score,hard_alert=hard,security_deferred=deferred,
            security_support=r,security_distance=dist,
            gate_deferred=(~alarm)&(raw==1).any(axis=1))
