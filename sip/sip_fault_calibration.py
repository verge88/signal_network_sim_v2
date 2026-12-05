"""Non-degenerate validation-only calibration shared by SIP multilabel models."""
import numpy as np

CLASSES=("normal","attack","fault","mixed")
MIN_CLASS_RECALL=.50
MIN_HEAD_RECALL=.70
MIN_RETENTION=.80


def apply_gate(states,alarm,gated):
    states=states.copy()
    if gated:
        states[(~alarm)[:,None] & (states==1)]=-1
    return states


def diagnosis_metrics(y,states,alarm):
    a,f=states.T
    p=np.full(len(y),4,dtype=int)  # unresolved
    p[(a==0)&(f==0)&~alarm]=0
    p[(a==1)&(f==0)]=1
    p[(a==0)&(f==1)]=2
    p[(a==1)&(f==1)]=3
    yi=np.array([CLASSES.index(c) for c in y])
    support=np.bincount(yi,minlength=4)
    if np.any(support==0):
        raise ValueError("Calibration requires all four classes")
    tp=np.bincount(yi[p==yi],minlength=4)
    counts=np.bincount(p,minlength=5)[:4]
    recall=tp/support
    head=np.array([(a[y=="attack"]==1).mean(),(a[y=="mixed"]==1).mean(),
                   (f[y=="fault"]==1).mean(),(f[y=="mixed"]==1).mean()])
    macro=float(np.mean(2*tp/np.maximum(support+counts,1)))
    return dict(class_recall=dict(zip(CLASSES,map(float,recall))),
                head_recall=dict(zip(("attack_pure","attack_mixed","fault_pure","fault_mixed"),
                                     map(float,head))),
                macro_f1=macro,coverage=float((p!=4).mean()),
                min_class_recall=float(recall.min()),min_head_recall=float(head.min()),
                false_security=float((a[y=="fault"]==1).mean()))


def select_heads(p,y,alarm,gated=False,max_false_security=.05):
    """Reject unreachable boundaries. Recall floors are not expendable for FSR.

    If no joint solution exists, prefer a recall-feasible candidate with the
    smallest FSR violation; otherwise maximize minimum relative recall.
    Record infeasibility, including impossible scores; never claim guarantees.
    """
    p=np.asarray(p,float); y=np.asarray(y); alarm=np.asarray(alarm,bool)
    if p.shape!=(len(y),2) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Expected finite two-head scores in [0,1]")
    best=None
    for a in (.05,.1,.2,.35,.5,.65,.8,.9,.95,.975,.99):
        for f in (.05,.1,.2,.35,.5,.65,.8,.9,.95,.975,.99):
            for margin in (0.,.025,.05):
                t=np.array([a,f])
                if np.any(t-margin<=0) or np.any(t+margin>=1-1e-12):
                    continue
                states=apply_gate(np.where(p>=t+margin,1,np.where(p<t-margin,0,-1)),
                                  alarm,gated)
                m=diagnosis_metrics(y,states,alarm)
                live=m["min_class_recall"]>0 and m["min_head_recall"]>0
                recall_ok=(m["min_class_recall"]>=MIN_CLASS_RECALL and
                           m["min_head_recall"]>=MIN_HEAD_RECALL)
                security_ok=m["false_security"]<=max_false_security
                rel=min(m["min_class_recall"]/MIN_CLASS_RECALL,
                        m["min_head_recall"]/MIN_HEAD_RECALL)
                violation=max(0.,m["false_security"]-max_false_security)
                # With conflicting constraints never prefer an all-negative
                # security head just because it has no false positives.
                key=(recall_ok and security_ok, recall_ok, live,
                     -violation if recall_ok else rel,
                     m["macro_f1"],-violation,m["coverage"])
                if best is None or key>best[0]:
                    best=(key,t,margin,m,recall_ok,security_ok)
    _,t,margin,m,recall_ok,security_ok=best
    m.update(feasible=bool(recall_ok and security_ok),recall_feasible=bool(recall_ok),
             security_feasible=bool(security_ok),nondegenerate=bool(m["min_class_recall"]>0
                  and m["min_head_recall"]>0),
             min_class_target=MIN_CLASS_RECALL,min_head_target=MIN_HEAD_RECALL,
             false_security_target=max_false_security,
             fallback=not(recall_ok and security_ok),gated=bool(gated))
    return t,margin,m


def select_guard(y,states,alarm,family,ratio,dist,silence,score,policies,
                 unsupported,max_false_security=.05):
    """Select a guard using absolute final recall AND conditional retention.

    A zero denominator is a failed retention constraint, not a successful
    'no false positive' case. Infeasibility remains observable.
    """
    y=np.asarray(y)
    pos=states[:,0]==1
    pure=y=="fault"
    groups=[pure&(family==f) for f in sorted(set(family[pure]))]
    best=None
    for policy in policies:
        keep=pos&~unsupported(ratio,dist,silence,score,policy)
        z=states.copy()
        z[pos&~keep,0]=-1
        m=diagnosis_metrics(y,z,alarm)
        worst=max((float(keep[g].mean()) for g in groups),default=0.)
        den=[int((pos&(y==c)).sum()) for c in ("attack","mixed")]
        ret=[float((keep&(y==c)).sum()/d) if d else 0.
             for c,d in zip(("attack","mixed"),den)]
        live=m["min_class_recall"]>0 and m["min_head_recall"]>0
        recall_ok=(m["min_class_recall"]>=MIN_CLASS_RECALL and
                   m["min_head_recall"]>=MIN_HEAD_RECALL and
                   min(ret)>=MIN_RETENTION)
        security_ok=worst<=max_false_security
        rel=min(m["min_class_recall"]/MIN_CLASS_RECALL,
                m["min_head_recall"]/MIN_HEAD_RECALL,min(ret)/MIN_RETENTION)
        violation=max(0.,worst-max_false_security)
        key=(recall_ok and security_ok,recall_ok,live,
             -violation if recall_ok else rel,m["macro_f1"],-violation,min(ret))
        if best is None or key>best[0]:
            best=(key,policy,m,worst,ret,den,recall_ok,security_ok)
    _,policy,m,worst,ret,den,recall_ok,security_ok=best
    r,cap,strong=policy
    m.update(feasible=bool(recall_ok and security_ok),recall_feasible=bool(recall_ok),
             security_feasible=bool(security_ok),nondegenerate=bool(m["min_class_recall"]>0
                 and m["min_head_recall"]>0),
             fallback=not(recall_ok and security_ok),
             worst_fault_family_rate=worst,attack_positive_retention=ret[0],
             mixed_positive_retention=ret[1],retention_denominators=den,
             min_class_target=MIN_CLASS_RECALL,min_head_target=MIN_HEAD_RECALL,
             retention_target=MIN_RETENTION,false_security_target=max_false_security,
             threshold=r,distance_cap=cap if np.isfinite(cap) else None,strong_score=strong)
    return policy,m
