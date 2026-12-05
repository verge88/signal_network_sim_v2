"""Evidence-aware TICD and separately budgeted detection under domain shift.

No test labels, future measurements, or whole-batch inference statistics.
An alert gate can defer a cause decision, but never asserts benign origin.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sip_fault_detector import CONSENSUS
from sip_fault_temporal import TemporalAttributor,TemporalGuard,prepare
from sip_fault_multilabel import MultiLabelDetector,combine_states
from ticd import TICDetector
from sip_fault_calibration import diagnosis_metrics

LOCAL_SOURCE=("obs_total_messages","obs_resp_total","obs_ratio_register",
              "obs_ratio_resp_5xx","obs_invite_mean_retransmits",
              "obs_dialog_completion_ratio")
LOCAL=tuple(f"local_{c}_{stat}" for c in LOCAL_SOURCE
            for stat in ("residual","reference_count"))


def prepare_stable(df):
    work=prepare(df).sort_values(["run_id","node_id","interval"]).copy()
    segment=work.groupby(["run_id","node_id"]).interval.diff().ne(1).cumsum()
    keys=[work.run_id,work.node_id,segment]
    good=work.cu_delivered.eq(1)&work.integrity_check.eq(1)&work.ev_window_age.eq(0)
    for c in LOCAL_SOURCE:
        x=work[c].replace([np.inf,-np.inf],np.nan).astype(float).where(good)
        if c in ("obs_total_messages","obs_resp_total","obs_invite_mean_retransmits"):
            x=np.log1p(x.clip(lower=0))
            floor=.1
        else:
            floor=.02
        past=x.groupby(keys).shift(1)
        g=past.groupby(keys)
        med=g.transform(lambda z:z.rolling(12,min_periods=6).median())
        lo=g.transform(lambda z:z.rolling(12,min_periods=6).quantile(.25))
        hi=g.transform(lambda z:z.rolling(12,min_periods=6).quantile(.75))
        count=g.transform(lambda z:z.rolling(12,min_periods=1).count())
        work[f"local_{c}_residual"]=((x-med)/(hi-lo).clip(lower=floor)).clip(-20,20)
        work[f"local_{c}_reference_count"]=count
    return work.reindex(df.index)


INV=tuple(TICDetector.INVARIANT_FEATURES)
CTX=tuple(TICDetector.CONTEXT_FEATURES)
WEIGHTS=np.array([2.,2.,.5])


class StableFeatures(TemporalAttributor):
    def __init__(self,seed=42,use_ticd=True,use_local=True,evidence_ticd=True):
        super().__init__(seed=seed,use_ticd=use_ticd)
        self.use_local=use_local
        self.evidence_ticd=evidence_ticd

    def _observations(self,df):
        x=super()._observations(df)
        good=df.cu_delivered.eq(1)&df.integrity_check.eq(1)&df.ev_window_age.eq(0)
        # Raw input policy is identical for the TICD and no-TICD models.
        x.loc[~good,list(set(INV+CTX))]=np.nan
        return x

    def _components(self,x):
        if not self.evidence_ticd:
            return super()._components(x)
        v=x.loc[:,list(INV)].to_numpy(float)
        valid=np.isfinite(v)
        scale=np.array([self.ticd.inv_norm[c] for c in INV])
        z=np.where(valid,np.clip(np.abs(v)/scale,0,5),0.)
        den=valid@WEIGHTS
        inv=np.divide(z@WEIGHTS,den,out=np.zeros(len(x)),where=den>0)
        # A missing component is encoded by a finite placeholder for the
        # frozen scaling step; explicit validity features below distinguish
        # it from an observed zero. The placeholder is not evidence of normal.
        ctx=self.ticd._context_score(x)
        ctx_valid=x.loc[:,list(CTX)].notna().any(axis=1).to_numpy()
        ctx=np.where(ctx_valid&np.isfinite(ctx),ctx,0.)
        c=x.loc[:,list(CONSENSUS)].to_numpy(float)
        valid_c=np.isfinite(c)
        count=valid_c.sum(axis=1)
        cons=np.divide(np.where(valid_c,np.clip(np.abs(c)/self.consensus_scale,0,5),0.).sum(axis=1),
                       count,out=np.zeros(len(x)),where=count>0)
        return np.column_stack((inv,ctx,cons))

    def _matrix(self,df):
        x=super()._matrix(df)
        obs=self._observations(df)
        # Supply identical evidence validity indicators to all comparators.
        valid=np.column_stack((obs.loc[:,list(INV)].notna().to_numpy(float),
             obs.loc[:,list(CTX)].notna().sum(axis=1).to_numpy(float),
             obs.loc[:,list(CONSENSUS)].notna().sum(axis=1).to_numpy(float)))
        parts=[x,valid]
        if self.use_local:
            parts.append(df.loc[:,list(LOCAL)].to_numpy(float))
        return np.column_stack(parts)


def budget_threshold(score,hard,normal,groups,target=.01,worst=True):
    """Thresholds are chosen solely on labeled validation normal windows.

    A single frozen threshold must satisfy each calibration run (if feasible).
    Hard alerts cannot be tuned away. Report infeasibility explicitly.
    """
    masks=[normal&(groups==g) for g in np.unique(groups[normal])] if worst else [normal]
    thresholds=[]
    floors=[]
    for m in masks:
        budget=int(np.floor(target*m.sum()))-int(hard[m].sum())
        floors.append(float(hard[m].mean()))
        v=np.sort(score[m&~hard])[::-1]
        thresholds.append(np.inf if budget<0 else -np.inf if budget>=len(v) else float(v[budget]))
    t=max(thresholds)
    return t,max(floors)<=target


class StableDetector(TemporalGuard):
    def __init__(self,seed=42,use_ticd=True,use_guard=True,use_local=True,
                 evidence_ticd=True,worst=True,alarm_source="binary"):
        super().__init__(seed=seed,use_ticd=use_ticd,use_guard=use_guard)
        self.features=StableFeatures(seed,use_ticd,use_local,evidence_ticd)
        self.worst=worst
        self.alarm_source=alarm_source
        self.binary=HistGradientBoostingClassifier(random_state=seed,max_iter=160,
            max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=2,early_stopping=False)
        self.stable_threshold=np.inf

    def fit(self,train):
        super().fit(train)
        y=train.incident_class.ne("normal").to_numpy(int)
        self.binary.fit(self.features._matrix(train),y,
                        sample_weight=compute_sample_weight("balanced",y))
        return self

    def stable_score(self,df):
        if self.alarm_source=="heads":
            return self.scores(df).max(axis=1)
        return self.binary.predict_proba(self.features._matrix(df))[:,1]

    def calibrate(self,validation,target_fpr=.01,max_fault_security_rate=.05):
        norm=validation.incident_class.eq("normal").to_numpy()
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
        # Fit the independent gate FIRST, then use its exact decisions
        # while selecting diagnostic thresholds and guard policies.
        super().calibrate(validation,target_fpr,max_fault_security_rate)
        d=self.predict_details(validation)
        self.final_calibration=diagnosis_metrics(validation.incident_class.to_numpy(),
              np.column_stack((d["attack_state"],d["fault_state"])),d["alarm"])
        return self

    def _calibration_alarm(self,validation,alarm):
        return self.hard_flags(validation)|(self.stable_score(validation)>self.stable_threshold),True

    def predict_details(self,df):
        d=super().predict_details(df)
        score=self.stable_score(df)
        hard=self.hard_flags(df)
        alarm=hard|(score>self.stable_threshold)
        a=d["attack_state"].copy()
        f=d["fault_state"].copy()
        # A cause score may be retained for review, but cannot bypass
        # the independently calibrated detection channel.
        deferred=(~alarm)&((a==1)|(f==1))
        a[(~alarm)&(a==1)]=-1
        f[(~alarm)&(f==1)]=-1
        d.update(prediction=combine_states(a,f,alarm),attack_state=a,fault_state=f,
                 alarm=alarm,matched_alarm=alarm,anomaly_score=score,
                 hard_alert=hard,gate_deferred=deferred)
        return d
