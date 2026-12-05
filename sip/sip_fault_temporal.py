"""Causal multi-window observation features and selective attribution.

No new oracle sensors, no scenario metadata in inference. The time features
are prepared per node and run before fitting, and only use current/past polls.
"""
import numpy as np
from sip_fault_detector import CLASSES
from sip_fault_diagnosis import EvidenceAttributor, add_causal_history
from sip_fault_guard import GuardedMultiLabel, SUPPORT_FEATURES
from sip_fault_multilabel import MultiLabelDetector, combine_states

TEMPORAL_SOURCE = (
    "obs_ratio_register", "obs_ratio_resp_401_407", "obs_ratio_resp_5xx",
    "obs_invite_ack_ratio", "obs_invite_mean_retransmits",
    "obs_dialog_completion_ratio", "obs_international_fraction",
    "cu_ack_closure_mismatch", "cu_txn_state_consistency_error",
    "ev_volume_residual",
)
TEMPORAL = tuple(f"hist_{c}_{stat}" for c in TEMPORAL_SOURCE
                 for stat in ("mean","delta","valid"))


def prepare(df):
    work=add_causal_history(df).sort_values(["run_id","node_id","interval"]).copy()
    keys=[work.run_id,work.node_id]
    segment=work.groupby(["run_id","node_id"]).interval.diff().ne(1).cumsum()
    for c in TEMPORAL_SOURCE:
        x=work[c].replace([np.inf,-np.inf],np.nan).astype(float)
        # Discard stale/unverified local transaction measurements.
        # Independently measured transit evidence is not substituted for them.
        verified=work.cu_delivered.eq(1)&work.integrity_check.eq(1)&work.ev_window_age.eq(0)
        x=x.where(verified)
        g=x.groupby([*keys,segment])
        mean=g.transform(lambda z:z.rolling(3,min_periods=1).mean())
        prior=g.shift(1)
        valid=x.notna().astype(float).groupby([*keys,segment]).transform(
            lambda z:z.rolling(3,min_periods=1).sum())
        work[f"hist_{c}_mean"]=mean
        work[f"hist_{c}_delta"]=x-prior
        work[f"hist_{c}_valid"]=valid
    return work.reindex(df.index)


class TemporalAttributor(EvidenceAttributor):
    def _matrix(self,df):
        return np.column_stack((super()._matrix(df),
            df.loc[:,list(TEMPORAL)].replace([np.inf,-np.inf],np.nan).to_numpy(float)))


class TemporalMultiLabel(MultiLabelDetector):
    def __init__(self,seed=42,use_ticd=True):
        super().__init__(seed=seed,use_ticd=use_ticd,use_open=False)
        self.features=TemporalAttributor(seed=seed,use_ticd=use_ticd)


class TemporalGuard(GuardedMultiLabel):
    def __init__(self,seed=42,use_ticd=True,use_guard=True):
        super().__init__(seed=seed,use_ticd=use_ticd,use_guard=use_guard,use_open=False)
        self.features=TemporalAttributor(seed=seed,use_ticd=use_ticd)
        self.policy=None

    def _support_matrix(self,df,fit=False):
        x=df.loc[:,list(SUPPORT_FEATURES)+list(TEMPORAL)].replace([np.inf,-np.inf],np.nan)
        v=self.support_imputer.fit_transform(x) if fit else self.support_imputer.transform(x)
        v=self.support_scaler.fit_transform(v) if fit else self.support_scaler.transform(v)
        return np.column_stack((np.clip(v,-12,12),2*x.isna().to_numpy(float)))

    @staticmethod
    def _unsupported(r,dist,silence,score,policy):
        ratio,cap,strong=policy
        # A low support ratio can be overridden by a high supervised score
        # only if the positive-support distance is within its calibrated cap.
        # Silence is always deferred, irrespective of past evidence.
        return silence | (dist>cap) | ((r<ratio)&(score<strong))

    def calibrate(self,validation,target_fpr=.01,max_fault_security_rate=.05):
        # Skip the legacy guard calibration; calibrate heads and alarms first.
        MultiLabelDetector.calibrate(self,validation,target_fpr,max_fault_security_rate)
        d=MultiLabelDetector.predict_details(self,validation)
        r,dist,silence=self.support(validation)
        pos=d["attack_state"]==1
        score=d["attack_score"]
        y=validation.incident_class.to_numpy()
        true=np.isin(y,["attack","mixed"])
        pure=y=="fault"
        family=validation.fault_type.to_numpy()
        groups=[pure&(family==f) for f in sorted(set(family[pure]))]
        # Validation mixed combinations are distinct from training combinations.
        # Retention is evaluated separately for pure attacks and mixed windows,
        # preventing the abundant/easier pure attacks from hiding mixed losses.
        ref=dist[true&pos&~silence]
        caps=([float(np.quantile(ref,q)) for q in (.90,.95,.99,1.)]
              if len(ref) else [0.])+[np.inf]
        best=None
        for ratio in (0.,.35,.45,.5,.55,.65,.75,.9,1.01):
            for cap in caps:
                for strong in (.95,.99,.999,1.01):
                    policy=(ratio,cap,strong)
                    keep=pos&~self._unsupported(r,dist,silence,score,policy)
                    worst=max((float(keep[m].mean()) for m in groups),default=0.)
                    ret=[float(keep[y==c].sum()/max(1,(pos&(y==c)).sum()))
                         for c in ("attack","mixed")]
                    feasible=worst<=max_fault_security_rate and min(ret)>=.8
                    key=(feasible,worst<=max_fault_security_rate,
                         min(ret) if worst<=max_fault_security_rate else -worst,
                         float(np.mean(ret)),-worst)
                    if best is None or key>best[0]:
                        best=(key,policy,worst,ret)
        key,self.policy,worst,ret=best
        ratio,cap,strong=self.policy
        self.guard_validation=dict(feasible=bool(key[0]),worst_fault_family_rate=worst,
             attack_positive_retention=ret[0],mixed_positive_retention=ret[1],
             threshold=ratio,distance_cap=cap if np.isfinite(cap) else None,
             strong_score=strong)
        return self

    def predict_details(self,df):
        d=MultiLabelDetector.predict_details(self,df)
        if not self.use_guard:
            return d
        if self.policy is None:
            raise RuntimeError("Calibrate the guard before inference")
        r,dist,silence=self.support(df)
        deferred=(d["attack_state"]==1)&self._unsupported(
            r,dist,silence,d["attack_score"],self.policy)
        a=d["attack_state"].copy()
        a[deferred]=-1
        d["attack_state"]=a
        d["prediction"]=combine_states(a,d["fault_state"],d["alarm"])
        d["security_deferred"]=deferred
        d["security_support"]=r
        d["security_distance"]=dist
        return d
