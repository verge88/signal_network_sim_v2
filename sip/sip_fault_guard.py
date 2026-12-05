"""Selective attack attribution using evidence support, not fault labels.

The guard does not identify an attacker or establish benign origin. A
positive attack-head decision lacking support is deferred, never changed
to a negative decision. Alarms and the independent fault head survive.
"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
from sip_fault_multilabel import MultiLabelDetector, combine_states

# Deliberately omit absolute traffic counts, topology IDs and scenario
# metadata. Relative SIP transaction behavior and independent CU evidence
# are used for a support check, not as cryptographic proof.
SUPPORT_FEATURES = (
    "obs_ratio_invite", "obs_ratio_ack", "obs_ratio_register",
    "obs_ratio_resp_401_407", "obs_ratio_resp_5xx",
    "obs_invite_ack_ratio", "obs_dialog_completion_ratio",
    "obs_dangling_dialog_ratio", "obs_invite_mean_retransmits",
    "obs_international_fraction", "obs_method_dominance_ratio",
    "cu_txn_state_consistency_error", "cu_ack_closure_mismatch",
    "cu_dcr_transit", "cu_staleness", "cu_delivered",
    "integrity_check", "ev_window_age", "ev_volume_residual",
)


class GuardedMultiLabel(MultiLabelDetector):
    def __init__(self, seed=42, use_ticd=True, use_guard=True, use_open=False):
        super().__init__(seed=seed,use_ticd=use_ticd,use_open=use_open)
        self.use_guard=use_guard
        self.support_imputer=SimpleImputer(strategy="median",keep_empty_features=True)
        self.support_scaler=RobustScaler(quantile_range=(10,90))
        self.positive=NearestNeighbors(n_neighbors=5,n_jobs=2)
        self.negative=NearestNeighbors(n_neighbors=5,n_jobs=2)
        self.support_threshold=0.
        self.distance_threshold=np.inf

    def _support_matrix(self,df,fit=False):
        x=df.loc[:,list(SUPPORT_FEATURES)].replace([np.inf,-np.inf],np.nan)
        v=self.support_imputer.fit_transform(x) if fit else self.support_imputer.transform(x)
        v=self.support_scaler.fit_transform(v) if fit else self.support_scaler.transform(v)
        return np.column_stack((np.clip(v,-12,12),2*x.isna().to_numpy(dtype=float)))

    def fit(self,train):
        super().fit(train)
        # Only known incident cases are used as positive and competing
        # negative support. Normal data are not an easy negative shortcut.
        inc=train.loc[train.incident_class.ne("normal")]
        v=self._support_matrix(inc,fit=True)
        a=inc.is_attack.to_numpy()==1
        if min(a.sum(),(~a).sum())<5:
            raise ValueError("Insufficient positive/fault support")
        self.positive.fit(v[a])
        self.negative.fit(v[~a])
        return self

    def support(self,df):
        x=self._support_matrix(df)
        dp=self.positive.kneighbors(x,return_distance=True)[0].mean(axis=1)
        dn=self.negative.kneighbors(x,return_distance=True)[0].mean(axis=1)
        ratio=dn/np.maximum(dp+dn,1e-12)
        # With no observed traffic there is no contemporaneous packet
        # evidence of intent. This conservative veto also affects mixed
        # outage cases; the alarm and fault-head decision are retained.
        silence=(df.ev_sensor_available.eq(1)&df.ev_transit_sample.eq(0)).to_numpy()
        return ratio,dp,silence

    def calibrate(self,validation,target_fpr=.01,max_fault_security_rate=.05):
        super().calibrate(validation,target_fpr,max_fault_security_rate)
        d=super().predict_details(validation)
        r,dist,silence=self.support(validation)
        positive=d["attack_state"]==1
        true=validation.is_attack.to_numpy()==1
        pure=validation.incident_class.eq("fault").to_numpy()
        family=validation.fault_type.to_numpy()
        masks=[pure&(family==f) for f in sorted(set(family[pure]))]
        # Fixed grid of support contrast and positive-distance quantiles.
        # Optimize worst-family false security rather than pooled rate.
        # Prefer feasible 5% per-family rates and >=80% retention of
        # originally positive true-security decisions; disclose failure.
        ref=dist[true&positive&~silence]
        distances=[float(np.quantile(ref,q)) for q in (.90,.95,.99,1.)] if len(ref) else [0.]
        distances.append(np.inf)
        best=None
        for threshold in (0.,.35,.45,.5,.55,.65,.75,.9,1.01):
            for cap in distances:
                keep=positive&~silence&(r>=threshold)&(dist<=cap)
                worst=max((float(keep[m].mean()) for m in masks),default=0.)
                retention=float(keep[true].sum()/max(1,(positive&true).sum()))
                feasible=worst<=max_fault_security_rate and retention>=.8
                # If constraints conflict, prefer safety over asserted intent.
                key=(feasible,worst<=max_fault_security_rate,
                     retention if worst<=max_fault_security_rate else -worst,
                     -worst,retention)
                if best is None or key>best[0]:
                    best=(key,threshold,cap,worst,retention)
        key,self.support_threshold,self.distance_threshold,worst,retention=best
        self.guard_validation=dict(feasible=bool(key[0]),worst_fault_family_rate=worst,
             attack_positive_retention=retention,threshold=self.support_threshold,
             distance_cap=self.distance_threshold if np.isfinite(self.distance_threshold) else None)
        return self

    def predict_details(self,df):
        d=super().predict_details(df)
        if not self.use_guard:
            return d
        r,dist,silence=self.support(df)
        unsupported=(r<self.support_threshold)|(dist>self.distance_threshold)|silence
        deferred=(d["attack_state"]==1)&unsupported
        a=d["attack_state"].copy()
        a[deferred]=-1
        # The pre-guard alarm is intentionally retained even if the
        # security attribution is deferred.
        d["attack_state"]=a
        d["prediction"]=combine_states(a,d["fault_state"],d["alarm"])
        d["security_deferred"]=deferred
        d["security_support"]=r
        d["security_distance"]=dist
        return d
