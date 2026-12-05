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
from sip_fault_calibration import select_guard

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
        d,states,alarm=self._guard_inputs(validation)
        r,dist,silence=self.support(validation)
        y=validation.incident_class.to_numpy()
        ref=dist[np.isin(y,["attack","mixed"])&(states[:,0]==1)&~silence]
        caps=([float(np.quantile(ref,q)) for q in (.90,.95,.99,1.)] if len(ref) else [])+[np.inf]
        policies=[(r,c,1.01) for r in (0.,.35,.45,.5,.55,.65,.75,.9) for c in caps]
        policy,self.guard_validation=select_guard(
            y,states,alarm,validation.fault_type.to_numpy(),r,dist,silence,d["attack_score"],
            policies,lambda r,d,s,p,v:s|(r<v[0])|(d>v[1]),max_fault_security_rate)
        self.support_threshold,self.distance_threshold,_=policy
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
