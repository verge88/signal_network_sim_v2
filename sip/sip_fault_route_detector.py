"""Equal-observation ablations of route evidence in the joint SIP detector."""
import numpy as np
from sip_fault_joint import JointStableDetector
from sip_fault_stable import StableFeatures
from sip_fault_guard import SUPPORT_FEATURES
from sip_fault_temporal import TEMPORAL
from sip_route_evidence import FLOW,CONFIG


class RouteFeatures(StableFeatures):
    def __init__(self,seed,use_ticd,use_local,route_mode):
        super().__init__(seed,use_ticd,use_local)
        self.route_columns=() if route_mode=="none" else FLOW if route_mode=="flow" else FLOW+CONFIG

    def _matrix(self,df):
        x=super()._matrix(df)
        if not self.route_columns:
            return x
        return np.column_stack((x,df.loc[:,list(self.route_columns)].replace(
            [np.inf,-np.inf],np.nan).to_numpy(float)))


class RouteJointDetector(JointStableDetector):
    def __init__(self,seed=42,use_ticd=True,use_guard=True,use_local=True,
                 route_mode="full",route_guard=True):
        if route_mode not in ("none","flow","full"):
            raise ValueError(route_mode)
        super().__init__(seed=seed,use_ticd=use_ticd,use_guard=use_guard,use_local=use_local)
        self.route_mode=route_mode
        self.route_guard=route_guard
        self.features=RouteFeatures(seed,use_ticd,use_local,route_mode)

    def _support_matrix(self,df,fit=False):
        cols=list(SUPPORT_FEATURES)+list(TEMPORAL)
        if self.route_guard:
            cols+=list(self.features.route_columns)
        x=df.loc[:,cols].replace([np.inf,-np.inf],np.nan)
        v=self.support_imputer.fit_transform(x) if fit else self.support_imputer.transform(x)
        v=self.support_scaler.fit_transform(v) if fit else self.support_scaler.transform(v)
        return np.column_stack((np.clip(v,-12,12),2*x.isna().to_numpy(dtype=float)))
