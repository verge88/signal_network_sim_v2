"""Availability, open-set anomaly detection and supervised attribution.

An anomaly alarm is separate from a cause diagnosis. Unknown means an
observed violation with insufficient cause evidence, never proof of attack.
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sip_fault_detector import FaultAwareDetector, OBSERVATIONS

EVIDENCE = ("ev_transit_sample", "ev_window_age", "ev_transit_estimate",
            "ev_sensor_available", "ev_volume_residual")
OPEN_FEATURES = (
    "cu_staleness", "cu_delivered", "integrity_check",
    "cu_txn_state_consistency_error", "cu_ack_closure_mismatch",
    "cu_dcr_transit", "cu_req_delay_ms", "cu_resp_delay_ms",
    "cu_processing_delay_ms", "obs_invite_mean_retransmits",
    "obs_invite_timeout_ratio", "obs_ratio_resp_5xx",
    "obs_dialog_completion_ratio", "obs_total_messages",
    "dev_total_messages_vs_zone", "dev_ack_mismatch_vs_zone",
    *EVIDENCE,
)


class CascadeDetector:
    def __init__(self, seed=42, use_ticd=True, use_open=True,
                 use_availability=True, use_evidence=True):
        self.cause = FaultAwareDetector(seed=seed, use_ticd=use_ticd)
        self.seed = seed
        self.use_open = use_open
        self.use_availability = use_availability
        self.use_evidence = use_evidence
        self.columns = tuple(c for c in OPEN_FEATURES
                             if use_evidence or c not in EVIDENCE)
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.open = IsolationForest(n_estimators=120, max_samples=512,
                                    random_state=seed, n_jobs=2)
        self.open_threshold = np.inf

    def _open_matrix(self, df, fit=False):
        x = df.loc[:, list(self.columns)].replace([np.inf, -np.inf], np.nan)
        v = self.imputer.fit_transform(x) if fit else self.imputer.transform(x)
        return np.column_stack((v, x.isna().to_numpy(dtype=float)))

    def fit(self, train):
        self.cause.fit(train)
        normal = train.loc[train.incident_class == "normal"]
        self.open.fit(self._open_matrix(normal, fit=True))
        return self

    def anomaly_score(self, df):
        return -self.open.score_samples(self._open_matrix(df))

    def evidence_flags(self, df):
        # A persistent CU gap is observable without knowing the cause.
        cu_gap = df["cu_staleness"].to_numpy(dtype=float) >= 2
        if not self.use_evidence:
            return cu_gap, np.zeros(len(df), bool), np.zeros(len(df), bool)
        sensor = df["ev_sensor_available"].eq(1).to_numpy()
        silence = sensor & df["ev_transit_sample"].eq(0).to_numpy()
        stale_window = df["ev_window_age"].ge(2).to_numpy()
        return cu_gap, silence, stale_window

    def calibrate(self, validation, normal_open_fpr=.005, min_coverage=.8):
        self.cause.calibrate(validation, min_coverage=min_coverage)
        normal = validation.loc[validation.incident_class == "normal"]
        score = self.anomaly_score(normal)
        self.open_threshold = float(np.quantile(score, 1-normal_open_fpr,
                                                method="higher"))
        return self

    def predict_details(self, df):
        probabilities = self.cause.predict_proba(df)
        classes = self.cause.model.classes_
        raw = classes[probabilities.argmax(axis=1)].astype(object)
        confidence = probabilities.max(axis=1)
        gap, silence, stale = self.evidence_flags(df)
        availability = (gap | silence | stale) if self.use_availability else np.zeros(len(df), bool)
        open_score = self.anomaly_score(df)
        novel = (open_score > self.open_threshold) if self.use_open else np.zeros(len(df), bool)
        supervised_alarm = raw != "normal"
        # Do not silently classify an open-set or availability alert as normal.
        # Nor force attribution to a fault merely because a channel is down.
        alarm = availability | novel | supervised_alarm
        pred = raw.copy()
        pred[confidence < self.cause.threshold] = "unknown"
        pred[alarm & (pred == "normal")] = "unknown"
        # Availability failure compromises local cause evidence. Do not
        # allow a high HGB attack score alone to assert malicious intent.
        pred[availability & np.isin(pred, ["attack", "mixed"])] = "unknown"
        return dict(prediction=pred, alarm=alarm, raw=raw, confidence=confidence,
                    open_score=open_score, availability=availability,
                    cu_gap=gap, transit_silence=silence, stale_window=stale)

    def predict(self, df, abstain=True):
        d = self.predict_details(df)
        return d["prediction"] if abstain else d["raw"]
