"""Supervised cause attribution + one-class TICD evidence.

TICD is fitted only on normal training samples; the cause classifier uses
labeled synthetic incidents. Prediction never reads scenario metadata.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from ticd import TICDetector

# Explicit observation whitelist. In particular exclude cu_combined_loss_prob
# (simulator latent parameter), IDs, gt_*, attack/fault labels, and run metadata.
OBSERVATIONS = (
    "obs_total_messages", "obs_resp_total", "obs_entropy",
    "obs_international_fraction", "obs_n_unique_destinations",
    "obs_inbound_outbound_ratio", "obs_method_dominance_ratio",
    "obs_method_gini", "obs_invite_ack_ratio", "obs_forking_amplification",
    "obs_invite_timeout_ratio", "obs_invite_mean_retransmits",
    "obs_invite_frac_retransmitted", "obs_dialog_completion_ratio",
    "obs_dangling_dialog_ratio", "obs_noninvite_timeout_ratio",
    "obs_txn_timeout_ratio",
    *("obs_ratio_" + x for x in ("invite", "ack", "bye", "register",
       "options", "cancel", "subscribe", "notify", "other", "resp_1xx",
       "resp_2xx", "resp_3xx", "resp_4xx", "resp_401_407", "resp_408",
       "resp_5xx", "resp_6xx")),
    "cu_delivered", "cu_rtt_delay_ms", "cu_req_delay_ms", "cu_resp_delay_ms",
    "cu_processing_delay_ms", "cu_response_time_jitter", "cu_staleness",
    "consecutive_cu_losses", "integrity_check", "cu_consistency_error",
    "cu_txn_state_consistency_error", "cu_ack_closure_mismatch",
    "cu_dcr_transit", "integrity_fail_rate",
    "mean_txn_state_consistency_error", "mean_cu_processing_delay_ms",
    "autocorr_obs_total_messages", "obs_destinations_cv", "zone_io_ratio_rank",
    "dev_total_messages_vs_zone", "dev_io_ratio_vs_zone",
    "dev_var_total_vs_zone", "dev_ack_mismatch_vs_zone",
    "dev_dialog_completion_ratio_vs_zone", "dev_dangling_dialog_ratio_vs_zone",
    "dev_forking_amplification_vs_zone", "dev_processing_delay_vs_zone",
    "dev_txn_consistency_vs_zone", "dev_integrity_fail_rate_vs_zone",
    "dev_ratio_invite_vs_zone", "dev_ratio_register_vs_zone",
    "var_obs_total_messages", "var_obs_entropy", "var_obs_inbound_outbound_ratio",
    "var_obs_method_dominance_ratio", "var_obs_invite_ack_ratio",
    "var_obs_dialog_completion_ratio", "var_obs_forking_amplification",
)
CONSENSUS = ("dev_total_messages_vs_zone", "dev_io_ratio_vs_zone",
             "dev_var_total_vs_zone")
CLASSES = ("normal", "attack", "fault", "mixed")


class FaultAwareDetector:
    def __init__(self, seed=42, use_ticd=True):
        self.seed = seed
        self.use_ticd = use_ticd
        self.threshold = .65
        self.ticd = TICDetector(seed=seed)
        self.model = HistGradientBoostingClassifier(
            random_state=seed, max_iter=160, max_leaf_nodes=15,
            min_samples_leaf=25, l2_regularization=2, early_stopping=False)

    def _observations(self, df):
        # Missing values are handled natively by HGB.
        return df.loc[:, OBSERVATIONS].replace([np.inf, -np.inf], np.nan)

    def _components(self, x):
        inv = self.ticd._invariant_score(x)
        ctx = self.ticd._context_score(x)
        v = x.loc[:, CONSENSUS].to_numpy(dtype=float)
        cons = np.mean(np.clip(np.abs(np.nan_to_num(v, nan=0.0)) /
                              self.consensus_scale, 0, 5), axis=1)
        return np.column_stack((inv, ctx, cons))

    def _matrix(self, df):
        x = self._observations(df)
        if not self.use_ticd:
            return x.to_numpy(dtype=float)
        raw = self._components(x)
        scaled = np.clip((raw - self.component_low) /
                         self.component_range, 0, 1)
        aggregate = scaled @ np.array([.60, .25, .15])
        return np.column_stack((x.to_numpy(dtype=float), scaled, aggregate))

    def fit(self, train):
        x = self._observations(train)
        y = train["incident_class"]
        if set(y) != set(CLASSES):
            raise ValueError("Training must contain all four cause classes")
        if self.use_ticd:
            normal = x.loc[y == "normal"].copy()
            reference = normal.sample(n=min(1200, len(normal)),
                                      random_state=self.seed)
            self.ticd.fit(reference.assign(is_anomaly=0))
            self.consensus_scale = np.maximum(
                np.nanstd(normal.loc[:, CONSENSUS].to_numpy(dtype=float), axis=0),
                1e-6)
            raw = self._components(normal)
            self.component_low = np.percentile(raw, 1, axis=0)
            self.component_range = np.maximum(
                np.percentile(raw, 99, axis=0) - self.component_low, 1e-6)
        self.model.fit(self._matrix(train), y,
                       sample_weight=compute_sample_weight("balanced", y))
        return self

    def predict_proba(self, df):
        return self.model.predict_proba(self._matrix(df))

    def predict(self, df, abstain=True):
        p = self.predict_proba(df)
        labels = self.model.classes_[p.argmax(axis=1)].astype(object)
        if abstain:
            labels[p.max(axis=1) < self.threshold] = "unknown"
        return labels

    def calibrate(self, validation, min_coverage=.8):
        """Select abstention threshold on validation only, not test.

        HGB class scores are not calibrated posterior probabilities.
        Optimize mean recall among accepted samples, with a coverage floor
        for every true class (prevents sacrificing rare incidents).
        """
        p = self.predict_proba(validation)
        y = validation["incident_class"].to_numpy()
        if set(y) != set(CLASSES):
            raise ValueError("Validation must contain all cause classes")
        pred = self.model.classes_[p.argmax(axis=1)]
        confidence = p.max(axis=1)
        best = (-1., -1.)
        for t in np.linspace(0, .95, 96):
            accepted = confidence >= t
            coverage = [accepted[y == c].mean() for c in CLASSES]
            if min(coverage) < min_coverage:
                continue
            quality = np.mean([(pred[accepted & (y == c)] == c).mean()
                               for c in CLASSES])
            key = (quality, accepted.mean())
            if key > best:
                self.threshold = float(t)
                best = key
        return self
