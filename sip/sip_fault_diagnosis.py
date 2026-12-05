"""Evidence-conditioned attribution, separate operational symptom diagnosis.

No symptom is proof of intent. The same observations must produce the same
decision regardless of whether a simulator labels them fault or attack.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sip_fault_detector import FaultAwareDetector, OBSERVATIONS
from sip_fault_cascade import CascadeDetector, EVIDENCE

HISTORY = ("ev_recent_cu_losses", "ev_recent_silence", "ev_recent_stale")
AUGMENTED = (*EVIDENCE, *HISTORY)


def add_causal_history(df):
    """Trailing 3-window history, including current poll only.

    Run/node keys are used for routing state, never as model features.
    Missing sensor evidence remains missing, not a negative observation.
    """
    work = df.sort_values(["run_id", "node_id", "interval"]).copy()
    if work.duplicated(["run_id", "node_id", "interval"]).any():
        raise ValueError("Duplicate observation key")
    keys = [work.run_id, work.node_id]
    # Do not bridge missing intervals.
    segment = work.groupby(["run_id", "node_id"]).interval.diff().ne(1).cumsum()
    # Global segment ids may be shared across groups only if the key changes;
    # every group begins with a diff of NaN and a new segment.
    raw = {
        "ev_recent_cu_losses": 1. - work.cu_delivered.astype(float),
        "ev_recent_silence": work.ev_transit_sample.eq(0).astype(float).where(
            work.ev_transit_sample.notna() & work.ev_sensor_available.eq(1)),
        "ev_recent_stale": work.ev_window_age.ge(2).astype(float).where(
            work.ev_window_age.notna()),
    }
    for name, value in raw.items():
        work[name] = value.groupby([*keys, segment]).transform(
            lambda x: x.rolling(3, min_periods=1).sum())
    return work.reindex(df.index)


class EvidenceAttributor(FaultAwareDetector):
    """Same HGB hyperparameters for both evidence-matched comparators."""
    def _matrix(self, df):
        base = super()._matrix(df)
        extra = df.loc[:, list(AUGMENTED)].replace(
            [np.inf, -np.inf], np.nan).to_numpy(dtype=float)
        return np.column_stack((base, extra))


class DiagnosticCascade(CascadeDetector):
    def __init__(self, seed=42, use_ticd=True, use_open=True, use_availability=True,
                 augmented=True):
        super().__init__(seed, use_ticd, use_open, use_availability, True)
        self.augmented = augmented
        if augmented:
            self.cause = EvidenceAttributor(seed=seed, use_ticd=use_ticd)

    def evidence_flags(self, df):
        gap, silence, stale = super().evidence_flags(df)
        # Intermittent loss can be visible even when the most recent CU
        # arrived successfully. Two losses in three windows is an observable
        # symptom; it does not depend on the injected fault label.
        gap |= df.ev_recent_cu_losses.ge(2).to_numpy()
        return gap, silence, stale

    def predict_details(self, df):
        d = super().predict_details(df)
        pred = d["prediction"].copy()
        # Operational diagnosis is multilabel, not an assertion of origin.
        # Distinguish an unavailable collector from observed traffic silence.
        live = df.ev_sensor_available.eq(1).to_numpy() & df.ev_transit_sample.gt(0).to_numpy()
        d["symptom_cu_path"] = d["cu_gap"] & live
        d["symptom_sip_silence"] = d["transit_silence"]
        d["symptom_stale_window"] = d["stale_window"]
        d["symptom_evidence_gap"] = d["cu_gap"] & ~live
        # A normal-class rejection with no anomaly score is not a confirmed
        # incident alarm. Make this explicit as a separate review state.
        d["review"] = pred == "unknown"
        return d
