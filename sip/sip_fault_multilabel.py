"""Independent attack/fault heads with explicit uncertainty and alarm path.

Binary heads are supervised on synthetic causes. TICD reference is learned
from normal observations only. Scores are not posterior probabilities.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from sip_fault_detector import CLASSES, CONSENSUS
from sip_fault_diagnosis import EvidenceAttributor
from sip_fault_cascade import OPEN_FEATURES


def combine_states(attack, fault, alarm):
    """-1 = unresolved, 0 = negative evidence, 1 = positive evidence.

    Keep partial results separately; an unresolved head cannot establish a
    four-way cause. A positive alarm never becomes a normal diagnosis.
    """
    a, f = np.asarray(attack), np.asarray(fault)
    pred = np.full(a.shape, "unknown", dtype=object)
    pred[(a == 0) & (f == 0) & ~np.asarray(alarm, bool)] = "normal"
    pred[(a == 1) & (f == 0)] = "attack"
    pred[(a == 0) & (f == 1)] = "fault"
    pred[(a == 1) & (f == 1)] = "mixed"
    return pred


class MultiLabelDetector:
    def __init__(self, seed=42, use_ticd=True, use_open=True, use_availability=True):
        self.seed = seed
        self.use_ticd = use_ticd
        self.use_open = use_open
        self.use_availability = use_availability
        self.features = EvidenceAttributor(seed=seed, use_ticd=use_ticd)
        self.heads = [HistGradientBoostingClassifier(
            random_state=seed, max_iter=160, max_leaf_nodes=15,
            min_samples_leaf=25, l2_regularization=2, early_stopping=False)
            for _ in range(2)]
        self.open = IsolationForest(n_estimators=120, max_samples=512,
                                    random_state=seed, n_jobs=2)
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.thresholds = np.array([.5, .5])
        self.margin = 0.
        self.open_threshold = np.inf
        self.alarm_threshold = np.inf

    def _open_matrix(self, df, fit=False):
        x = df.loc[:, list(OPEN_FEATURES)].replace([np.inf,-np.inf],np.nan)
        v = self.imputer.fit_transform(x) if fit else self.imputer.transform(x)
        return np.column_stack((v,x.isna().to_numpy(dtype=float)))

    @staticmethod
    def targets(df):
        y = df.loc[:,["is_attack","is_fault"]].to_numpy(dtype=int)
        expected = np.select(
            [(y[:,0]==1)&(y[:,1]==1),y[:,0]==1,y[:,1]==1],
            ["mixed","attack","fault"],default="normal")
        if not np.isin(y,[0,1]).all() or not np.array_equal(
            expected,df.incident_class.to_numpy()):
            raise ValueError("Inconsistent labels")
        return y

    def fit(self, train):
        y = self.targets(train)
        normal = train.loc[(y==0).all(axis=1)]
        if self.use_ticd:
            feat = self.features
            x = feat._observations(normal)
            ref = x.sample(n=min(1200,len(x)),random_state=self.seed)
            feat.ticd.fit(ref.assign(is_anomaly=0))
            feat.consensus_scale = np.maximum(
                np.nanstd(x.loc[:,CONSENSUS].to_numpy(dtype=float),axis=0),1e-6)
            raw = feat._components(x)
            feat.component_low = np.percentile(raw,1,axis=0)
            feat.component_range = np.maximum(
                np.percentile(raw,99,axis=0)-feat.component_low,1e-6)
        X = self.features._matrix(train)
        for i, head in enumerate(self.heads):
            if len(np.unique(y[:,i])) != 2:
                raise ValueError("Each head requires positive and negative training cases")
            head.fit(X,y[:,i],sample_weight=compute_sample_weight("balanced",y[:,i]))
        self.open.fit(self._open_matrix(normal,fit=True))
        return self

    def scores(self, df):
        X = self.features._matrix(df)
        return np.column_stack([h.predict_proba(X)[:,1] for h in self.heads])

    def open_score(self, df):
        return -self.open.score_samples(self._open_matrix(df))

    def hard_flags(self, df):
        gap = (df.cu_staleness.ge(2) | df.ev_recent_cu_losses.ge(2)).to_numpy()
        silence = (df.ev_sensor_available.eq(1) & df.ev_transit_sample.eq(0)).to_numpy()
        stale = df.ev_window_age.ge(2).to_numpy()
        return gap | silence | stale

    def _alarm_parts(self, df, p=None):
        if p is None:
            p = self.scores(df)
        hard = self.hard_flags(df) if self.use_availability else np.zeros(len(df),bool)
        score = p.max(axis=1)
        if self.use_open:
            # Relative to a frozen normal-reference score; no test scaling.
            relative = np.clip(self.open_score(df)/max(self.open_threshold,1e-9)*.5,0,1)
            score = np.maximum(score,relative)
        return score,hard

    def _states(self,p,thresholds=None,margin=None):
        t = self.thresholds if thresholds is None else np.asarray(thresholds)
        m = self.margin if margin is None else margin
        return np.where(p>=t+m,1,np.where(p<t-m,0,-1))

    def calibrate(self, validation, target_fpr=.01, max_fault_security_rate=.05):
        """One validation set only; test scores are never used for tuning.

        1. Allocate normal-validation alarm budget including hard alerts.
        2. Optimize four-way F1 over a fixed threshold/margin grid with a
           fault-only false security attribution constraint when feasible.
        Unknown contributes no true-positive credit.
        """
        y = validation.incident_class.to_numpy()
        self.targets(validation)
        if set(y)!=set(CLASSES):
            raise ValueError("Validation must include all four classes")
        norm = y=="normal"
        p = self.scores(validation)
        self.open_threshold = float(np.quantile(self.open_score(validation.loc[norm]),.995,method="higher"))
        score,hard = self._alarm_parts(validation,p)
        budget = int(np.floor(target_fpr*norm.sum()))-int((hard&norm).sum())
        values = np.sort(score[norm&~hard])[::-1]
        self.alarm_threshold = (np.inf if budget<0 else -np.inf if budget>=len(values)
                                else float(values[budget]))
        alarm = hard | (score>self.alarm_threshold)
        self.validation_alarm_fpr = float(alarm[norm].mean())
        self.alarm_budget_feasible = bool(budget>=0)
        best = None
        # Encode labels to compute macro F1 from counts, avoiding repeated
        # string-based sklearn calls on the full validation dataset.
        yidx = np.array([CLASSES.index(c) for c in y])
        support = np.bincount(yidx,minlength=4)
        for a in (.2,.35,.5,.65,.8,.9,.95):
            for f in (.2,.35,.5,.65,.8,.9,.95):
                for margin in (0.,.025,.05):
                    states = self._states(p,[a,f],margin)
                    pred = combine_states(states[:,0],states[:,1],alarm)
                    idx = np.full(len(y),4,dtype=int)
                    for i,c in enumerate(CLASSES):
                        idx[pred==c]=i
                    tp = np.bincount(yidx[idx==yidx],minlength=4)
                    counts = np.bincount(idx,minlength=5)[:4]
                    macro = float(np.mean(2*tp/np.maximum(support+counts,1)))
                    false_security = float((states[y=="fault",0]==1).mean())
                    feasible = false_security<=max_fault_security_rate
                    coverage = float((idx!=4).mean())
                    key = (feasible,macro if feasible else -false_security,
                           macro,coverage)
                    if best is None or key>best[0]:
                        best=(key,a,f,margin,false_security,coverage)
        _,a,f,self.margin,rate,coverage=best
        self.thresholds=np.array([a,f])
        self.validation_security_constraint_feasible=bool(best[0][0])
        self.validation_fault_security_rate=rate
        self.validation_coverage=coverage
        return self

    def predict_details(self, df):
        p = self.scores(df)
        score,hard = self._alarm_parts(df,p)
        alarm = hard | (score>self.alarm_threshold)
        states = self._states(p)
        pred = combine_states(states[:,0],states[:,1],alarm)
        # Alarm budget concerns the separate anomaly channel. Any positive
        # cause decision is also an operational alert; report both FPRs.
        operational = alarm | (states==1).any(axis=1)
        pred[(pred=="normal")&operational]="unknown"
        return dict(prediction=pred,alarm=operational,matched_alarm=alarm,
                    attack_state=states[:,0],fault_state=states[:,1],
                    attack_score=p[:,0],fault_score=p[:,1],
                    anomaly_score=score,hard_alert=hard)

    def predict(self, df):
        return self.predict_details(df)["prediction"]
