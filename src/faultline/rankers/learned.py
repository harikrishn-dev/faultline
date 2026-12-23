"""Service-level feature extraction and learned rankers (Logistic Regression & GBDT, LOSO)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from faultline.ingest.schema import IncidentCase
from faultline.onset.cusum import OnsetDistribution
from faultline.rankers.base import (
    ERROR_LOG_PATTERN,
    AlertCountRanker,
    BaroIQRRanker,
    BaseRanker,
    NSigmaRanker,
    RankingResult,
    resolve_onset_s,
    sort_service_scores,
)

FEATURE_NAMES: list[str] = [
    "baro_iqr_score",
    "baro_iqr_rel_max",
    "n_sigma_score",
    "n_sigma_rel_max",
    "alert_count_score",
    "graph_ppr_score",
    "cpu_z",
    "mem_z",
    "latency_ratio",
    "error_delta",
    "disk_or_socket_z",
    "log_error_count",
    "log_error_ratio",
    "trace_err_rate",
    "has_logs",
    "has_traces",
]


def _series_robust_z(pre: np.ndarray, post: np.ndarray) -> float:
    pre = pre[np.isfinite(pre)]
    post = post[np.isfinite(post)]
    if len(pre) < 3 or len(post) < 1:
        return 0.0
    med = float(np.median(pre))
    q75, q25 = np.percentile(pre, [75, 25])
    scale = float(q75 - q25)
    if scale < 1e-9:
        scale = float(np.median(np.abs(pre - med))) * 1.4826
    if scale < 1e-9:
        scale = float(np.std(pre))
    if scale < 1e-9:
        return 10.0 if float(np.max(np.abs(post - med))) > 1e-6 else 0.0
    return float(min(np.max(np.abs(post - med)) / scale, 100.0))


def extract_service_features(
    case: IncidentCase,
    onset: float | OnsetDistribution,
) -> tuple[list[str], np.ndarray]:
    """Extract service-order-invariant and service-name-invariant feature matrix (N_services, D)."""
    onset_s = resolve_onset_s(onset)
    times = case.metrics["time"].to_numpy(dtype=np.float64)
    pre_mask = times < onset_s
    post_mask = times >= onset_s

    baro_res = BaroIQRRanker().rank(case, onset_s)
    nsig_res = NSigmaRanker().rank(case, onset_s)
    alert_res = AlertCountRanker().rank(case, onset_s)
    from faultline.graph.ppr import GraphPPRRanker
    graph_res = GraphPPRRanker().rank(case, onset_s)

    baro_map = {s.service: s.score for s in baro_res.scores}
    nsig_map = {s.service: s.score for s in nsig_res.scores}
    alert_map = {s.service: s.score for s in alert_res.scores}
    graph_map = {s.service: s.score for s in graph_res.scores}

    max_baro = max(baro_map.values(), default=1.0) or 1.0
    max_nsig = max(nsig_map.values(), default=1.0) or 1.0

    # Precompute log stats
    pre_dur = max(1.0, float(onset_s - case.time_start_s))
    post_dur = max(1.0, float(case.time_end_s - onset_s))
    pre_err_logs: dict[str, int] = {}
    post_err_logs: dict[str, int] = {}
    if case.has_logs and case.logs is not None:
        ckey = f"_err_logs_{id(case.logs)}"
        err_df = case.metadata.get(ckey)
        if err_df is None:
            is_err = case.logs["message"].astype(str).str.contains(ERROR_LOG_PATTERN, regex=True, na=False)
            err_df = case.logs.loc[is_err, ["timestamp", "service"]]
            case.metadata[ckey] = err_df
        if not err_df.empty:
            pre_err_logs = err_df[err_df["timestamp"] < onset_s]["service"].value_counts().to_dict()
            post_err_logs = err_df[err_df["timestamp"] >= onset_s]["service"].value_counts().to_dict()

    # Precompute trace error rate post-onset
    trace_err_map: dict[str, float] = {}
    if case.has_traces and case.traces is not None:
        post_tr = case.traces[case.traces["timestamp"] >= onset_s]
        if not post_tr.empty:
            trace_err_map = (
                post_tr.assign(is_err=(post_tr["status_code"] != 0).astype(float))
                .groupby("service")["is_err"]
                .mean()
                .to_dict()
            )

    services = sorted(case.services)
    rows: list[list[float]] = []

    for svc in services:
        cpu_z = 0.0
        mem_z = 0.0
        lat_ratio = 1.0
        err_delta = 0.0
        disk_sock_z = 0.0

        for col in case.metric_map.get(svc, []):
            metric_name = col.split("_", 1)[1].lower() if "_" in col else col.lower()
            arr = case.metrics[col].to_numpy(dtype=np.float64)
            pre = arr[pre_mask]
            post = arr[post_mask]
            z = _series_robust_z(pre, post)

            if "cpu" in metric_name:
                cpu_z = max(cpu_z, z)
            elif "mem" in metric_name:
                mem_z = max(mem_z, z)
            elif "latency" in metric_name:
                pre_f = pre[np.isfinite(pre)]
                post_f = post[np.isfinite(post)]
                if len(pre_f) and len(post_f):
                    ratio = float(np.percentile(post_f, 95)) / max(float(np.percentile(pre_f, 95)), 1e-6)
                    lat_ratio = max(lat_ratio, min(ratio, 50.0))
            elif "error" in metric_name:
                pre_f = pre[np.isfinite(pre)]
                post_f = post[np.isfinite(post)]
                if len(pre_f) and len(post_f):
                    err_delta = max(err_delta, float(np.mean(post_f) - np.mean(pre_f)))
            elif "disk" in metric_name or "socket" in metric_name:
                disk_sock_z = max(disk_sock_z, z)

        p_cnt = float(post_err_logs.get(svc, 0))
        pr_rate = float(pre_err_logs.get(svc, 0)) / pre_dur
        po_rate = p_cnt / post_dur
        log_ratio = min(po_rate / max(pr_rate, 1e-4), 50.0) if p_cnt > 0 else 0.0

        b_val = min(baro_map.get(svc, 0.0), 100.0)
        n_val = min(nsig_map.get(svc, 0.0), 100.0)

        rows.append(
            [
                b_val,
                b_val / max_baro,
                n_val,
                n_val / max_nsig,
                min(alert_map.get(svc, 0.0), 50.0),
                graph_map.get(svc, 0.0),
                cpu_z,
                mem_z,
                lat_ratio,
                min(max(err_delta, -10.0), 100.0),
                disk_sock_z,
                float(np.log1p(p_cnt)),
                log_ratio,
                float(trace_err_map.get(svc, 0.0)),
                1.0 if case.has_logs else 0.0,
                1.0 if case.has_traces else 0.0,
            ]
        )

    X = np.asarray(rows, dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=100.0, neginf=-10.0)
    return services, X


class LearnedRanker(BaseRanker):
    """Per-service supervised ranker (Logistic Regression or HistGradientBoosting) trained LOSO."""

    def __init__(
        self,
        model_type: Literal["logreg", "gbdt"] = "logreg",
        seed: int = 42,
    ) -> None:
        self.model_type = model_type
        self.seed = seed
        self.name = f"learned_{model_type}"
        self._model: Pipeline | HistGradientBoostingClassifier | None = None
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> LearnedRanker:
        if len(X) == 0 or len(np.unique(y)) < 2:
            self._fitted = False
            return self
        if self.model_type == "logreg":
            self._model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=500,
                            random_state=self.seed,
                            C=0.5,
                        ),
                    ),
                ]
            )
            self._model.fit(X, y)
        else:
            self._model = HistGradientBoostingClassifier(
                max_depth=4,
                learning_rate=0.05,
                max_iter=100,
                random_state=self.seed,
                class_weight="balanced",
            )
            self._model.fit(X, y)
        self._fitted = True
        return self

    def rank(self, case: IncidentCase, onset: float | OnsetDistribution) -> RankingResult:
        onset_s = resolve_onset_s(onset)
        services, X = extract_service_features(case, onset_s)
        if not self._fitted or self._model is None or len(services) == 0:
            # Unfitted fallback: return relative BARO-IQR score
            score_map = {svc: float(X[i, 1]) for i, svc in enumerate(services)}
            return RankingResult(
                method=self.name,
                onset_s=onset_s,
                scores=sort_service_scores(score_map),
                metadata={"fitted": False, "fallback_used": "baro_iqr_unfitted"},
            )

        probs = self._model.predict_proba(X)[:, 1]
        score_map = {svc: float(probs[i]) for i, svc in enumerate(services)}
        comp_map = {
            svc: {
                f"{self.model_type}_prob": float(probs[i]),
                "baro_rel": float(X[i, 1]),
                "graph_ppr": float(X[i, 5]),
            }
            for i, svc in enumerate(services)
        }
        return RankingResult(
            method=self.name,
            onset_s=onset_s,
            scores=sort_service_scores(score_map, comp_map),
            metadata={"fitted": True, "model_type": self.model_type},
        )
