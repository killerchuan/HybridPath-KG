from __future__ import annotations

import numpy as np

from .retrieval import RetrievalSignal

FEATURE_NAMES = ["prior_mean", "prior_min", "retrieval_posterior", "length_score"]


class PathScorer:
    """Transparent linear evidence scorer; weights can be hand-set or calibrated."""

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self.weights = weights or {
            "prior_mean": 0.45,
            "prior_min": 0.15,
            "retrieval_posterior": 0.30,
            "length_score": 0.10,
        }

    @staticmethod
    def feature_dict(
        relations: tuple[str, ...],
        prior: dict[str, float],
        retrieval: RetrievalSignal,
    ) -> dict[str, float]:
        values = [float(prior.get(r, 0.0)) for r in relations]
        return {
            "prior_mean": float(np.mean(values)),
            "prior_min": float(np.min(values)),
            "retrieval_posterior": float(retrieval.sequence_scores.get(relations, 0.0)),
            "length_score": 1.0 / np.sqrt(max(1, len(relations))),
        }

    def score(self, relations: tuple[str, ...], prior: dict[str, float], retrieval: RetrievalSignal) -> tuple[float, dict[str, float]]:
        features = self.feature_dict(relations, prior, retrieval)
        score = sum(self.weights[name] * features[name] for name in FEATURE_NAMES)
        return float(score), features


class LogisticCalibrator:
    """L2-regularized logistic regression fitted only on the calibration split."""

    def __init__(self, learning_rate: float = 0.18, iterations: int = 2500, l2: float = 0.08) -> None:
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.l2 = l2
        self.w = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self.b = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticCalibrator":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        positives = max(1.0, float(y.sum()))
        negatives = max(1.0, float(len(y) - y.sum()))
        # Balanced sample weights prevent the easy negative majority from dominating.
        sample_weight = np.where(y > 0.5, 0.5 / positives, 0.5 / negatives) * len(y)
        for _ in range(self.iterations):
            logits = X @ self.w + self.b
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            residual = (probs - y) * sample_weight
            grad_w = X.T @ residual / len(y) + self.l2 * self.w
            grad_b = float(residual.mean())
            self.w -= self.learning_rate * grad_w
            self.b -= self.learning_rate * grad_b
        return self

    def predict_logit(self, features: dict[str, float]) -> float:
        vector = np.asarray([features[name] for name in FEATURE_NAMES], dtype=np.float64)
        return float(self.b + vector @ self.w)

    def predict_proba(self, features: dict[str, float]) -> float:
        return float(1.0 / (1.0 + np.exp(-np.clip(self.predict_logit(features), -30, 30))))

    def as_scorer(self) -> "CalibratedPathScorer":
        return CalibratedPathScorer(self)

    def info(self) -> dict:
        return {"bias": self.b, "weights": {name: float(w) for name, w in zip(FEATURE_NAMES, self.w)}}

    @classmethod
    def from_info(cls, info: dict) -> "LogisticCalibrator":
        obj = cls()
        obj.b = float(info["bias"])
        obj.w = np.asarray([float(info["weights"][name]) for name in FEATURE_NAMES], dtype=np.float64)
        return obj


class CalibratedPathScorer(PathScorer):
    def __init__(self, calibrator: LogisticCalibrator) -> None:
        super().__init__()
        self.calibrator = calibrator

    def score(self, relations: tuple[str, ...], prior: dict[str, float], retrieval: RetrievalSignal) -> tuple[float, dict[str, float]]:
        features = self.feature_dict(relations, prior, retrieval)
        return self.calibrator.predict_logit(features), features
