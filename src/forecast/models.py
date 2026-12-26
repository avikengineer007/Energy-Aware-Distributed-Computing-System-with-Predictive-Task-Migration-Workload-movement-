"""Energy availability and time-to-depletion forecasting models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple
import numpy as np


@dataclass
class EnergyForecast:
    predicted_energy_wh: float
    lower_wh: float
    upper_wh: float
    time_to_depletion_s: float  # inf if net charging or mains
    uncertainty_wh: float


class BaseForecaster:
    name: str = "base"

    def predict(
        self,
        history_energy_wh: Sequence[float],
        history_net_w: Sequence[float],
        horizon_s: float,
        dt_s: float = 5.0,
    ) -> EnergyForecast:
        raise NotImplementedError


class PersistenceForecaster(BaseForecaster):
    name = "persistence"

    def predict(
        self,
        history_energy_wh: Sequence[float],
        history_net_w: Sequence[float],
        horizon_s: float,
        dt_s: float = 5.0,
    ) -> EnergyForecast:
        curr_wh = history_energy_wh[-1] if history_energy_wh else 0.0
        net_w = history_net_w[-1] if history_net_w else 0.0
        pred_wh = max(0.0, curr_wh + net_w * (horizon_s / 3600.0))
        ttd = (curr_wh / (-net_w)) * 3600.0 if net_w < -1e-6 else float("inf")
        unc = abs(net_w) * (horizon_s / 3600.0) * 0.25 + 0.5
        return EnergyForecast(pred_wh, max(0.0, pred_wh - unc), pred_wh + unc, ttd, unc)


class MovingAverageForecaster(BaseForecaster):
    name = "moving_average"

    def __init__(self, window: int = 6) -> None:
        self.window = window

    def predict(
        self,
        history_energy_wh: Sequence[float],
        history_net_w: Sequence[float],
        horizon_s: float,
        dt_s: float = 5.0,
    ) -> EnergyForecast:
        curr_wh = history_energy_wh[-1] if history_energy_wh else 0.0
        recent = list(history_net_w[-self.window :]) if history_net_w else [0.0]
        mean_net = float(np.mean(recent))
        std_net = float(np.std(recent)) if len(recent) > 1 else 1.0
        pred_wh = max(0.0, curr_wh + mean_net * (horizon_s / 3600.0))
        ttd = (curr_wh / (-mean_net)) * 3600.0 if mean_net < -1e-6 else float("inf")
        unc = max(0.3, std_net * (horizon_s / 3600.0) * 1.645)
        return EnergyForecast(pred_wh, max(0.0, pred_wh - unc), pred_wh + unc, ttd, unc)


class _DecisionStump:
    def __init__(self) -> None:
        self.feature_idx: int = 0
        self.threshold: float = 0.0
        self.left_val: float = 0.0
        self.right_val: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        best_loss = float("inf")
        n_samples, n_features = X.shape
        for f in range(n_features):
            vals = np.unique(X[:, f])
            if len(vals) > 12:
                vals = np.quantile(X[:, f], np.linspace(0.1, 0.9, 9))
            for thr in vals:
                left = y[X[:, f] <= thr]
                right = y[X[:, f] > thr]
                if len(left) == 0 or len(right) == 0:
                    continue
                l_val = float(np.mean(left))
                r_val = float(np.mean(right))
                loss = float(np.sum((left - l_val) ** 2) + np.sum((right - r_val) ** 2))
                if loss < best_loss:
                    best_loss = loss
                    self.feature_idx = f
                    self.threshold = float(thr)
                    self.left_val = l_val
                    self.right_val = r_val

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(X[:, self.feature_idx] <= self.threshold, self.left_val, self.right_val)


class GradientBoostingForecaster(BaseForecaster):
    """Lightweight Gradient Boosted Stump Regressor for net-power forecasting."""

    name = "gradient_boosting"

    def __init__(self, n_estimators: int = 25, learning_rate: float = 0.15) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.base_pred: float = 0.0
        self.stumps: List[_DecisionStump] = []
        self.residual_std: float = 1.0
        self._fitted = False

    @staticmethod
    def _featurize(history_energy_wh: Sequence[float], history_net_w: Sequence[float]) -> np.ndarray:
        e = history_energy_wh[-1] if history_energy_wh else 0.0
        n1 = history_net_w[-1] if len(history_net_w) >= 1 else 0.0
        n3 = float(np.mean(history_net_w[-3:])) if history_net_w else 0.0
        n6 = float(np.mean(history_net_w[-6:])) if history_net_w else 0.0
        slope = n1 - (history_net_w[-2] if len(history_net_w) >= 2 else n1)
        return np.array([e, n1, n3, n6, slope], dtype=float)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.base_pred = float(np.mean(y))
        pred = np.full_like(y, self.base_pred, dtype=float)
        self.stumps = []
        for _ in range(self.n_estimators):
            resid = y - pred
            stump = _DecisionStump()
            stump.fit(X, resid)
            pred += self.learning_rate * stump.predict(X)
            self.stumps.append(stump)
        self.residual_std = max(0.25, float(np.std(y - pred)))
        self._fitted = True

    def predict(
        self,
        history_energy_wh: Sequence[float],
        history_net_w: Sequence[float],
        horizon_s: float,
        dt_s: float = 5.0,
    ) -> EnergyForecast:
        curr_wh = history_energy_wh[-1] if history_energy_wh else 0.0
        if not self._fitted:
            return MovingAverageForecaster().predict(history_energy_wh, history_net_w, horizon_s, dt_s)

        feat = self._featurize(history_energy_wh, history_net_w).reshape(1, -1)
        pred_net_w = self.base_pred + sum(self.learning_rate * float(s.predict(feat)[0]) for s in self.stumps)
        pred_wh = max(0.0, curr_wh + pred_net_w * (horizon_s / 3600.0))
        ttd = (curr_wh / (-pred_net_w)) * 3600.0 if pred_net_w < -1e-6 else float("inf")
        unc = self.residual_std * (horizon_s / 3600.0) * 1.645
        return EnergyForecast(pred_wh, max(0.0, pred_wh - unc), pred_wh + unc, ttd, unc)
