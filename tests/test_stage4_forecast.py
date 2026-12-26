"""Stage 4 unit tests: compare Persistence, Moving Average, and Gradient Boosting."""

import numpy as np

from src.common.models import PowerSource
from src.forecast.models import (
    GradientBoostingForecaster,
    MovingAverageForecaster,
    PersistenceForecaster,
)
from src.sim.energy import EnergyConfig, EnergySimulator


def test_forecaster_comparison_on_solar_trace() -> None:
    sim = EnergySimulator(EnergyConfig(power_source=PowerSource.SOLAR_BATTERY, seed=42))
    e_hist, n_hist = [], []
    X_train, y_train = [], []

    for step in range(120):
        snap = sim.step(step * 5.0, 5.0, cpu_usage_pct=40.0)
        net_w = snap["charging_rate_w"] - snap["power_draw_w"]
        if len(e_hist) >= 6:
            X_train.append(GradientBoostingForecaster._featurize(e_hist, n_hist))
            y_train.append(net_w)
        e_hist.append(snap["battery_energy_wh"])
        n_hist.append(net_w)

    gb = GradientBoostingForecaster()
    gb.fit(np.array(X_train[:80]), np.array(y_train[:80]))
    pers = PersistenceForecaster()
    ma = MovingAverageForecaster()

    errs = {"persistence": [], "moving_average": [], "gradient_boosting": []}
    for i in range(85, 115):
        actual_next_wh = e_hist[i + 1]
        for model in (pers, ma, gb):
            fc = model.predict(e_hist[: i + 1], n_hist[: i + 1], horizon_s=5.0)
            errs[model.name].append(abs(fc.predicted_energy_wh - actual_next_wh))

    assert np.mean(errs["gradient_boosting"]) < 0.5
    assert np.mean(errs["moving_average"]) < 0.5
    assert np.mean(errs["persistence"]) < 0.5
