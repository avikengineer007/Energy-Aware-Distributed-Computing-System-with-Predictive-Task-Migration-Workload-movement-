"""Predictive energy-aware scheduler with uncertainty, deadlines, transfer cost, and hysteresis."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from src.common.models import NodeTelemetry, TaskState
from src.forecast.models import BaseForecaster, EnergyForecast, MovingAverageForecaster
from src.scheduler.baselines import BaseScheduler


class PredictiveScheduler(BaseScheduler):
    name = "predictive"

    def __init__(
        self,
        forecaster: Optional[BaseForecaster] = None,
        horizon_s: float = 30.0,
        min_dwell_s: float = 15.0,
        hysteresis_wh: float = 2.5,
        max_tasks_per_node: int = 4,
    ) -> None:
        self.forecaster = forecaster or MovingAverageForecaster()
        self.horizon_s = horizon_s
        self.min_dwell_s = min_dwell_s
        self.hysteresis_wh = hysteresis_wh
        self.max_tasks_per_node = max_tasks_per_node
        self._last_moved_ts: Dict[str, float] = {}
        self.energy_history: Dict[str, List[float]] = {}
        self.net_w_history: Dict[str, List[float]] = {}

    def record_telemetry(self, nodes: Dict[str, NodeTelemetry]) -> None:
        for nid, tel in nodes.items():
            self.energy_history.setdefault(nid, []).append(tel.battery_energy_wh)
            self.net_w_history.setdefault(nid, []).append(tel.net_power_w())

    def _forecast(self, nid: str, tel: NodeTelemetry) -> EnergyForecast:
        e_hist = self.energy_history.get(nid, [tel.battery_energy_wh])
        n_hist = self.net_w_history.get(nid, [tel.net_power_w()])
        return self.forecaster.predict(e_hist, n_hist, self.horizon_s)

    def select_node_for_task(
        self, task: TaskState, nodes: Dict[str, NodeTelemetry], sim_time: float
    ) -> Optional[str]:
        candidates = [
            nid for nid, tel in nodes.items()
            if len(tel.running_task_ids) < self.max_tasks_per_node
        ]
        if not candidates:
            candidates = list(nodes.keys())
        if not candidates:
            return None

        def score(nid: str) -> float:
            tel = nodes[nid]
            fc = self._forecast(nid, tel)
            load_penalty = len(tel.running_task_ids) * 4.0 + (tel.cpu_usage_pct / 25.0)
            # Prefer higher conservative energy (lower bound) and lower load
            return fc.lower_wh - load_penalty

        return max(candidates, key=score)

    def plan_migrations(
        self,
        tasks: Dict[str, TaskState],
        nodes: Dict[str, NodeTelemetry],
        sim_time: float,
    ) -> List[tuple[str, str]]:
        migrations: List[tuple[str, str]] = []
        forecasts = {nid: self._forecast(nid, tel) for nid, tel in nodes.items()}

        healthy = [
            nid for nid, fc in forecasts.items()
            if fc.lower_wh > self.hysteresis_wh + 3.0
            and len(nodes[nid].running_task_ids) < self.max_tasks_per_node
        ]
        if not healthy:
            return migrations

        for tid, tstate in tasks.items():
            src = tstate.assigned_node
            if not src or src not in nodes:
                continue
            # Hysteresis: enforce minimum dwell time
            if sim_time - self._last_moved_ts.get(tid, -1e9) < self.min_dwell_s:
                continue

            src_fc = forecasts[src]
            rem_time = max(1.0, tstate.spec.deadline_ts - sim_time)
            # Trigger migration if conservative TTD < min(horizon, remaining deadline) or lower_wh <= 1.5
            at_risk = src_fc.time_to_depletion_s < min(self.horizon_s, rem_time) or src_fc.lower_wh <= 1.5
            if not at_risk:
                continue

            transfer_cost_penalty = tstate.spec.state_size_kb / 1024.0
            best_target = max(
                healthy,
                key=lambda nid: forecasts[nid].lower_wh - len(nodes[nid].running_task_ids) * 3.0 - transfer_cost_penalty,
            )
            if best_target != src and forecasts[best_target].lower_wh > src_fc.lower_wh + self.hysteresis_wh:
                migrations.append((tid, best_target))
                self._last_moved_ts[tid] = sim_time

        return migrations
