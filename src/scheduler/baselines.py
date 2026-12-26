"""Baseline schedulers: Round-Robin, Least-Loaded, Reactive Threshold, and Oracle."""

from __future__ import annotations

from typing import Dict, List, Optional

from src.common.models import NodeTelemetry, TaskState


class BaseScheduler:
    name: str = "base"

    def select_node_for_task(
        self, task: TaskState, nodes: Dict[str, NodeTelemetry], sim_time: float
    ) -> Optional[str]:
        raise NotImplementedError

    def plan_migrations(
        self,
        tasks: Dict[str, TaskState],
        nodes: Dict[str, NodeTelemetry],
        sim_time: float,
    ) -> List[tuple[str, str]]:
        """Return list of (task_id, target_node_id) migrations."""
        return []


class RoundRobinScheduler(BaseScheduler):
    name = "round_robin"

    def __init__(self) -> None:
        self._idx = 0

    def select_node_for_task(
        self, task: TaskState, nodes: Dict[str, NodeTelemetry], sim_time: float
    ) -> Optional[str]:
        alive_ids = sorted(nodes.keys())
        if not alive_ids:
            return None
        chosen = alive_ids[self._idx % len(alive_ids)]
        self._idx += 1
        return chosen


class LeastLoadedScheduler(BaseScheduler):
    name = "least_loaded"

    def select_node_for_task(
        self, task: TaskState, nodes: Dict[str, NodeTelemetry], sim_time: float
    ) -> Optional[str]:
        if not nodes:
            return None
        return min(nodes.keys(), key=lambda nid: (len(nodes[nid].running_task_ids), nodes[nid].cpu_usage_pct))


class ReactiveThresholdScheduler(LeastLoadedScheduler):
    name = "reactive_threshold"

    def __init__(self, battery_threshold_pct: float = 20.0) -> None:
        self.battery_threshold_pct = battery_threshold_pct

    def plan_migrations(
        self,
        tasks: Dict[str, TaskState],
        nodes: Dict[str, NodeTelemetry],
        sim_time: float,
    ) -> List[tuple[str, str]]:
        migrations: List[tuple[str, str]] = []
        healthy = [
            nid for nid, tel in nodes.items()
            if tel.battery_level_pct > self.battery_threshold_pct + 10.0
        ]
        if not healthy:
            return migrations

        for tid, tstate in tasks.items():
            if tstate.assigned_node and tstate.assigned_node in nodes:
                src_tel = nodes[tstate.assigned_node]
                if src_tel.battery_level_pct <= self.battery_threshold_pct:
                    target = min(healthy, key=lambda nid: len(nodes[nid].running_task_ids))
                    if target != tstate.assigned_node:
                        migrations.append((tid, target))
        return migrations


class OracleScheduler(LeastLoadedScheduler):
    """Simulation-only oracle with perfect knowledge of future node energy."""

    name = "oracle"

    def __init__(self, oracle_fn) -> None:
        self.oracle_fn = oracle_fn

    def plan_migrations(
        self,
        tasks: Dict[str, TaskState],
        nodes: Dict[str, NodeTelemetry],
        sim_time: float,
    ) -> List[tuple[str, str]]:
        migrations: List[tuple[str, str]] = []
        healthy = [
            nid for nid in nodes
            if self.oracle_fn(nid, sim_time, 60.0) > 5.0
        ]
        if not healthy:
            return migrations

        for tid, tstate in tasks.items():
            if tstate.assigned_node and tstate.assigned_node in nodes:
                if self.oracle_fn(tstate.assigned_node, sim_time, 30.0) <= 2.0:
                    target = max(healthy, key=lambda nid: self.oracle_fn(nid, sim_time, 60.0))
                    if target != tstate.assigned_node:
                        migrations.append((tid, target))
        return migrations
