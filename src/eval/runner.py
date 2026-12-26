"""Multi-seed cluster evaluation runner (SIMULATED) comparing baselines and PredictiveScheduler."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from src.common.models import Checkpoint, NodeTelemetry, PowerSource, TaskSpec, TaskState, TaskStatus
from src.coordinator.migration import MigrationManager
from src.forecast.models import GradientBoostingForecaster
from src.scheduler.baselines import (
    BaseScheduler,
    LeastLoadedScheduler,
    OracleScheduler,
    ReactiveThresholdScheduler,
    RoundRobinScheduler,
)
from src.scheduler.predictive import PredictiveScheduler
from src.sim.energy import EnergyConfig, EnergySimulator


@dataclass
class SimMetrics:
    scheduler: str
    seed: int
    tasks_completed: int
    deadline_misses: int
    energy_per_task_wh: float
    wasted_work_units: float
    migration_count: int
    migration_bytes: int
    node_downtime_s: float
    forecast_mae_wh: float


def run_simulation(
    scheduler_name: str,
    seed: int = 42,
    duration_s: float = 300.0,
    dt_s: float = 5.0,
    inject_partition: bool = True,
) -> SimMetrics:
    """Run a single deterministic simulated cluster episode."""
    rng = random.Random(seed)
    # 6-node heterogeneous cluster: 1 mains, 3 solar+battery, 2 battery-only
    node_configs = {
        "mains-1": EnergyConfig(PowerSource.MAINS, battery_capacity_wh=100.0, seed=seed + 1),
        "solar-1": EnergyConfig(PowerSource.SOLAR_BATTERY, battery_capacity_wh=30.0, initial_battery_wh=15.0, seed=seed + 2),
        "solar-2": EnergyConfig(PowerSource.SOLAR_BATTERY, battery_capacity_wh=30.0, initial_battery_wh=12.0, seed=seed + 3),
        "solar-3": EnergyConfig(PowerSource.SOLAR_BATTERY, battery_capacity_wh=30.0, initial_battery_wh=18.0, seed=seed + 4),
        "batt-1": EnergyConfig(PowerSource.BATTERY, battery_capacity_wh=20.0, initial_battery_wh=8.0, sudden_loss_prob=0.01, seed=seed + 5),
        "batt-2": EnergyConfig(PowerSource.BATTERY, battery_capacity_wh=20.0, initial_battery_wh=10.0, sudden_loss_prob=0.01, seed=seed + 6),
    }
    sims = {nid: EnergySimulator(cfg) for nid, cfg in node_configs.items()}

    if scheduler_name == "round_robin":
        sched: BaseScheduler = RoundRobinScheduler()
    elif scheduler_name == "least_loaded":
        sched = LeastLoadedScheduler()
    elif scheduler_name == "reactive_threshold":
        sched = ReactiveThresholdScheduler(battery_threshold_pct=20.0)
    elif scheduler_name == "oracle":
        sched = OracleScheduler(lambda nid, t, h: sims[nid].peek_future_energy_wh(t, h, 40.0))
    elif scheduler_name == "predictive":
        sched = PredictiveScheduler(forecaster=GradientBoostingForecaster(), horizon_s=30.0)
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")

    mig_mgr = MigrationManager()
    tasks: Dict[str, TaskState] = {}
    total_energy_wh = 0.0
    wasted_work = 0.0
    downtime_s = 0.0
    forecast_errors: List[float] = []
    prev_preds: Dict[str, float] = {}

    n_steps = int(duration_s / dt_s)
    for step in range(n_steps):
        sim_t = step * dt_s

        # Inject new tasks periodically
        if step % 2 == 0 and len(tasks) < 40:
            spec = TaskSpec(
                task_id=f"task-{step}",
                cpu_cost=rng.uniform(12.0, 28.0),
                memory_mb=128,
                state_size_kb=rng.choice([32, 64, 128]),
                created_ts=sim_t,
                deadline_ts=sim_t + rng.uniform(45.0, 90.0),
            )
            tasks[spec.task_id] = TaskState(spec=spec)

        # Simulate transient network partition on batt-2 between t=100..120
        partitioned = {"batt-2"} if (inject_partition and 100.0 <= sim_t < 120.0) else set()

        # Step energy & build telemetry
        nodes_tel: Dict[str, NodeTelemetry] = {}
        for nid, sim in sims.items():
            running_ids = [
                tid for tid, ts in tasks.items()
                if ts.assigned_node == nid and ts.status == TaskStatus.RUNNING
            ]
            cpu_pct = min(100.0, len(running_ids) * 28.0)
            snap = sim.step(sim_t, dt_s, cpu_pct)
            total_energy_wh += snap["power_draw_w"] * (dt_s / 3600.0)
            if not snap["alive"]:
                downtime_s += dt_s
                continue
            if nid in partitioned:
                continue
            if nid in prev_preds:
                forecast_errors.append(abs(prev_preds[nid] - snap["battery_energy_wh"]))
            nodes_tel[nid] = NodeTelemetry(
                node_id=nid,
                timestamp=sim_t,
                battery_level_pct=snap["battery_level_pct"],
                battery_energy_wh=snap["battery_energy_wh"],
                power_draw_w=snap["power_draw_w"],
                charging_rate_w=snap["charging_rate_w"],
                cpu_usage_pct=cpu_pct,
                temperature_c=snap["temperature_c"],
                running_task_ids=running_ids,
            )

        if isinstance(sched, PredictiveScheduler):
            sched.record_telemetry(nodes_tel)
            for nid, tel in nodes_tel.items():
                prev_preds[nid] = sched._forecast(nid, tel).predicted_energy_wh

        # Place pending tasks
        for tid, ts in tasks.items():
            if ts.status == TaskStatus.PENDING:
                target = sched.select_node_for_task(ts, nodes_tel, sim_t)
                if target and target in nodes_tel:
                    ts.assigned_node = target
                    ts.transition(TaskStatus.RUNNING)

        # Plan & execute migrations
        for tid, target in sched.plan_migrations(tasks, nodes_tel, sim_t):
            ts = tasks[tid]
            if ts.status != TaskStatus.RUNNING:
                continue
            res = mig_mgr.migrate(
                ts,
                target,
                checkpoint_fn=lambda s, t, a: (
                    Checkpoint(t, a, seq=step, progress=ts.progress, payload=b"cp")
                    if sims[s].alive and s not in partitioned
                    else None
                ),
                restore_fn=lambda d, tstate, cp: sims[d].alive and d not in partitioned,
                cancel_fn=lambda s, t, a: None,
            )
            wasted_work += res.wasted_progress * ts.spec.cpu_cost

        # Advance running tasks
        for tid, ts in tasks.items():
            if ts.status != TaskStatus.RUNNING or not ts.assigned_node:
                continue
            if not sims[ts.assigned_node].alive:
                # Node died; lose progress since last checkpoint
                cp_prog = ts.latest_checkpoint.progress if ts.latest_checkpoint else 0.0
                wasted_work += max(0.0, ts.progress - cp_prog) * ts.spec.cpu_cost
                ts.progress = cp_prog
                ts.transition(TaskStatus.FAILED)
                ts.transition(TaskStatus.PENDING)
                ts.assigned_node = None
                continue

            if sim_t > ts.spec.deadline_ts:
                ts.transition(TaskStatus.DEADLINE_MISSED)
                continue

            # Progress increment
            ts.progress = min(1.0, ts.progress + (dt_s * 1.5) / ts.spec.cpu_cost)
            if step % 3 == 0:
                ts.latest_checkpoint = Checkpoint(tid, ts.attempt_id, seq=step, progress=ts.progress, payload=b"cp")
            if ts.progress >= 1.0:
                mig_mgr.commit_result(ts, ts.attempt_id, b"done", sim_t)

    completed = sum(1 for ts in tasks.values() if ts.status == TaskStatus.COMPLETED)
    misses = sum(1 for ts in tasks.values() if ts.status == TaskStatus.DEADLINE_MISSED)
    return SimMetrics(
        scheduler=scheduler_name,
        seed=seed,
        tasks_completed=completed,
        deadline_misses=misses,
        energy_per_task_wh=total_energy_wh / max(1, completed),
        wasted_work_units=wasted_work,
        migration_count=mig_mgr.migration_count,
        migration_bytes=mig_mgr.total_bytes_transferred,
        node_downtime_s=downtime_s,
        forecast_mae_wh=float(np.mean(forecast_errors)) if forecast_errors else 0.0,
    )


def run_benchmark(seeds: List[int] = [1, 2, 3]) -> Dict[str, Dict[str, float]]:
    schedulers = ["round_robin", "least_loaded", "reactive_threshold", "predictive", "oracle"]
    summary: Dict[str, Dict[str, float]] = {}
    for name in schedulers:
        runs = [run_simulation(name, seed=s) for s in seeds]
        summary[name] = {
            "tasks_completed": float(np.mean([r.tasks_completed for r in runs])),
            "deadline_misses": float(np.mean([r.deadline_misses for r in runs])),
            "energy_per_task_wh": float(np.mean([r.energy_per_task_wh for r in runs])),
            "wasted_work_units": float(np.mean([r.wasted_work_units for r in runs])),
            "migration_count": float(np.mean([r.migration_count for r in runs])),
            "node_downtime_s": float(np.mean([r.node_downtime_s for r in runs])),
            "forecast_mae_wh": float(np.mean([r.forecast_mae_wh for r in runs])),
        }
    return summary


if __name__ == "__main__":
    print("=== SIMULATED MULTI-SEED EVALUATION ===")
    res = run_benchmark([1, 2, 3])
    for name, m in res.items():
        print(
            f"{name:20s} | completed={m['tasks_completed']:4.1f} | misses={m['deadline_misses']:4.1f} "
            f"| Wh/task={m['energy_per_task_wh']:5.3f} | wasted={m['wasted_work_units']:5.2f} "
            f"| migs={m['migration_count']:4.1f} | downtime={m['node_downtime_s']:5.1f}s "
            f"| MAE={m['forecast_mae_wh']:5.3f}Wh"
        )
