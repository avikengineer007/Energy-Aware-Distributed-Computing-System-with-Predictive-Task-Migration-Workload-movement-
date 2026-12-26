"""Stage 2 unit tests: EnergySimulator determinism and baseline schedulers."""

from src.common.models import NodeTelemetry, PowerSource, TaskSpec, TaskState
from src.scheduler.baselines import (
    LeastLoadedScheduler,
    OracleScheduler,
    ReactiveThresholdScheduler,
    RoundRobinScheduler,
)
from src.sim.energy import EnergyConfig, EnergySimulator


def test_energy_simulator_determinism_and_drain() -> None:
    cfg = EnergyConfig(power_source=PowerSource.BATTERY, battery_capacity_wh=10.0, initial_battery_wh=5.0, seed=7)
    s1 = EnergySimulator(cfg)
    s2 = EnergySimulator(cfg)

    for t in range(10):
        r1 = s1.step(t * 10.0, 10.0, cpu_usage_pct=50.0)
        r2 = s2.step(t * 10.0, 10.0, cpu_usage_pct=50.0)
        assert r1 == r2
    assert r1["battery_energy_wh"] < 5.0


def test_solar_simulator_charges_during_sun() -> None:
    cfg = EnergyConfig(
        power_source=PowerSource.SOLAR_BATTERY,
        battery_capacity_wh=50.0,
        initial_battery_wh=20.0,
        max_solar_w=20.0,
        cloud_prob=0.0,
        seed=1,
    )
    sim = EnergySimulator(cfg)
    # At solar_period_s / 4, sin(pi/2) == 1.0 -> max solar
    snap = sim.step(sim_time_s=75.0, dt_s=60.0, cpu_usage_pct=10.0)
    assert snap["charging_rate_w"] > snap["power_draw_w"]
    assert snap["battery_energy_wh"] > 20.0


def test_baseline_schedulers() -> None:
    nodes = {
        "n1": NodeTelemetry("n1", 0.0, 15.0, 7.5, 8.0, 0.0, 60.0, 45.0, ["t1"]),
        "n2": NodeTelemetry("n2", 0.0, 85.0, 42.5, 5.0, 10.0, 20.0, 40.0, []),
    }
    t1 = TaskState(spec=TaskSpec(task_id="t1"), assigned_node="n1")
    t2 = TaskState(spec=TaskSpec(task_id="t2"))

    rr = RoundRobinScheduler()
    assert rr.select_node_for_task(t2, nodes, 0.0) in {"n1", "n2"}

    ll = LeastLoadedScheduler()
    assert ll.select_node_for_task(t2, nodes, 0.0) == "n2"

    rt = ReactiveThresholdScheduler(battery_threshold_pct=20.0)
    migs = rt.plan_migrations({"t1": t1}, nodes, 0.0)
    assert migs == [("t1", "n2")]

    oracle = OracleScheduler(lambda nid, t, h: 40.0 if nid == "n2" else 1.0)
    assert oracle.plan_migrations({"t1": t1}, nodes, 0.0) == [("t1", "n2")]
