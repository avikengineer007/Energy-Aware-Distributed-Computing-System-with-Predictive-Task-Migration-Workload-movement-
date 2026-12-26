"""Stage 5 unit tests: PredictiveScheduler with hysteresis and uncertainty."""

from src.common.models import NodeTelemetry, TaskSpec, TaskState, TaskStatus
from src.scheduler.predictive import PredictiveScheduler


def test_predictive_scheduler_migrates_at_risk_and_respects_hysteresis() -> None:
    sched = PredictiveScheduler(horizon_s=30.0, min_dwell_s=20.0, hysteresis_wh=2.5)
    nodes = {
        "n1": NodeTelemetry("n1", 10.0, 6.0, 1.2, 12.0, 0.0, 50.0, 45.0, ["t1"]),
        "n2": NodeTelemetry("n2", 10.0, 80.0, 40.0, 5.0, 10.0, 10.0, 38.0, []),
    }
    sched.record_telemetry(nodes)

    t1 = TaskState(spec=TaskSpec(task_id="t1", created_ts=0.0, deadline_ts=60.0), assigned_node="n1", status=TaskStatus.RUNNING)
    migs = sched.plan_migrations({"t1": t1}, nodes, sim_time=10.0)
    assert migs == [("t1", "n2")]

    # Immediate second check within min_dwell_s must NOT bounce
    t1.assigned_node = "n2"
    migs2 = sched.plan_migrations({"t1": t1}, nodes, sim_time=15.0)
    assert migs2 == []
