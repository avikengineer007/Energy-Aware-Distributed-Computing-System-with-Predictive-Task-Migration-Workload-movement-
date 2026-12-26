"""Stage 1 unit tests: task model, state transitions, and gRPC proto stubs."""

import pytest

from src.common.models import (
    Checkpoint,
    NodeTelemetry,
    PowerSource,
    TaskSpec,
    TaskState,
    TaskStatus,
)


def test_task_spec_defaults_and_validation() -> None:
    spec = TaskSpec(cpu_cost=25.0, memory_mb=256, state_size_kb=128)
    assert spec.deadline_ts > spec.created_ts
    assert spec.task_id

    with pytest.raises(ValueError):
        TaskSpec(cpu_cost=0.0)
    with pytest.raises(ValueError):
        TaskSpec(memory_mb=-1)
    with pytest.raises(ValueError):
        TaskSpec(state_size_kb=-5)


def test_task_state_transitions() -> None:
    spec = TaskSpec()
    state = TaskState(spec=spec)
    assert state.status == TaskStatus.PENDING

    state.transition(TaskStatus.RUNNING)
    state.transition(TaskStatus.CHECKPOINTING)
    state.transition(TaskStatus.MIGRATING)
    state.transition(TaskStatus.RESTORING)
    state.transition(TaskStatus.RUNNING)
    state.transition(TaskStatus.COMPLETED)

    with pytest.raises(ValueError):
        state.transition(TaskStatus.RUNNING)


def test_checkpoint_validation() -> None:
    cp = Checkpoint(task_id="t1", attempt_id=1, seq=1, progress=0.5, payload=b"state")
    assert cp.progress == 0.5

    with pytest.raises(ValueError):
        Checkpoint(task_id="t1", attempt_id=1, seq=1, progress=1.5, payload=b"")


def test_node_telemetry_net_power() -> None:
    tel = NodeTelemetry(
        node_id="node-1",
        timestamp=1000.0,
        battery_level_pct=80.0,
        battery_energy_wh=40.0,
        power_draw_w=12.0,
        charging_rate_w=18.0,
        cpu_usage_pct=35.0,
        temperature_c=48.0,
        running_task_ids=["t1"],
    )
    assert tel.net_power_w() == pytest.approx(6.0)
    assert '"node_id": "node-1"' in tel.to_json()


def test_proto_stubs_importable() -> None:
    from src.common import cluster_pb2, cluster_pb2_grpc

    req = cluster_pb2.AssignTaskRequest(
        spec=cluster_pb2.TaskSpec(
            task_id="t-123",
            attempt_id=1,
            cpu_cost=10.0,
            memory_mb=128,
            state_size_kb=64,
            created_ts=100.0,
            deadline_ts=160.0,
        )
    )
    serialized = req.SerializeToString()
    parsed = cluster_pb2.AssignTaskRequest()
    parsed.ParseFromString(serialized)
    assert parsed.spec.task_id == "t-123"
    assert hasattr(cluster_pb2_grpc, "CoordinatorServiceStub")
    assert hasattr(cluster_pb2_grpc, "NodeAgentServiceStub")
