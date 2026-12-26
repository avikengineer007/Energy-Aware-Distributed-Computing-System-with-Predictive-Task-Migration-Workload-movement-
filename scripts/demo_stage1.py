"""Stage 1 Demo: Task model lifecycle and gRPC protobuf serialization."""

from src.common import cluster_pb2
from src.common.models import Checkpoint, NodeTelemetry, TaskSpec, TaskState, TaskStatus


def main() -> None:
    print("=== Stage 1 Demo: Task Model & gRPC Protocol ===")
    spec = TaskSpec(cpu_cost=20.0, memory_mb=256, state_size_kb=64)
    state = TaskState(spec=spec)
    print(f"Created task {spec.task_id[:8]}... status={state.status.value}")

    state.transition(TaskStatus.RUNNING)
    cp = Checkpoint(task_id=spec.task_id, attempt_id=1, seq=1, progress=0.45, payload=b'{"iter": 45}')
    state.latest_checkpoint = cp
    state.transition(TaskStatus.CHECKPOINTING)
    state.transition(TaskStatus.MIGRATING)
    state.transition(TaskStatus.RESTORING)
    state.transition(TaskStatus.RUNNING)
    print(f"Migrated task at progress={cp.progress:.0%}, seq={cp.seq}, status={state.status.value}")

    pb_tel = cluster_pb2.NodeTelemetry(
        node_id="pi-solar-01",
        timestamp=1700000000.0,
        battery_level_pct=62.5,
        battery_energy_wh=31.25,
        power_draw_w=8.5,
        charging_rate_w=14.0,
        cpu_usage_pct=42.0,
        temperature_c=51.2,
    )
    raw = pb_tel.SerializeToString()
    print(f"Serialized NodeTelemetry protobuf: {len(raw)} bytes for {pb_tel.node_id}")


if __name__ == "__main__":
    main()
