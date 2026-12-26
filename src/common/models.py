"""Core data models for the energy-aware distributed computing system."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional


class PowerSource(str, Enum):
    MAINS = "mains"
    BATTERY = "battery"
    SOLAR_BATTERY = "solar_battery"


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    CHECKPOINTING = "checkpointing"
    MIGRATING = "migrating"
    RESTORING = "restoring"
    COMPLETED = "completed"
    FAILED = "failed"
    DEADLINE_MISSED = "deadline_missed"


@dataclass
class TaskSpec:
    """Immutable specification of a unit of work."""

    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    cpu_cost: float = 10.0          # Abstract compute units
    memory_mb: int = 128
    state_size_kb: int = 64         # Drives migration transfer cost
    created_ts: float = field(default_factory=time.time)
    deadline_ts: float = 0.0

    def __post_init__(self) -> None:
        if self.deadline_ts <= 0.0:
            self.deadline_ts = self.created_ts + 60.0
        if self.cpu_cost <= 0:
            raise ValueError("cpu_cost must be positive")
        if self.memory_mb <= 0:
            raise ValueError("memory_mb must be positive")
        if self.state_size_kb < 0:
            raise ValueError("state_size_kb must be non-negative")


@dataclass
class Checkpoint:
    """Application-level checkpoint for fault-tolerant migration."""

    task_id: str
    attempt_id: int
    seq: int
    progress: float                 # 0.0 to 1.0
    payload: bytes
    created_ts: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not (0.0 <= self.progress <= 1.0):
            raise ValueError(f"progress must be in [0, 1], got {self.progress}")
        if self.seq < 0:
            raise ValueError("checkpoint seq must be non-negative")


@dataclass
class TaskState:
    """Mutable coordinator-side state for a task."""

    spec: TaskSpec
    attempt_id: int = 1
    status: TaskStatus = TaskStatus.PENDING
    assigned_node: Optional[str] = None
    progress: float = 0.0
    latest_checkpoint: Optional[Checkpoint] = None
    completed_ts: Optional[float] = None
    energy_consumed_wh: float = 0.0

    def can_transition_to(self, new_status: TaskStatus) -> bool:
        allowed: Dict[TaskStatus, set[TaskStatus]] = {
            TaskStatus.PENDING: {TaskStatus.RUNNING, TaskStatus.FAILED, TaskStatus.DEADLINE_MISSED},
            TaskStatus.RUNNING: {
                TaskStatus.CHECKPOINTING,
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.DEADLINE_MISSED,
            },
            TaskStatus.CHECKPOINTING: {
                TaskStatus.MIGRATING,
                TaskStatus.RUNNING,
                TaskStatus.FAILED,
                TaskStatus.DEADLINE_MISSED,
            },
            TaskStatus.MIGRATING: {
                TaskStatus.RESTORING,
                TaskStatus.RUNNING,
                TaskStatus.FAILED,
                TaskStatus.DEADLINE_MISSED,
            },
            TaskStatus.RESTORING: {
                TaskStatus.RUNNING,
                TaskStatus.FAILED,
                TaskStatus.DEADLINE_MISSED,
            },
            TaskStatus.COMPLETED: set(),
            TaskStatus.FAILED: {TaskStatus.PENDING},
            TaskStatus.DEADLINE_MISSED: set(),
        }
        return new_status in allowed.get(self.status, set())

    def transition(self, new_status: TaskStatus) -> None:
        if not self.can_transition_to(new_status):
            raise ValueError(f"Invalid transition {self.status.value} -> {new_status.value}")
        self.status = new_status


@dataclass
class NodeTelemetry:
    """Heartbeat telemetry reported by a node agent."""

    node_id: str
    timestamp: float
    battery_level_pct: float
    battery_energy_wh: float
    power_draw_w: float
    charging_rate_w: float
    cpu_usage_pct: float
    temperature_c: float
    running_task_ids: List[str] = field(default_factory=list)

    def net_power_w(self) -> float:
        """Positive means net charging, negative means net discharging."""
        return self.charging_rate_w - self.power_draw_w

    def to_json(self) -> str:
        return json.dumps(asdict(self))
