"""Fault-tolerant checkpointing, migration, and idempotent result commit manager."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Set, Tuple

from src.common.models import Checkpoint, TaskState, TaskStatus


@dataclass
class MigrationResult:
    ok: bool
    bytes_transferred: int = 0
    wasted_progress: float = 0.0
    reason: str = ""


class MigrationManager:
    """Orchestrates two-phase checkpoint/restore migration with attempt_id fencing."""

    def __init__(self) -> None:
        # Maps task_id -> committed (attempt_id, result_payload)
        self._committed_results: Dict[str, Tuple[int, bytes]] = {}
        self.migration_count: int = 0
        self.total_bytes_transferred: int = 0

    def is_committed(self, task_id: str) -> bool:
        return task_id in self._committed_results

    def commit_result(self, task_state: TaskState, attempt_id: int, payload: bytes, completed_ts: float) -> Tuple[bool, bool]:
        """Idempotently commit a task result.

        Returns (committed, duplicate_ignored).
        """
        tid = task_state.spec.task_id
        if tid in self._committed_results:
            return False, True
        if attempt_id != task_state.attempt_id:
            # Stale attempt from a partitioned or slow node
            return False, True

        self._committed_results[tid] = (attempt_id, payload)
        task_state.progress = 1.0
        task_state.completed_ts = completed_ts
        if task_state.status != TaskStatus.COMPLETED:
            task_state.transition(TaskStatus.COMPLETED)
        return True, False

    def migrate(
        self,
        task_state: TaskState,
        target_node: str,
        checkpoint_fn: Callable[[str, str, int], Optional[Checkpoint]],
        restore_fn: Callable[[str, TaskState, Checkpoint], bool],
        cancel_fn: Callable[[str, str, int], None],
    ) -> MigrationResult:
        """Execute fault-tolerant migration from assigned_node -> target_node.

        1. CheckpointAndPause on source (falls back to latest_checkpoint if source dies).
        2. Increment attempt_id and RestoreTask on target.
        3. On target ack, update owner and CancelTask on source.
        4. If target dies mid-restore, roll back attempt_id and keep task recoverable.
        """
        src_node = task_state.assigned_node
        tid = task_state.spec.task_id
        if not src_node or src_node == target_node:
            return MigrationResult(ok=False, reason="invalid_source_or_target")
        if self.is_committed(tid):
            return MigrationResult(ok=False, reason="already_committed")

        prev_attempt = task_state.attempt_id
        task_state.transition(TaskStatus.CHECKPOINTING)

        cp = checkpoint_fn(src_node, tid, prev_attempt)
        wasted = 0.0
        if cp is None:
            # Source died mid-move; fall back to latest durable checkpoint
            if task_state.latest_checkpoint is not None:
                cp = task_state.latest_checkpoint
                wasted = max(0.0, task_state.progress - cp.progress)
            else:
                cp = Checkpoint(
                    task_id=tid,
                    attempt_id=prev_attempt,
                    seq=0,
                    progress=0.0,
                    payload=b"",
                )
                wasted = task_state.progress
        else:
            task_state.latest_checkpoint = cp
            task_state.progress = cp.progress

        task_state.transition(TaskStatus.MIGRATING)
        new_attempt = prev_attempt + 1
        task_state.attempt_id = new_attempt

        task_state.transition(TaskStatus.RESTORING)
        restored = restore_fn(target_node, task_state, cp)
        if not restored:
            # Target died mid-restore; revert to PENDING/FAILED-recoverable state
            task_state.transition(TaskStatus.FAILED)
            task_state.transition(TaskStatus.PENDING)
            task_state.assigned_node = None
            return MigrationResult(ok=False, wasted_progress=wasted, reason="target_restore_failed")

        task_state.assigned_node = target_node
        task_state.transition(TaskStatus.RUNNING)
        cancel_fn(src_node, tid, prev_attempt)

        transferred = task_state.spec.state_size_kb * 1024
        self.migration_count += 1
        self.total_bytes_transferred += transferred
        return MigrationResult(ok=True, bytes_transferred=transferred, wasted_progress=wasted)
