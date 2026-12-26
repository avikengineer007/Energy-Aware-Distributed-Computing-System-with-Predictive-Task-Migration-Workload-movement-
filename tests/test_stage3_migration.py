"""Stage 3 unit tests: fault-tolerant migration, mid-move node death, and idempotent commits."""

from src.common.models import Checkpoint, TaskSpec, TaskState, TaskStatus
from src.coordinator.migration import MigrationManager


def test_successful_migration_and_idempotent_commit() -> None:
    mgr = MigrationManager()
    spec = TaskSpec(task_id="t1", state_size_kb=32)
    tstate = TaskState(spec=spec, assigned_node="n1", status=TaskStatus.RUNNING, progress=0.4)

    cancelled = []
    res = mgr.migrate(
        tstate,
        "n2",
        checkpoint_fn=lambda src, tid, att: Checkpoint(tid, att, seq=2, progress=0.5, payload=b"ok"),
        restore_fn=lambda dst, ts, cp: True,
        cancel_fn=lambda src, tid, att: cancelled.append((src, tid, att)),
    )
    assert res.ok
    assert res.bytes_transferred == 32 * 1024
    assert tstate.assigned_node == "n2"
    assert tstate.attempt_id == 2
    assert cancelled == [("n1", "t1", 1)]

    # Stale attempt from partitioned n1 must be rejected
    committed, dup = mgr.commit_result(tstate, attempt_id=1, payload=b"stale", completed_ts=100.0)
    assert not committed and dup

    # Valid attempt from n2 commits once; second commit is ignored
    committed, dup = mgr.commit_result(tstate, attempt_id=2, payload=b"final", completed_ts=105.0)
    assert committed and not dup
    committed2, dup2 = mgr.commit_result(tstate, attempt_id=2, payload=b"final", completed_ts=106.0)
    assert not committed2 and dup2


def test_source_dies_mid_move_recovers_from_checkpoint() -> None:
    mgr = MigrationManager()
    spec = TaskSpec(task_id="t2", state_size_kb=16)
    cp_old = Checkpoint("t2", attempt_id=1, seq=1, progress=0.3, payload=b"cp1")
    tstate = TaskState(
        spec=spec,
        assigned_node="n1",
        status=TaskStatus.RUNNING,
        progress=0.55,
        latest_checkpoint=cp_old,
    )

    res = mgr.migrate(
        tstate,
        "n2",
        checkpoint_fn=lambda src, tid, att: None,  # Source died!
        restore_fn=lambda dst, ts, cp: cp.seq == 1,
        cancel_fn=lambda src, tid, att: None,
    )
    assert res.ok
    assert abs(res.wasted_progress - 0.25) < 1e-6
    assert tstate.assigned_node == "n2"


def test_target_dies_mid_restore_allows_requeue() -> None:
    mgr = MigrationManager()
    spec = TaskSpec(task_id="t3")
    tstate = TaskState(spec=spec, assigned_node="n1", status=TaskStatus.RUNNING, progress=0.2)

    res = mgr.migrate(
        tstate,
        "n2",
        checkpoint_fn=lambda src, tid, att: Checkpoint(tid, att, seq=1, progress=0.2, payload=b"cp"),
        restore_fn=lambda dst, ts, cp: False,  # Target died!
        cancel_fn=lambda src, tid, att: None,
    )
    assert not res.ok
    assert res.reason == "target_restore_failed"
    assert tstate.status == TaskStatus.PENDING
    assert tstate.assigned_node is None
