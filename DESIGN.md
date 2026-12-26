# Energy-Aware Distributed Computing System with Predictive Task Migration

**Stage 1 Design Document**

## 1. System Overview & Goals
This system is a distributed task execution cluster where worker nodes have heterogeneous, time-varying energy profiles (mains-powered, battery-only, and solar + battery). A central coordinator/scheduler monitors node telemetry via gRPC heartbeats, forecasts each node's future energy availability and time-to-depletion, and proactively migrates running tasks before a node runs out of energy—minimizing deadline misses, wasted work, and migration overhead.

## 2. Architecture
The system consists of three primary planes:
1. **Control & Scheduling Plane (`coordinator`)**:
   - Receives periodic `Heartbeat` RPCs from all `node-agent` instances.
   - Feeds telemetry into the **Energy Forecaster** (Stage 4) to estimate future battery trajectories and time-to-depletion with uncertainty bounds.
   - Runs the **Scheduler** (Stage 5) to place new tasks and trigger proactive migrations with hysteresis.
   - Tracks task state, idempotent result commits, and migration acknowledgements.
2. **Execution Plane (`node-agent`)**:
   - Portable Python agent designed for both Docker containers and Raspberry Pi (uses standard `psutil`/sysfs abstractions with a pluggable `EnergyBackend` so simulated energy can be swapped for real INA219/PiJuice/UPS hardware later).
   - Executes checkpointable tasks in isolated worker threads/processes.
   - Reports battery level, power draw, charging rate, CPU usage, temperature, and running tasks.
3. **Simulation & Evaluation Plane (`sim`)**:
   - Deterministic **Energy Simulator** (Stage 2) with fixed random seeds modeling solar diurnal cycles, cloud cover transients, battery charge/discharge dynamics, and sudden power loss.
   - **Baselines**: Round-Robin, Least-Loaded, Reactive Threshold Migration, and Oracle (perfect future knowledge).

## 3. Task Model
Tasks are represented as discrete, checkpointable units of work (`TaskSpec` + `TaskState`):
- **Identity & Determinism**: `task_id` (UUID), `attempt_id` (monotonically increasing per migration/retry) to prevent duplicate commits.
- **Resource & Timing**: `cpu_cost` (compute units), `memory_mb`, `state_size_kb` (checkpoint payload size, drives migration transfer cost), `deadline_ts` (Unix/sim timestamp), `created_ts`.
- **Progress & Checkpointing**:
  - `progress` in `[0.0, 1.0]`.
  - `checkpoint_seq`: monotonic sequence number of the latest durable checkpoint.
  - `checkpoint_payload`: serialized application state (e.g., iteration index, partial accumulator/hash).
- **Lifecycle States**:
  - `PENDING` -> `RUNNING` -> `CHECKPOINTING` -> `MIGRATING` -> `RESTORING` -> `RUNNING` -> `COMPLETED` / `FAILED` / `DEADLINE_MISSED`.

## 4. gRPC Protocol (`proto/cluster.proto`)
Two gRPC services:
1. `CoordinatorService` (called by `node-agent`):
   - `RegisterNode(NodeInfo) -> RegisterAck`
   - `Heartbeat(NodeTelemetry) -> HeartbeatAck` (returns optional control directives, e.g., `PREPARE_MIGRATE`)
   - `ReportTaskResult(TaskResult) -> ResultAck` (idempotent commit using `task_id` + `attempt_id`)
2. `NodeAgentService` (called by `coordinator`):
   - `AssignTask(AssignTaskRequest) -> AssignTaskResponse`
   - `CheckpointAndPause(CheckpointRequest) -> CheckpointResponse` (returns latest checkpoint bytes + seq)
   - `RestoreTask(RestoreTaskRequest) -> RestoreTaskResponse`
   - `CancelTask(CancelTaskRequest) -> CancelTaskResponse`

## 5. Fault-Tolerant Migration Protocol (Stage 3 Preview)
To guarantee **no lost or double-committed results** and **recovery if a node dies mid-move**:
1. Coordinator selects source node $S$ and target node $T$, increments `attempt_id`.
2. Coordinator calls `CheckpointAndPause(task_id)` on $S$. $S$ pauses execution, flushes state, and returns `(checkpoint_seq, payload)`.
3. Coordinator persists checkpoint metadata (or streams it) and calls `RestoreTask(task_id, attempt_id, checkpoint)` on $T$.
4. Once $T$ acknowledges `RESTORED`, Coordinator updates active owner to $T$ and tells $S$ to `CancelTask(task_id)`.
5. **Failure handling**:
   - If $S$ dies before `CheckpointAndPause` completes, Coordinator falls back to the last periodic checkpoint stored on Coordinator/shared store and restores on $T$ (or restarts if none).
   - If $T$ dies during `RestoreTask`, Coordinator aborts migration and either resumes $S$ or picks a new target $T'$.
   - `ReportTaskResult` checks `(task_id, attempt_id)` against the Coordinator's committed-results table; stale attempts from a partitioned/slow node are rejected.

## 6. Evaluation Metrics
All evaluation runs will report (explicitly labeled as **simulated**):
- Tasks completed & deadline misses
- Energy per completed task (Wh / task)
- Wasted work (compute lost to node deaths / pre-checkpoint rollbacks)
- Migration count & overhead (bytes transferred + pause/restore latency)
- Node downtime
- Forecast error (MAE, RMSE, and 90% interval coverage for time-to-depletion)
