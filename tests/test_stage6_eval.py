"""Stage 6 unit tests: multi-seed evaluation runner."""

from src.eval.runner import run_benchmark, run_simulation


def test_simulation_runs_for_all_schedulers() -> None:
    summary = run_benchmark(seeds=[1, 2])
    assert set(summary.keys()) == {
        "round_robin",
        "least_loaded",
        "reactive_threshold",
        "predictive",
        "oracle",
    }
    for name, metrics in summary.items():
        assert metrics["tasks_completed"] > 0
        assert metrics["energy_per_task_wh"] > 0
