"""
Evaluation harness for scoring pipeline outputs.

Runs a battery of quality checks against a completed pipeline state
and produces a structured scorecard. Designed for CI integration —
run after every pipeline execution to track quality over time.

Usage:
    from src.eval.runner import EvalRunner
    runner = EvalRunner()
    report = runner.run(pipeline_state)
    print(report.summary())

CLI:
    python -m src.eval.runner --state-file output/finance_2026-W12_state.json
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import structlog
from pydantic import BaseModel, Field

from src.eval.metrics import ALL_METRICS, MetricResult

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Eval Report Model
# ---------------------------------------------------------------------------

class EvalReport(BaseModel):
    """Structured evaluation results from a pipeline run."""

    vertical: str = ""
    week_id: str = ""
    evaluated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    overall_score: float = 0.0
    passed: bool = False
    pass_threshold: float = 0.6
    metrics: list[dict] = []
    summary_text: str = ""

    def summary(self) -> str:
        """Human-readable summary of evaluation results."""
        lines = [
            f"{'=' * 60}",
            f"  EVALUATION REPORT — {self.vertical} {self.week_id}",
            f"{'=' * 60}",
            f"  Overall Score:  {self.overall_score:.0%}  "
            f"{'PASS' if self.passed else 'FAIL'}",
            f"  Threshold:      {self.pass_threshold:.0%}",
            f"  Evaluated:      {self.evaluated_at}",
            f"{'-' * 60}",
        ]

        for m in self.metrics:
            status = "✓" if m["passed"] else "✗"
            bar_len = int(m["score"] * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            lines.append(
                f"  {status} {m['name']:<28} {bar} {m['score']:.0%}"
            )
            lines.append(f"    {m['details']}")

        lines.append(f"{'=' * 60}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Eval Runner
# ---------------------------------------------------------------------------

class EvalRunner:
    """
    Orchestrates evaluation metrics against a pipeline state.

    The runner is stateless — create one instance and call run()
    with different states. Results are returned as EvalReport objects
    that can be serialized to JSON for CI dashboards.
    """

    def __init__(
        self,
        metrics: list | None = None,
        pass_threshold: float = 0.6,
    ):
        """
        Args:
            metrics: List of metric functions to run. Defaults to ALL_METRICS.
            pass_threshold: Minimum overall score to pass (0-1).
        """
        self.metrics = metrics or ALL_METRICS
        self.pass_threshold = pass_threshold

    def run(self, state: dict) -> EvalReport:
        """
        Run all evaluation metrics against a pipeline state.

        Args:
            state: A PipelineState dict from a completed pipeline run.

        Returns:
            EvalReport with scores, pass/fail, and details.
        """
        vertical = state.get("vertical", "unknown")
        week_id = state.get("week_id", "unknown")

        logger.info("eval_start", vertical=vertical, week_id=week_id)

        results: list[MetricResult] = []
        for metric_fn in self.metrics:
            try:
                result = metric_fn(state)
                results.append(result)
                logger.info(
                    "eval_metric",
                    metric=result.name,
                    score=result.score,
                    passed=result.passed,
                )
            except Exception as e:
                logger.error(
                    "eval_metric_error",
                    metric=metric_fn.__name__,
                    error=str(e),
                )
                results.append(MetricResult(
                    name=metric_fn.__name__,
                    score=0.0,
                    details=f"Error: {str(e)}",
                    passed=False,
                ))

        # Calculate overall score (weighted average — all equal for now)
        overall = (
            sum(r.score for r in results) / len(results)
            if results else 0.0
        )
        passed = overall >= self.pass_threshold

        report = EvalReport(
            vertical=vertical,
            week_id=week_id,
            overall_score=round(overall, 3),
            passed=passed,
            pass_threshold=self.pass_threshold,
            metrics=[
                {
                    "name": r.name,
                    "score": r.score,
                    "details": r.details,
                    "passed": r.passed,
                    "threshold": r.threshold,
                }
                for r in results
            ],
        )

        report.summary_text = report.summary()

        logger.info(
            "eval_complete",
            vertical=vertical,
            overall_score=report.overall_score,
            passed=passed,
            metrics_run=len(results),
        )

        return report

    def run_and_save(
        self, state: dict, output_path: str | Path | None = None
    ) -> EvalReport:
        """
        Run evaluation and save results to a JSON file.

        Args:
            state: Pipeline state dict.
            output_path: Where to save results. Auto-generated if None.

        Returns:
            EvalReport (also saved to disk).
        """
        report = self.run(state)

        if output_path is None:
            output_dir = Path("output/evals")
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = (
                output_dir
                / f"eval_{report.vertical}_{report.week_id}_{report.evaluated_at[:10]}.json"
            )

        Path(output_path).write_text(report.model_dump_json(indent=2))
        logger.info("eval_saved", path=str(output_path))

        return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    """Run evaluation from command line with a saved state file."""
    if len(sys.argv) < 2:
        print("Usage: python -m src.eval.runner <state_file.json>")
        print("  Evaluates a saved pipeline state and prints a scorecard.")
        sys.exit(1)

    state_path = sys.argv[1]

    try:
        state = json.loads(Path(state_path).read_text())
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error loading state file: {e}")
        sys.exit(1)

    runner = EvalRunner()
    report = runner.run(state)
    print(report.summary())

    # Save eval results alongside the state
    eval_path = state_path.replace(".json", "_eval.json")
    Path(eval_path).write_text(report.model_dump_json(indent=2))
    print(f"\nResults saved to: {eval_path}")

    sys.exit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
