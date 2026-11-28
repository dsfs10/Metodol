import csv
import tempfile
import unittest
from pathlib import Path

from human_supervision_experiments.analysis import summarize_results

FIELDS = (
    "trial_id",
    "task_id",
    "condition",
    "repetition",
    "resolved",
    "duration_seconds",
    "iterations",
    "input_tokens",
    "output_tokens",
    "intervention_count",
    "supervision_seconds",
)


class AnalysisTests(unittest.TestCase):
    def _write_results(self, rows: list[dict[str, str]]) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "trials.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_summarizes_resolution_tokens_and_missing_values(self) -> None:
        path = self._write_results(
            [
                {
                    "trial_id": "t1",
                    "task_id": "task-1",
                    "condition": "autonomous",
                    "repetition": "1",
                    "resolved": "true",
                    "duration_seconds": "10",
                    "iterations": "2",
                    "input_tokens": "30",
                    "output_tokens": "20",
                    "intervention_count": "0",
                    "supervision_seconds": "0",
                },
                {
                    "trial_id": "t2",
                    "task_id": "task-2",
                    "condition": "autonomous",
                    "repetition": "1",
                    "resolved": "false",
                    "duration_seconds": "",
                    "iterations": "4",
                    "input_tokens": "40",
                    "output_tokens": "10",
                    "intervention_count": "0",
                    "supervision_seconds": "",
                },
            ]
        )

        summary = summarize_results(path)[0]

        self.assertEqual(summary["runs"], 2)
        self.assertEqual(summary["unique_tasks"], 2)
        self.assertEqual(summary["resolution_rate"], 0.5)
        self.assertEqual(summary["duration_mean"], 10)
        self.assertEqual(summary["token_total_mean"], 50)
        self.assertEqual(summary["supervision_seconds_mean"], 0)

    def test_rejects_negative_metrics(self) -> None:
        row = {
            "trial_id": "t1",
            "task_id": "task-1",
            "condition": "autonomous",
            "repetition": "1",
            "resolved": "true",
            "duration_seconds": "-1",
            "iterations": "2",
            "input_tokens": "30",
            "output_tokens": "20",
            "intervention_count": "0",
            "supervision_seconds": "0",
        }

        with self.assertRaisesRegex(ValueError, "não negativo"):
            summarize_results(self._write_results([row]))

    def test_rejects_fractional_iteration_count(self) -> None:
        row = {
            "trial_id": "t1",
            "task_id": "task-1",
            "condition": "autonomous",
            "repetition": "1",
            "resolved": "true",
            "duration_seconds": "1.5",
            "iterations": "2.5",
            "input_tokens": "30",
            "output_tokens": "20",
            "intervention_count": "0",
            "supervision_seconds": "0",
        }

        with self.assertRaisesRegex(ValueError, "número inteiro"):
            summarize_results(self._write_results([row]))
