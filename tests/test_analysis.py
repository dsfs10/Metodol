import csv
import tempfile
import unittest
from pathlib import Path

from human_supervision_experiments.analysis import (
    analyze_experiment,
    format_latex_tables,
    format_markdown_report,
    summarize_results,
)

NEW_FIELDS = (
    "trial_id",
    "task_id",
    "condition",
    "repetition",
    "supervisor_id",
    "difficulty_tier",
    "gold_patch_lines",
    "modified_files",
    "resolved",
    "agent_seconds",
    "supervision_seconds",
    "wall_clock_seconds",
    "iterations",
    "input_tokens",
    "output_tokens",
    "intervention_count",
)

LEGACY_FIELDS = (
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
    def _write_csv(self, rows: list[dict[str, str]], fields: tuple[str, ...] = NEW_FIELDS) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "trials.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_summarizes_separate_tokens_times_and_iqr(self) -> None:
        path = self._write_csv(
            [
                {
                    "trial_id": "t1",
                    "task_id": "task-1",
                    "condition": "autonomous",
                    "repetition": "1",
                    "supervisor_id": "",
                    "difficulty_tier": "low",
                    "gold_patch_lines": "10",
                    "modified_files": "1",
                    "resolved": "true",
                    "agent_seconds": "10",
                    "supervision_seconds": "0",
                    "wall_clock_seconds": "10",
                    "iterations": "2",
                    "input_tokens": "30",
                    "output_tokens": "20",
                    "intervention_count": "0",
                },
                {
                    "trial_id": "t2",
                    "task_id": "task-2",
                    "condition": "autonomous",
                    "repetition": "1",
                    "supervisor_id": "",
                    "difficulty_tier": "high",
                    "gold_patch_lines": "50",
                    "modified_files": "3",
                    "resolved": "false",
                    "agent_seconds": "30",
                    "supervision_seconds": "0",
                    "wall_clock_seconds": "30",
                    "iterations": "6",
                    "input_tokens": "70",
                    "output_tokens": "40",
                    "intervention_count": "0",
                },
            ]
        )

        summary = summarize_results(path)[0]
        self.assertEqual(summary["runs"], 2)
        self.assertEqual(summary["resolved_count"], 1)
        self.assertEqual(summary["resolution_rate"], 0.5)
        self.assertEqual(summary["agent_seconds_mean"], 20.0)
        self.assertEqual(summary["input_tokens_mean"], 50.0)
        self.assertEqual(summary["output_tokens_mean"], 30.0)
        self.assertEqual(summary["total_tokens_mean"], 80.0)
        self.assertIsNotNone(summary["agent_seconds_iqr"])

    def test_legacy_duration_seconds_csv_still_supported(self) -> None:
        path = self._write_csv(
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
            ],
            fields=LEGACY_FIELDS,
        )
        summary = summarize_results(path)[0]
        self.assertEqual(summary["wall_clock_seconds_mean"], 10.0)
        self.assertEqual(summary["total_tokens_mean"], 50.0)

    def test_rejects_negative_metrics(self) -> None:
        row = {
            "trial_id": "t1",
            "task_id": "task-1",
            "condition": "autonomous",
            "repetition": "1",
            "supervisor_id": "",
            "difficulty_tier": "low",
            "gold_patch_lines": "10",
            "modified_files": "1",
            "resolved": "true",
            "agent_seconds": "-1",
            "supervision_seconds": "0",
            "wall_clock_seconds": "10",
            "iterations": "2",
            "input_tokens": "30",
            "output_tokens": "20",
            "intervention_count": "0",
        }
        with self.assertRaisesRegex(ValueError, "não negativo"):
            summarize_results(self._write_csv([row]))

    def test_rejects_fractional_iteration_count(self) -> None:
        row = {
            "trial_id": "t1",
            "task_id": "task-1",
            "condition": "autonomous",
            "repetition": "1",
            "supervisor_id": "",
            "difficulty_tier": "low",
            "gold_patch_lines": "10",
            "modified_files": "1",
            "resolved": "true",
            "agent_seconds": "1.5",
            "supervision_seconds": "0",
            "wall_clock_seconds": "1.5",
            "iterations": "2.5",
            "input_tokens": "30",
            "output_tokens": "20",
            "intervention_count": "0",
        }
        with self.assertRaisesRegex(ValueError, "número inteiro"):
            summarize_results(self._write_csv([row]))

    def test_single_supervisor_full_analysis_and_latex(self) -> None:
        # 6 tasks: autonomous on all 6; 2 tasks per supervised condition (disjoint, 1 supervisor).
        rows: list[dict[str, str]] = []
        sup_map = {
            "task-1": ("checkpoint", "low", "10", "1", "true", "40", "60", "100", "4", "1000", "400", "2"),
            "task-2": ("checkpoint", "high", "80", "3", "true", "70", "90", "160", "6", "2000", "700", "2"),
            "task-3": ("failure_triggered", "low", "15", "1", "true", "50", "45", "95", "5", "1200", "500", "1"),
            "task-4": ("failure_triggered", "high", "95", "4", "false", "120", "120", "240", "10", "3000", "1000", "2"),
            "task-5": ("continuous", "low", "12", "1", "true", "35", "180", "215", "3", "1100", "450", "5"),
            "task-6": ("continuous", "high", "110", "5", "true", "80", "300", "380", "7", "2600", "900", "8"),
        }
        auto_resolved = {"task-1": "true", "task-2": "false", "task-3": "false", "task-4": "false", "task-5": "true", "task-6": "false"}

        for task_id, (cond, tier, loc, files, res, ag, sup, wc, iters, inp, out, intv) in sup_map.items():
            rows.append(
                {
                    "trial_id": f"{task_id}__autonomous__r1",
                    "task_id": task_id,
                    "condition": "autonomous",
                    "repetition": "1",
                    "supervisor_id": "",
                    "difficulty_tier": tier,
                    "gold_patch_lines": loc,
                    "modified_files": files,
                    "resolved": auto_resolved[task_id],
                    "agent_seconds": "90",
                    "supervision_seconds": "0",
                    "wall_clock_seconds": "90",
                    "iterations": "8",
                    "input_tokens": "1800",
                    "output_tokens": "600",
                    "intervention_count": "0",
                }
            )
            rows.append(
                {
                    "trial_id": f"{task_id}__{cond}__r1",
                    "task_id": task_id,
                    "condition": cond,
                    "repetition": "1",
                    "supervisor_id": "supervisor_1",
                    "difficulty_tier": tier,
                    "gold_patch_lines": loc,
                    "modified_files": files,
                    "resolved": res,
                    "agent_seconds": ag,
                    "supervision_seconds": sup,
                    "wall_clock_seconds": wc,
                    "iterations": iters,
                    "input_tokens": inp,
                    "output_tokens": out,
                    "intervention_count": intv,
                }
            )

        path = self._write_csv(rows)
        report = analyze_experiment(path)

        self.assertEqual(report["design_detected"], "single_supervisor_paired_baseline")
        self.assertEqual(report["carryover_violations"], [])
        self.assertIn("vs_baseline_paired", report["rq1_effectiveness"])
        self.assertIn("supervised_pairwise", report["rq1_effectiveness"])
        self.assertIn("input_tokens", report["rq2_efficiency_cost"]["metrics"])
        self.assertIn("output_tokens", report["rq2_efficiency_cost"]["metrics"])
        self.assertTrue(len(report["rq3_complexity"]["by_difficulty_tier"]) > 0)
        self.assertTrue(len(report["rq3_complexity"]["by_modified_files"]) > 0)
        self.assertTrue(len(report["rq3_complexity"]["by_gold_patch_lines"]) > 0)

        rq4 = {row["condition"]: row for row in report["rq4_cost_benefit"]}
        # Checkpoint resolved 2/2 vs 1/2 autonomous on its paired tasks -> +0.5 gain
        self.assertAlmostEqual(rq4["checkpoint"]["resolution_gain"], 0.5, places=6)
        self.assertTrue(rq4["checkpoint"]["pareto_efficient"])
        self.assertTrue(rq4["autonomous"]["pareto_efficient"])

        latex = format_latex_tables(report)
        self.assertIn("\\begin{table*}[t]", latex)
        self.assertIn("\\label{tab:cost-benefit}", latex)
        self.assertIn("\\label{tab:complexity}", latex)

        md = format_markdown_report(report)
        self.assertIn("single_supervisor_paired_baseline", md)

    def test_detects_carryover_violation(self) -> None:
        rows = [
            {
                "trial_id": "t1",
                "task_id": "task-1",
                "condition": "checkpoint",
                "repetition": "1",
                "supervisor_id": "supervisor_1",
                "difficulty_tier": "low",
                "gold_patch_lines": "10",
                "modified_files": "1",
                "resolved": "true",
                "agent_seconds": "10",
                "supervision_seconds": "20",
                "wall_clock_seconds": "30",
                "iterations": "2",
                "input_tokens": "100",
                "output_tokens": "50",
                "intervention_count": "1",
            },
            {
                "trial_id": "t2",
                "task_id": "task-1",
                "condition": "continuous",
                "repetition": "1",
                "supervisor_id": "supervisor_1",
                "difficulty_tier": "low",
                "gold_patch_lines": "10",
                "modified_files": "1",
                "resolved": "true",
                "agent_seconds": "10",
                "supervision_seconds": "40",
                "wall_clock_seconds": "50",
                "iterations": "2",
                "input_tokens": "100",
                "output_tokens": "50",
                "intervention_count": "3",
            },
        ]
        report = analyze_experiment(self._write_csv(rows))
        self.assertEqual(len(report["carryover_violations"]), 1)
        self.assertEqual(report["carryover_violations"][0]["task_id"], "task-1")
