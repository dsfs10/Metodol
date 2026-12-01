import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from human_supervision_experiments.planning import (
    CONDITIONS,
    SUPERVISED_CONDITIONS,
    create_plan,
    write_trials_template,
)
from human_supervision_experiments.tasks import Task


class PlanningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = [
            Task("repo-1#1", "org/repo-1", "abc123", difficulty_tier="low", gold_patch_lines=10, modified_files=1),
            Task("repo-1#2", "org/repo-1", "abc124", difficulty_tier="low", gold_patch_lines=12, modified_files=1),
            Task("repo-1#3", "org/repo-1", "abc125", difficulty_tier="low", gold_patch_lines=8, modified_files=1),
            Task("repo-2#4", "org/repo-2", "def456", difficulty_tier="high", gold_patch_lines=60, modified_files=3),
            Task("repo-2#5", "org/repo-2", "def457", difficulty_tier="high", gold_patch_lines=75, modified_files=4),
            Task("repo-2#6", "org/repo-2", "def458", difficulty_tier="high", gold_patch_lines=50, modified_files=2),
        ]

    def test_full_design_creates_one_trial_per_condition_and_repetition(self) -> None:
        plan = create_plan(self.tasks[:2], repetitions=2, seed=7, design="full")

        self.assertEqual(len(plan["trials"]), 16)
        for task in self.tasks[:2]:
            for repetition in (1, 2):
                trials = [
                    trial
                    for trial in plan["trials"]
                    if trial["task_id"] == task.task_id and trial["repetition"] == repetition
                ]
                self.assertEqual({trial["condition"] for trial in trials}, set(CONDITIONS))
                self.assertEqual({trial["order_index"] for trial in trials}, {1, 2, 3, 4})

    def test_single_supervisor_prevents_carryover_and_stratifies(self) -> None:
        plan = create_plan(self.tasks, seed=42, design="single_supervisor", supervisors=["vinicius"])

        self.assertEqual(plan["design"], "single_supervisor")
        # 6 autonomous + 6 supervised (1 supervised condition per task).
        self.assertEqual(len(plan["trials"]), 12)

        supervised_trials = [t for t in plan["trials"] if t["condition"] != "autonomous"]
        autonomous_trials = [t for t in plan["trials"] if t["condition"] == "autonomous"]

        self.assertEqual(len(autonomous_trials), 6)
        self.assertEqual(len(supervised_trials), 6)
        # Zero carryover: each task appears at most once in supervised trials.
        self.assertEqual(len({t["task_id"] for t in supervised_trials}), 6)
        self.assertTrue(all(t["supervisor_id"] == "vinicius" for t in supervised_trials))
        self.assertTrue(all(t["supervisor_id"] is None for t in autonomous_trials))

        # Exact stratification: each difficulty tier has 1 task per supervised condition.
        for cond in SUPERVISED_CONDITIONS:
            self.assertEqual(plan["allocation_summary"][cond], {"high": 1, "low": 1})

    def test_single_supervisor_disjoint_all_splits_four_ways(self) -> None:
        tasks = [
            Task(f"t-{i}", "org/repo", f"sha{i}", difficulty_tier="low" if i < 4 else "high")
            for i in range(8)
        ]
        plan = create_plan(tasks, seed=11, design="single_supervisor", autonomous_on_all=False)
        self.assertEqual(len(plan["trials"]), 8)
        counts = Counter(t["condition"] for t in plan["trials"])
        self.assertEqual(set(counts.keys()), set(CONDITIONS))
        self.assertTrue(all(v == 2 for v in counts.values()))

    def test_single_supervisor_rejects_repetitions_gt_one(self) -> None:
        with self.assertRaisesRegex(ValueError, "carryover"):
            create_plan(self.tasks, repetitions=2, seed=1, design="single_supervisor")

    def test_latin_square_assigns_distinct_supervisors_per_task(self) -> None:
        plan = create_plan(
            self.tasks,
            seed=99,
            design="latin_square",
            supervisors=["sup_a", "sup_b", "sup_c"],
        )
        self.assertEqual(len(plan["trials"]), len(self.tasks) * 4)

        for task in self.tasks:
            sup_trials = [
                t for t in plan["trials"] if t["task_id"] == task.task_id and t["condition"] != "autonomous"
            ]
            # Every supervised condition on a given task has a distinct supervisor.
            self.assertEqual(len({t["supervisor_id"] for t in sup_trials}), 3)

    def test_order_is_reproducible_for_same_seed(self) -> None:
        first = create_plan(self.tasks, seed=19, design="single_supervisor")
        second = create_plan(self.tasks, seed=19, design="single_supervisor")
        self.assertEqual(first, second)

    def test_rejects_zero_repetitions(self) -> None:
        with self.assertRaisesRegex(ValueError, "pelo menos 1"):
            create_plan(self.tasks, repetitions=0, seed=1, design="full")

    def test_writes_trials_csv_template(self) -> None:
        plan = create_plan(self.tasks[:3], seed=42, design="single_supervisor")
        with tempfile.TemporaryDirectory() as tmp:
            template_path = Path(tmp) / "trials.csv"
            write_trials_template(plan, template_path)
            with template_path.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            auto_rows = [r for r in rows if r["condition"] == "autonomous"]
            self.assertTrue(all(r["intervention_count"] == "0" for r in auto_rows))
            self.assertTrue(all(r["supervision_seconds"] == "0" for r in auto_rows))
