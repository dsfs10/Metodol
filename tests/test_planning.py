import unittest

from human_supervision_experiments.planning import CONDITIONS, create_plan
from human_supervision_experiments.tasks import Task


class PlanningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = [
            Task("repo-1#1", "org/repo-1", "abc123", "low"),
            Task("repo-2#2", "org/repo-2", "def456"),
        ]

    def test_creates_one_trial_per_condition_and_repetition(self) -> None:
        plan = create_plan(self.tasks, repetitions=2, seed=7)

        self.assertEqual(len(plan["trials"]), 16)
        for task in self.tasks:
            for repetition in (1, 2):
                trials = [
                    trial
                    for trial in plan["trials"]
                    if trial["task_id"] == task.task_id
                    and trial["repetition"] == repetition
                ]
                self.assertEqual({trial["condition"] for trial in trials}, set(CONDITIONS))
                self.assertEqual({trial["order_index"] for trial in trials}, {1, 2, 3, 4})

    def test_order_is_reproducible_for_same_seed(self) -> None:
        first = create_plan(self.tasks, repetitions=1, seed=19)
        second = create_plan(self.tasks, repetitions=1, seed=19)

        self.assertEqual(first, second)

    def test_rejects_zero_repetitions(self) -> None:
        with self.assertRaisesRegex(ValueError, "pelo menos 1"):
            create_plan(self.tasks, repetitions=0, seed=1)
