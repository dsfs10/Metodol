import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from human_supervision_experiments.agent import DEFAULT_MODEL, run_coding_agent
from human_supervision_experiments.planning import create_plan
from human_supervision_experiments.runner import run_experiment_plan
from human_supervision_experiments.supervision import SupervisionController
from human_supervision_experiments.swebench_loader import (
    apply_swebench_report_to_trials,
    compute_patch_stats,
    fetch_swebench_tasks,
)
from human_supervision_experiments.tasks import Task
from human_supervision_experiments.workspace import LocalGitWorkspace, ToolExecutionResult


class FakeInteractionsResource:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("Unexpected extra call to interactions.create")
        return self._responses.pop(0)


class FakeGenAIClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.interactions = FakeInteractionsResource(responses)


def _make_interaction(
    interaction_id: str,
    steps: list[SimpleNamespace],
    in_tok: int = 100,
    out_tok: int = 40,
    thought_tok: int = 10,
    output_text: str = "",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=interaction_id,
        steps=steps,
        output_text=output_text,
        usage=SimpleNamespace(
            total_input_tokens=in_tok,
            total_output_tokens=out_tok,
            total_thought_tokens=thought_tok,
            total_cached_tokens=0,
        ),
    )


def _init_sample_git_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    (repo_dir / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    subprocess.run(["git", "add", "calc.py"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo_dir, check=True, capture_output=True)
    proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True)
    return proc.stdout.strip()


class SupervisionAndAgentTests(unittest.TestCase):
    def test_patch_stats_and_swebench_import_and_report_apply(self) -> None:
        patch = (
            "diff --git a/a.py b/a.py\n"
            "--- a/a.py\n"
            "+++ b/a.py\n"
            "@@ -1,2 +1,2 @@\n"
            "-return a - b\n"
            "+return a + b\n"
            "diff --git a/b.py b/b.py\n"
            "--- a/b.py\n"
            "+++ b/b.py\n"
            "@@ -1 +1 @@\n"
            "+x = 1\n"
        )
        lines, files = compute_patch_stats(patch)
        self.assertEqual(lines, 3)
        self.assertEqual(files, 2)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            raw_jsonl = d / "raw.jsonl"
            raw_jsonl.write_text(
                json.dumps(
                    {
                        "instance_id": "org__repo-1",
                        "repo": "org/repo",
                        "base_commit": "deadbeef",
                        "patch": patch,
                        "problem_statement": "Fix add() in calc.py",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            tasks_out = d / "tasks.jsonl"
            items = fetch_swebench_tasks("full", tasks_out, input_jsonl=raw_jsonl)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["gold_patch_lines"], 3)
            self.assertEqual(items[0]["modified_files"], 2)
            self.assertEqual(items[0]["difficulty_tier"], "low")
            # Gold patch must NOT be leaked into tasks.jsonl
            self.assertNotIn("patch", items[0])

            trials_csv = d / "trials.csv"
            with trials_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["trial_id", "task_id", "condition", "resolved"])
                w.writeheader()
                w.writerow({"trial_id": "t1", "task_id": "org__repo-1", "condition": "autonomous", "resolved": ""})
            report_json = d / "eval.json"
            report_json.write_text(json.dumps({"resolved_ids": ["org__repo-1"], "unresolved_ids": []}))

            updated = apply_swebench_report_to_trials(trials_csv, report_json, condition_filter="autonomous")
            self.assertEqual(updated, 1)
            with trials_csv.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["resolved"], "true")

    def test_failure_triggered_rules(self) -> None:
        prompts: list[str] = []
        sup = SupervisionController("failure_triggered", prompt_fn=lambda h: prompts.append(h) or "check sign")

        fail_test = ToolExecutionResult("run_shell", ok=False, output="FAILED", exit_code=1, is_test_run=True)
        self.assertIsNone(sup.observe_tool_call(1, "run_shell", {"command": "pytest t1"}, fail_test))
        self.assertIsNone(sup.observe_tool_call(2, "run_shell", {"command": "pytest t2"}, fail_test))
        reason = sup.observe_tool_call(3, "run_shell", {"command": "pytest t3"}, fail_test)
        self.assertIsNotNone(reason)
        self.assertIn("3 consecutive failed test runs", reason)

        guidance = sup.on_failure_triggered(3, reason, "FAILED", "calc.py | 2 +-")
        self.assertEqual(guidance, "check sign")
        self.assertEqual(sup.intervention_count, 1)

        # Repeated command loop triggers immediately on consecutive duplicate
        ok_res = ToolExecutionResult("read_file", ok=True, output="line 1")
        self.assertIsNone(sup.observe_tool_call(4, "read_file", {"path": "calc.py"}, ok_res))
        loop_reason = sup.observe_tool_call(5, "read_file", {"path": "calc.py"}, ok_res)
        self.assertIsNotNone(loop_reason)
        self.assertIn("repeated command loop", loop_reason)

    def test_checkpoint_agent_loop_and_runner_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src_repo = d / "src_repo"
            base_commit = _init_sample_git_repo(src_repo)
            cache_dir = d / "cache"

            # Fake 4-turn trajectory in checkpoint mode:
            # Turn 1: submit_plan (Checkpoint 1 triggers -> supervisor gives hint)
            # Turn 2: edit_file calc.py
            # Turn 3: submit_patch (Checkpoint 2 triggers -> supervisor rejects once, then approves on Turn 4)
            # Turn 4: submit_patch (Checkpoint 2 -> approved)
            responses = [
                _make_interaction(
                    "int_1",
                    [
                        SimpleNamespace(
                            type="function_call",
                            id="fc_1",
                            name="submit_plan",
                            arguments={
                                "summary": "Wrong operator in add()",
                                "target_files": ["calc.py"],
                                "edit_plan": "Change - to +",
                            },
                        )
                    ],
                    in_tok=200,
                    out_tok=50,
                    thought_tok=20,
                ),
                _make_interaction(
                    "int_2",
                    [
                        SimpleNamespace(
                            type="function_call",
                            id="fc_2",
                            name="edit_file",
                            arguments={
                                "path": "calc.py",
                                "old_text": "    return a - b",
                                "new_text": "    return a + b",
                            },
                        )
                    ],
                    in_tok=300,
                    out_tok=40,
                    thought_tok=15,
                ),
                _make_interaction(
                    "int_3",
                    [
                        SimpleNamespace(
                            type="function_call",
                            id="fc_3",
                            name="submit_patch",
                            arguments={"summary": "Changed - to +"},
                        )
                    ],
                    in_tok=350,
                    out_tok=30,
                    thought_tok=10,
                ),
                _make_interaction(
                    "int_4",
                    [
                        SimpleNamespace(
                            type="function_call",
                            id="fc_4",
                            name="submit_patch",
                            arguments={"summary": "Verified fix"},
                        )
                    ],
                    in_tok=400,
                    out_tok=25,
                    thought_tok=5,
                ),
            ]
            fake_client = FakeGenAIClient(responses)
            # Prompt replies: Checkpoint 1 hint, Checkpoint 2 reject w/ hint, Checkpoint 2 approve (empty)
            prompt_replies = iter(["Also check edge cases", "Double-check diff formatting", ""])
            sup = SupervisionController("checkpoint", prompt_fn=lambda _h: next(prompt_replies))

            ws = LocalGitWorkspace("org/calc", base_commit, cache_dir, source_repo_path=src_repo)
            try:
                result = run_coding_agent(
                    task_id="org__calc-1",
                    repository="org/calc",
                    problem_statement="add() subtracts instead of adding",
                    workspace=ws,
                    supervision=sup,
                    model=DEFAULT_MODEL,
                    client=fake_client,
                )
            finally:
                ws.cleanup()

            self.assertTrue(result.submitted)
            self.assertEqual(result.iterations, 4)
            self.assertEqual(result.intervention_count, 2)
            self.assertEqual(result.input_tokens, 1250)
            self.assertEqual(result.output_tokens, 195)  # raw (145) + thought (50)
            self.assertIn("+    return a + b", result.patch)

            # Verify Gemini Interactions API contract: model, previous_interaction_id, no deprecated temperature
            self.assertEqual(fake_client.interactions.calls[0]["model"], "gemini-4-hydrogen")
            self.assertNotIn("temperature", fake_client.interactions.calls[0]["generation_config"])
            self.assertEqual(fake_client.interactions.calls[1]["previous_interaction_id"], "int_1")
            # Guidance injected as user_input step alongside function_result
            turn2_input = fake_client.interactions.calls[1]["input"]
            self.assertEqual(turn2_input[0]["type"], "function_result")
            self.assertEqual(turn2_input[1]["type"], "user_input")
            self.assertIn("Also check edge cases", turn2_input[1]["content"][0]["text"])

            # Test resumable runner on a 1-task plan (autonomous only)
            tasks = [
                Task(
                    task_id="org__calc-1",
                    repository="org/calc",
                    base_commit=base_commit,
                    difficulty_tier="low",
                    problem_statement="add() subtracts instead of adding",
                )
            ]
            plan = create_plan(tasks, seed=42, design="single_supervisor", supervisors=["supervisor_1"])
            plan_path = d / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")

            auto_client = FakeGenAIClient(
                [
                    _make_interaction(
                        "a_1",
                        [
                            SimpleNamespace(
                                type="function_call",
                                id="afc_1",
                                name="edit_file",
                                arguments={
                                    "path": "calc.py",
                                    "old_text": "    return a - b",
                                    "new_text": "    return a + b",
                                },
                            )
                        ],
                    ),
                    _make_interaction(
                        "a_2",
                        [
                            SimpleNamespace(
                                type="function_call",
                                id="afc_2",
                                name="submit_patch",
                                arguments={"summary": "Fixed"},
                            )
                        ],
                    ),
                ]
            )
            out_dir = d / "results"
            stats1 = run_experiment_plan(
                plan_path=plan_path,
                output_dir=out_dir,
                condition_filter="autonomous",
                backend="local_git",
                client=auto_client,
                source_repo_map={"org/calc": src_repo},
            )
            self.assertEqual(stats1["executed"], 1)
            self.assertTrue((out_dir / "run_metadata.json").exists())
            self.assertTrue((out_dir / "predictions" / "autonomous.jsonl").exists())

            # Re-running with resume=True skips the completed trial without calling API.
            stats2 = run_experiment_plan(
                plan_path=plan_path,
                output_dir=out_dir,
                condition_filter="autonomous",
                backend="local_git",
                client=FakeGenAIClient([]),
                source_repo_map={"org/calc": src_repo},
            )
            self.assertEqual(stats2["executed"], 0)
            self.assertEqual(stats2["skipped"], 1)
