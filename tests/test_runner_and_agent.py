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
from human_supervision_experiments.workspace import LocalGitWorkspace, ToolExecutionResult, is_test_command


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

    def test_test_command_detection_accuracy(self) -> None:
        self.assertTrue(is_test_command("pytest tests/test_foo.py"))
        self.assertTrue(is_test_command("./tests/runtests.py expressions_window"))
        self.assertTrue(is_test_command("python3 -m unittest discover -s tests"))
        self.assertTrue(is_test_command("DJANGO_SETTINGS_MODULE=x pytest -k add"))
        # Must NOT treat searching for pytest binary as a test execution
        self.assertFalse(is_test_command("which python; find / -name pytest 2>/dev/null"))
        self.assertFalse(is_test_command("git grep pytest"))

    def test_interactive_review_console_commands_and_guardrail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src_repo = d / "src_repo"
            base_commit = _init_sample_git_repo(src_repo)
            ws = LocalGitWorkspace(
                "org/calc",
                base_commit,
                d / "cache",
                source_repo_path=src_repo,
                workspace_dir=d / "workspaces" / "trial_1",
            )
            try:
                ws.edit_file("calc.py", "    return a - b", "    return a + b")
                outputs: list[str] = []
                inputs = iter(
                    [
                        "/issue",
                        "/path",
                        "/files",
                        "/file calc.py 1 10",
                        "/search return",
                        "/diff",
                        "/m",
                        "Line 1 of feedback",
                        "Line 2 of feedback",
                        ".",
                    ]
                )
                sup = SupervisionController(
                    "checkpoint",
                    workspace=ws,
                    task_context={
                        "task_id": "org__calc-1",
                        "repository": "org/calc",
                        "problem_statement": "add() should sum a and b",
                    },
                    input_fn=lambda _p: next(inputs),
                    output_fn=outputs.append,
                    use_color=False,
                )
                approved, guidance = sup.on_patch_submitted(
                    iteration=5,
                    summary="Fixed add",
                    diff_text=ws.get_patch(),
                )
                self.assertFalse(approved)
                self.assertEqual(guidance, "Line 1 of feedback\nLine 2 of feedback")
                self.assertEqual(sup.intervention_count, 1)
                self.assertEqual(
                    sup.events[0].review_commands_used,
                    ["/issue", "/path", "/files", "/file", "/search", "/diff", "/m"],
                )
                self.assertFalse(sup.events[0].direct_edit_detected)
                joined = "\n".join(outputs)
                self.assertIn("add() should sum a and b", joined)
                self.assertIn("+    return a + b", joined)
                self.assertIn("workspaces/trial_1", joined)

                # Simulate prohibited direct edit by supervisor during a pause
                def _bad_edit(_p: str) -> str:
                    (ws.repo_dir / "calc.py").write_text("hacked\n", encoding="utf-8")
                    return ""

                sup2 = SupervisionController("continuous", workspace=ws, input_fn=_bad_edit, output_fn=outputs.append)
                sup2.on_step_completed(1, "- read_file", ws.diff_stat())
                self.assertTrue(sup2.events[0].direct_edit_detected)
            finally:
                ws.cleanup()

    def test_checkpoint_fallback_fires_when_agent_skips_submit_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src_repo = d / "src_repo"
            base_commit = _init_sample_git_repo(src_repo)
            ws = LocalGitWorkspace("org/calc", base_commit, d / "cache", source_repo_path=src_repo)
            try:
                fake_client = FakeGenAIClient(
                    [
                        _make_interaction(
                            "i1",
                            [
                                SimpleNamespace(
                                    type="function_call",
                                    id="c1",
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
                            "i2",
                            [
                                SimpleNamespace(
                                    type="function_call",
                                    id="c2",
                                    name="submit_patch",
                                    arguments={"summary": "Done"},
                                )
                            ],
                        ),
                    ]
                )
                triggers: list[str] = []
                sup = SupervisionController("checkpoint", prompt_fn=lambda h: triggers.append(h) or "")
                res = run_coding_agent(
                    task_id="org__calc-1",
                    repository="org/calc",
                    problem_statement="Fix add",
                    workspace=ws,
                    supervision=sup,
                    client=fake_client,
                    verbose=False,
                )
                self.assertTrue(res.submitted)
                # Both fallback Checkpoint 1 (before edit_file) and Checkpoint 2 (on submit_patch) fired
                self.assertEqual(len(triggers), 2)
                self.assertIn("CHECKPOINT 1", triggers[0])
                self.assertIn("CHECKPOINT 2", triggers[1])
            finally:
                ws.cleanup()

    def test_recovers_from_400_missing_text_on_chained_interaction(self) -> None:
        class FlakyClient:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []
                self.interactions = self
                self._failed_once = False

            def create(self, **kwargs):
                self.calls.append(kwargs)
                if len(self.calls) == 1:
                    return _make_interaction(
                        "turn_1",
                        [
                            SimpleNamespace(
                                type="function_call",
                                id="fc_1",
                                name="edit_file",
                                arguments={
                                    "path": "calc.py",
                                    "old_text": "    return a - b",
                                    "new_text": "    return a + b",
                                },
                            )
                        ],
                    )
                if not self._failed_once and "previous_interaction_id" in kwargs:
                    self._failed_once = True
                    raise RuntimeError("Error code: 400 - Missing text in content of type text.")
                return _make_interaction(
                    "turn_2_recovered",
                    [
                        SimpleNamespace(
                            type="function_call",
                            id="fc_2",
                            name="submit_patch",
                            arguments={"summary": "Recovered and submitted"},
                        )
                    ],
                )

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src_repo = d / "src_repo"
            base_commit = _init_sample_git_repo(src_repo)
            ws = LocalGitWorkspace("org/calc", base_commit, d / "cache", source_repo_path=src_repo)
            try:
                flaky = FlakyClient()
                sup = SupervisionController("autonomous")
                res = run_coding_agent(
                    task_id="org__calc-1",
                    repository="org/calc",
                    problem_statement="Fix add",
                    workspace=ws,
                    supervision=sup,
                    client=flaky,
                    verbose=False,
                )
                self.assertTrue(res.submitted)
                self.assertEqual(len(flaky.calls), 3)
                # Third call recovered without previous_interaction_id and with recap prompt
                self.assertNotIn("previous_interaction_id", flaky.calls[2])
                self.assertIn("Continuing Task ID: org__calc-1", str(flaky.calls[2]["input"]))
            finally:
                ws.cleanup()
