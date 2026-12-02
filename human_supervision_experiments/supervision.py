"""Operational enforcement and interactive code-review console for human supervision (Section 3.3)."""

from __future__ import annotations

import json
import shlex
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Callable

from .planning import CONDITIONS
from .workspace import RepoWorkspace, ToolExecutionResult

SUPERVISOR_GUIDELINE = (
    "Protocol rule: provide concise natural-language hints, point to files/assumptions, "
    "or reject flawed plans; do NOT edit source code directly."
)

REVIEW_COMMANDS_HELP = """Read-only review commands (timed as supervision inspection; do not count as interventions):
  /issue                   Show full issue description (problem statement)
  /diff [path]             Show full colorized git diff (optionally for one file)
  /file <path> [s] [e]     Read file lines [s..e] (default 1..120) from live workspace
  /search <pattern> [path] Search repository code with git grep
  /files                   Show modified files (git status + diff --stat)
  /history [n]             Show last n agent turns (default 5) with thoughts & tools
  /path                    Show live workspace directory path (open read-only in your IDE)
  /m  (or /multiline)      Write multi-line guidance (finish with a line containing '.')
  /help                    Show this help message
  <Enter>                  Approve / let agent continue without intervention
  <any text>               Send natural-language guidance to the agent (counts as 1 intervention)"""


def _supports_color() -> bool:
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def colorize_diff(diff_text: str, use_color: bool | None = None) -> str:
    if not diff_text:
        return "(empty diff)"
    enable = _supports_color() if use_color is None else use_color
    if not enable:
        return diff_text
    colored: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith(("diff --git", "index ", "--- ", "+++ ")):
            colored.append(f"\033[1;36m{line}\033[0m")
        elif line.startswith("@@"):
            colored.append(f"\033[35m{line}\033[0m")
        elif line.startswith("+"):
            colored.append(f"\033[32m{line}\033[0m")
        elif line.startswith("-"):
            colored.append(f"\033[31m{line}\033[0m")
        else:
            colored.append(line)
    return "\n".join(colored)


@dataclass
class SupervisionEvent:
    iteration: int
    trigger: str
    supervision_seconds: float
    guidance: str | None
    intervention_counted: bool
    review_commands_used: list[str] | None = None
    direct_edit_detected: bool = False


PromptFn = Callable[[str], str]
InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


class SupervisionController:
    """Enforces autonomous, checkpoint, failure_triggered, or continuous oversight."""

    def __init__(
        self,
        condition: str,
        prompt_fn: PromptFn | None = None,
        consecutive_test_failure_threshold: int = 3,
        workspace: RepoWorkspace | None = None,
        task_context: dict[str, object] | None = None,
        input_fn: InputFn | None = None,
        output_fn: OutputFn | None = None,
        use_color: bool | None = None,
    ) -> None:
        if condition not in CONDITIONS:
            raise ValueError(f"condição desconhecida: {condition}")
        self.condition = condition
        self.prompt_fn = prompt_fn
        self.consecutive_test_failure_threshold = consecutive_test_failure_threshold
        self.workspace = workspace
        self.task_context = dict(task_context or {})
        self._input_fn: InputFn = input_fn or input
        self._output_fn: OutputFn = output_fn or print
        self._use_color = use_color

        self.supervision_seconds: float = 0.0
        self.intervention_count: int = 0
        self.events: list[SupervisionEvent] = []
        self.trajectory_ref: list[dict[str, object]] = []

        self._consecutive_test_failures: int = 0
        self._recent_calls: deque[str] = deque(maxlen=5)
        self.checkpoint_1_done: bool = False
        self.checkpoint_2_done: bool = False

    def attach_runtime(
        self,
        workspace: RepoWorkspace | None = None,
        task_context: dict[str, object] | None = None,
        trajectory_ref: list[dict[str, object]] | None = None,
    ) -> None:
        if workspace is not None:
            self.workspace = workspace
        if task_context is not None:
            self.task_context.update(task_context)
        if trajectory_ref is not None:
            self.trajectory_ref = trajectory_ref

    def on_trial_start(self) -> None:
        """Display the full task briefing and live workspace path before supervised execution."""
        if self.condition == "autonomous" or self.prompt_fn is not None:
            return
        task_id = self.task_context.get("task_id", "(unknown)")
        repo = self.task_context.get("repository", "(unknown)")
        tier = self.task_context.get("difficulty_tier") or "unspecified"
        problem = str(self.task_context.get("problem_statement") or "").strip()
        ws_path = str(self.workspace.repo_dir) if self.workspace is not None else "(none)"

        self._output_fn("\n" + "#" * 78)
        self._output_fn(f"SUPERVISED TRIAL BRIEFING | condition={self.condition} | difficulty={tier}")
        self._output_fn(f"Task: {task_id}  |  Repository: {repo}")
        self._output_fn(f"Live workspace (read-only for IDE browsing): {ws_path}")
        self._output_fn("-" * 78)
        self._output_fn("ISSUE DESCRIPTION:")
        self._output_fn(problem or "(no problem statement)")
        self._output_fn("-" * 78)
        self._output_fn(SUPERVISOR_GUIDELINE)
        self._output_fn("During any pause, type /help for code review commands (/diff, /file, /search, /path, /m).")
        self._output_fn("#" * 78 + "\n")

    def _run_review_command(self, raw_cmd: str) -> str | None:
        """Execute a read-only `/` inspection command. Returns multi-line guidance if `/m` was used."""
        try:
            parts = shlex.split(raw_cmd)
        except ValueError as err:
            self._output_fn(f"Command parse error: {err}")
            return None

        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in {"/help", "/?"}:
            self._output_fn(REVIEW_COMMANDS_HELP)
            return None

        if cmd == "/issue":
            problem = str(self.task_context.get("problem_statement") or "(no problem statement)")
            self._output_fn("\n--- ISSUE DESCRIPTION ---\n" + problem + "\n-------------------------")
            return None

        if cmd == "/path":
            if self.workspace is None:
                self._output_fn("No workspace attached.")
            else:
                self._output_fn(f"Live workspace path: {self.workspace.repo_dir}")
                self._output_fn("(Open files in your IDE to read code, but do NOT edit them directly.)")
            return None

        if cmd == "/diff":
            if self.workspace is None:
                self._output_fn("No workspace attached.")
                return None
            target = args[0] if args else None
            try:
                diff = self.workspace.get_patch(target)
            except ValueError as err:
                self._output_fn(f"Error: {err}")
                return None
            self._output_fn("\n--- GIT DIFF ---\n" + colorize_diff(diff, self._use_color) + "\n----------------")
            return None

        if cmd == "/files":
            if self.workspace is None:
                self._output_fn("No workspace attached.")
                return None
            self._output_fn("\n--- GIT STATUS ---\n" + self.workspace.git_status())
            self._output_fn("--- DIFF STAT ---\n" + self.workspace.diff_stat() + "\n-----------------")
            return None

        if cmd == "/file":
            if self.workspace is None:
                self._output_fn("No workspace attached.")
                return None
            if not args:
                self._output_fn("Usage: /file <relative_path> [start_line] [end_line]")
                return None
            path = args[0]
            try:
                start_line = int(args[1]) if len(args) >= 2 else 1
                end_line = int(args[2]) if len(args) >= 3 else start_line + 119
            except ValueError:
                self._output_fn("Line numbers must be integers. Usage: /file <path> [start] [end]")
                return None
            res = self.workspace.read_file(path, start_line=start_line, end_line=end_line)
            self._output_fn("\n" + res.output + "\n")
            return None

        if cmd == "/search":
            if self.workspace is None:
                self._output_fn("No workspace attached.")
                return None
            if not args:
                self._output_fn("Usage: /search <pattern> [path]")
                return None
            pattern = args[0]
            path = args[1] if len(args) >= 2 else "."
            res = self.workspace.search_code(pattern, path=path)
            self._output_fn("\n" + res.output + "\n")
            return None

        if cmd == "/history":
            count = 5
            if args:
                try:
                    count = max(1, int(args[0]))
                except ValueError:
                    self._output_fn("Usage: /history [n]")
                    return None
            recent = self.trajectory_ref[-count:]
            if not recent:
                self._output_fn("(no completed turns yet)")
                return None
            self._output_fn(f"\n--- LAST {len(recent)} TURNS ---")
            for turn in recent:
                it = turn.get("iteration")
                thought = str(turn.get("thought_summary") or "").strip()
                calls = turn.get("tool_calls") or []
                self._output_fn(f"[iter {it}]")
                if thought:
                    self._output_fn(f"  thought: {thought[:300]}")
                for tc in calls:
                    self._output_fn(
                        f"  tool: {tc['name']}({json.dumps(tc['arguments'], ensure_ascii=False)[:140]}) -> ok={tc['ok']}"
                    )
                if turn.get("guidance_injected"):
                    self._output_fn(f"  guidance: {turn['guidance_injected']}")
            self._output_fn("---------------------")
            return None

        if cmd in {"/m", "/multiline"}:
            self._output_fn("Enter multi-line guidance (type a single '.' on its own line to finish):")
            collected: list[str] = []
            while True:
                try:
                    line = self._input_fn("... ")
                except EOFError:
                    break
                if line.strip() == ".":
                    break
                collected.append(line)
            return "\n".join(collected).strip()

        self._output_fn(f"Unknown review command '{cmd}'. Type /help for commands, or enter guidance without '/'.")
        return None

    def _interactive_prompt(self, header: str) -> tuple[str, list[str]]:
        self._output_fn("\n" + "=" * 78)
        self._output_fn(header)
        self._output_fn("-" * 78)
        self._output_fn(
            "Review: /diff | /file <path> [s e] | /search <pat> | /files | /issue | /history | /path | /m | /help"
        )
        self._output_fn("=" * 78)

        commands_used: list[str] = []
        while True:
            try:
                raw = self._input_fn("Supervisor [Enter=continue, /cmd=inspect, text=guide]: ")
            except EOFError:
                return "", commands_used
            stripped = raw.strip()
            if not stripped:
                return "", commands_used
            if stripped.startswith("/"):
                commands_used.append(stripped.split()[0].lower())
                multiline_result = self._run_review_command(stripped)
                if multiline_result is not None:
                    return multiline_result, commands_used
                continue
            return stripped, commands_used

    def _ask_supervisor(self, iteration: int, trigger: str, header: str) -> str | None:
        before_fp = self.workspace.workspace_fingerprint() if self.workspace is not None else None
        start = time.perf_counter()

        commands_used: list[str] = []
        if self.prompt_fn is not None:
            raw = self.prompt_fn(header)
        else:
            raw, commands_used = self._interactive_prompt(header)

        elapsed = max(0.0, time.perf_counter() - start)
        guidance = raw.strip() if raw else None
        counted = guidance is not None

        direct_edit_detected = False
        if self.workspace is not None and before_fp is not None:
            after_fp = self.workspace.workspace_fingerprint()
            if after_fp != before_fp:
                direct_edit_detected = True
                self._output_fn(
                    "\n[PROTOCOL WARNING] Repository files changed during the supervision pause. "
                    "Section 3.3 prohibits writing code directly into the repository."
                )

        self.supervision_seconds += elapsed
        if counted:
            self.intervention_count += 1
        self.events.append(
            SupervisionEvent(
                iteration=iteration,
                trigger=trigger,
                supervision_seconds=elapsed,
                guidance=guidance,
                intervention_counted=counted,
                review_commands_used=commands_used or None,
                direct_edit_detected=direct_edit_detected,
            )
        )
        return guidance

    def on_plan_submitted(
        self,
        iteration: int,
        summary: str,
        target_files: list[str],
        edit_plan: str,
        thought_summary: str = "",
    ) -> str | None:
        """Checkpoint 1: fires after fault localization & edit planning in `checkpoint` mode."""
        if self.condition != "checkpoint":
            return None
        self.checkpoint_1_done = True
        parts = [
            f"[CHECKPOINT 1 / PLAN REVIEW | iter={iteration}]",
            f"Summary: {summary}",
            f"Target files: {', '.join(target_files) if target_files else '(none listed)'}",
            f"Edit plan:\n{edit_plan}",
        ]
        if thought_summary:
            parts.append(f"Agent reasoning summary:\n{thought_summary[:1000]}")
        return self._ask_supervisor(iteration, "checkpoint_plan", "\n".join(parts))

    def on_checkpoint_1_fallback(
        self,
        iteration: int,
        reason: str,
        actions_summary: str,
        thought_summary: str = "",
    ) -> str | None:
        """Fallback Checkpoint 1 if the agent starts editing or reaches midpoint without submit_plan."""
        if self.condition != "checkpoint" or self.checkpoint_1_done:
            return None
        self.checkpoint_1_done = True
        parts = [
            f"[CHECKPOINT 1 / LOCALIZATION & PLAN CHECK ({reason}) | iter={iteration}]",
            f"Recent actions:\n{actions_summary}",
        ]
        if thought_summary:
            parts.append(f"Agent reasoning summary:\n{thought_summary[:1000]}")
        return self._ask_supervisor(iteration, f"checkpoint_plan_fallback:{reason}", "\n".join(parts))

    def on_patch_submitted(
        self,
        iteration: int,
        summary: str,
        diff_text: str,
        thought_summary: str = "",
    ) -> tuple[bool, str | None]:
        """Checkpoint 2: fires before final patch submission in `checkpoint` mode.

        Returns ``(approved, guidance)``. If guidance is non-empty, submission is
        deferred so the agent can revise the patch.
        """
        if self.condition != "checkpoint":
            return True, None
        self.checkpoint_2_done = True
        preview = diff_text if len(diff_text) <= 4000 else (diff_text[:4000] + "\n... [diff truncated — type /diff for full diff] ...")
        parts = [
            f"[CHECKPOINT 2 / PRE-SUBMISSION DIFF REVIEW | iter={iteration}]",
            f"Summary: {summary}",
        ]
        if thought_summary:
            parts.append(f"Agent reasoning summary:\n{thought_summary[:800]}")
        parts.append(f"Current git diff:\n{colorize_diff(preview, self._use_color)}")
        guidance = self._ask_supervisor(iteration, "checkpoint_patch", "\n".join(parts))
        if guidance:
            return False, guidance
        return True, None

    def observe_tool_call(
        self,
        iteration: int,
        tool_name: str,
        arguments: dict[str, object],
        result: ToolExecutionResult,
    ) -> str | None:
        """Track failure triggers and return a trigger description if `failure_triggered` fires."""
        if result.is_test_run:
            if result.ok:
                self._consecutive_test_failures = 0
            else:
                self._consecutive_test_failures += 1

        signature = f"{tool_name}:{json.dumps(arguments, sort_keys=True, ensure_ascii=False)}"
        repeated_consecutive = bool(self._recent_calls) and self._recent_calls[-1] == signature
        repeated_in_window = self._recent_calls.count(signature) >= 2
        self._recent_calls.append(signature)

        if self.condition != "failure_triggered":
            return None

        if self._consecutive_test_failures >= self.consecutive_test_failure_threshold:
            return f"{self._consecutive_test_failures} consecutive failed test runs"
        if result.has_syntax_or_tool_error:
            return f"unrecovered tool/syntax error in {tool_name}"
        if repeated_consecutive or repeated_in_window:
            return f"repeated command loop ({tool_name})"
        return None

    def on_failure_triggered(
        self,
        iteration: int,
        reason: str,
        last_output: str,
        diff_stat: str,
        thought_summary: str = "",
    ) -> str | None:
        if self.condition != "failure_triggered":
            return None
        snippet = last_output if len(last_output) <= 2000 else last_output[-2000:]
        parts = [
            f"[FAILURE-TRIGGERED INTERVENTION | iter={iteration}]",
            f"Trigger reason: {reason}",
        ]
        if thought_summary:
            parts.append(f"Agent reasoning summary:\n{thought_summary[:800]}")
        parts.extend([f"Diff stat:\n{diff_stat}", f"Recent tool output:\n{snippet}"])
        self._consecutive_test_failures = 0
        self._recent_calls.clear()
        return self._ask_supervisor(iteration, f"failure:{reason}", "\n".join(parts))

    def on_step_completed(
        self,
        iteration: int,
        actions_summary: str,
        diff_stat: str,
        thought_summary: str = "",
        output_preview: str = "",
    ) -> str | None:
        """Continuous supervision hook after each agent reasoning/action iteration."""
        if self.condition != "continuous":
            return None
        parts = [f"[CONTINUOUS SUPERVISION | iter={iteration}]"]
        if thought_summary:
            parts.append(f"Agent reasoning:\n{thought_summary[:800]}")
        parts.append(f"Agent actions:\n{actions_summary}")
        if output_preview:
            parts.append(f"Result preview:\n{output_preview[:900]}")
        parts.append(f"Diff stat:\n{diff_stat}")
        return self._ask_supervisor(iteration, "continuous_step", "\n".join(parts))

    def serialized_events(self) -> list[dict[str, object]]:
        return [asdict(event) for event in self.events]
