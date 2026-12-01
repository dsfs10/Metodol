"""Operational enforcement of the four human supervision strategies (Section 3.3)."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Callable

from .planning import CONDITIONS
from .workspace import ToolExecutionResult

SUPERVISOR_GUIDELINE = (
    "Protocol rule: provide concise natural-language hints, relevant files, or "
    "flawed assumptions; do NOT write source code directly. Press Enter to approve/continue."
)


@dataclass
class SupervisionEvent:
    iteration: int
    trigger: str
    supervision_seconds: float
    guidance: str | None
    intervention_counted: bool


PromptFn = Callable[[str], str]


def _default_terminal_prompt(header: str) -> str:
    print("\n" + "=" * 72)
    print(header)
    print("-" * 72)
    print(SUPERVISOR_GUIDELINE)
    print("=" * 72)
    try:
        return input("Supervisor guidance (Enter to continue/approve): ").strip()
    except EOFError:
        return ""


class SupervisionController:
    """Enforces autonomous, checkpoint, failure_triggered, or continuous oversight."""

    def __init__(
        self,
        condition: str,
        prompt_fn: PromptFn | None = None,
        consecutive_test_failure_threshold: int = 3,
    ) -> None:
        if condition not in CONDITIONS:
            raise ValueError(f"condição desconhecida: {condition}")
        self.condition = condition
        self.prompt_fn = prompt_fn or _default_terminal_prompt
        self.consecutive_test_failure_threshold = consecutive_test_failure_threshold

        self.supervision_seconds: float = 0.0
        self.intervention_count: int = 0
        self.events: list[SupervisionEvent] = []

        self._consecutive_test_failures: int = 0
        self._recent_calls: deque[str] = deque(maxlen=5)
        self._checkpoint_1_done: bool = False
        self._checkpoint_2_done: bool = False

    def _ask_supervisor(self, iteration: int, trigger: str, header: str) -> str | None:
        start = time.perf_counter()
        raw = self.prompt_fn(header)
        elapsed = max(0.0, time.perf_counter() - start)
        guidance = raw.strip() if raw else None
        counted = guidance is not None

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
            )
        )
        return guidance

    def on_plan_submitted(
        self,
        iteration: int,
        summary: str,
        target_files: list[str],
        edit_plan: str,
    ) -> str | None:
        """Checkpoint 1: fires after fault localization & edit planning in `checkpoint` mode."""
        if self.condition != "checkpoint":
            return None
        self._checkpoint_1_done = True
        header = (
            f"[CHECKPOINT 1 / PLAN REVIEW | iter={iteration}]\n"
            f"Summary: {summary}\n"
            f"Target files: {', '.join(target_files) if target_files else '(none listed)'}\n"
            f"Edit plan:\n{edit_plan}"
        )
        return self._ask_supervisor(iteration, "checkpoint_plan", header)

    def on_patch_submitted(
        self,
        iteration: int,
        summary: str,
        diff_text: str,
    ) -> tuple[bool, str | None]:
        """Checkpoint 2: fires before final patch submission in `checkpoint` mode.

        Returns ``(approved, guidance)``. If guidance is non-empty, submission is
        deferred so the agent can revise the patch.
        """
        if self.condition != "checkpoint":
            return True, None
        self._checkpoint_2_done = True
        preview = diff_text if len(diff_text) <= 4000 else (diff_text[:4000] + "\n... [diff truncated] ...")
        header = (
            f"[CHECKPOINT 2 / PRE-SUBMISSION DIFF REVIEW | iter={iteration}]\n"
            f"Summary: {summary}\n"
            f"Current git diff:\n{preview or '(empty diff)'}"
        )
        guidance = self._ask_supervisor(iteration, "checkpoint_patch", header)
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
    ) -> str | None:
        if self.condition != "failure_triggered":
            return None
        snippet = last_output if len(last_output) <= 2000 else last_output[-2000:]
        header = (
            f"[FAILURE-TRIGGERED INTERVENTION | iter={iteration}]\n"
            f"Trigger reason: {reason}\n"
            f"Diff stat:\n{diff_stat}\n"
            f"Recent tool output:\n{snippet}"
        )
        self._consecutive_test_failures = 0
        self._recent_calls.clear()
        return self._ask_supervisor(iteration, f"failure:{reason}", header)

    def on_step_completed(
        self,
        iteration: int,
        actions_summary: str,
        diff_stat: str,
    ) -> str | None:
        """Continuous supervision hook after each agent reasoning/action iteration."""
        if self.condition != "continuous":
            return None
        header = (
            f"[CONTINUOUS SUPERVISION | iter={iteration}]\n"
            f"Agent actions:\n{actions_summary}\n"
            f"Diff stat:\n{diff_stat}"
        )
        return self._ask_supervisor(iteration, "continuous_step", header)

    def serialized_events(self) -> list[dict[str, object]]:
        return [asdict(event) for event in self.events]
