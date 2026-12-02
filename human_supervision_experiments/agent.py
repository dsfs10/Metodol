"""Autonomous coding agent loop powered by Gemini 4 Hydrogen (Interactions API)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from .supervision import SupervisionController
from .workspace import RepoWorkspace, ToolExecutionResult

DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_THINKING_LEVEL = "medium"
DEFAULT_MAX_ITERATIONS = 30

SYSTEM_INSTRUCTION = """You are an autonomous software engineering coding agent solving a repository-level bug-fixing task within a fixed iteration budget.

Follow this disciplined workflow:
1. Explore efficiently using `search_code`, `read_file`, and `run_shell` to locate the root cause (aim to finish initial localization within 4-8 iterations).
2. As soon as you localize the fault, call `submit_plan` with your root-cause summary, target files, and edit plan BEFORE editing source files.
3. Implement clean, minimal edits using `edit_file` and verify them by running relevant tests with `run_shell` (if the test runner is unavailable in the container, inspect the code carefully and run targeted Python verification scripts).
4. Once your fix is implemented and verified, call `submit_patch` before your iteration budget runs out.

Rules:
- Never modify existing evaluation tests unless explicitly required by the issue description; you may run tests to verify your fix.
- If a human supervisor provides guidance, incorporate their feedback carefully and prioritize their direction.
- Budget your iterations: do not spend the entire budget only reading files—produce a clean, tested patch and call `submit_patch`.
"""

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "run_shell",
        "description": "Run a bash command inside the repository workspace (e.g., git status, pytest, python scripts).",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute inside the repository root.",
                }
            },
            "required": ["command"],
        },
    },
    {
        "type": "function",
        "name": "read_file",
        "description": "Read a line range from a file inside the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to repository root."},
                "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                "end_line": {"type": "integer", "description": "1-based inclusive end line (default 200)."},
            },
            "required": ["path"],
        },
    },
    {
        "type": "function",
        "name": "search_code",
        "description": "Search for a regex pattern in tracked repository files using git grep.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Extended regular expression pattern."},
                "path": {"type": "string", "description": "Optional subdirectory or file path (default '.')."},
            },
            "required": ["pattern"],
        },
    },
    {
        "type": "function",
        "name": "edit_file",
        "description": "Replace a unique exact block of text in a file inside the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to repository root."},
                "old_text": {"type": "string", "description": "Exact existing text block (must match uniquely)."},
                "new_text": {"type": "string", "description": "Replacement text block."},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "type": "function",
        "name": "submit_plan",
        "description": "Record your fault localization and edit plan before modifying source files.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Concise diagnosis of the root cause."},
                "target_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of files to modify.",
                },
                "edit_plan": {"type": "string", "description": "Planned code changes and verification steps."},
            },
            "required": ["summary", "target_files", "edit_plan"],
        },
    },
    {
        "type": "function",
        "name": "submit_patch",
        "description": "Finalize your changes and submit the current git diff as the candidate patch.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Summary of the implemented fix and tests run."},
            },
            "required": ["summary"],
        },
    },
]


@dataclass
class AgentRunResult:
    patch: str
    submitted: bool
    stop_reason: str
    iterations: int
    agent_seconds: float
    supervision_seconds: float
    wall_clock_seconds: float
    input_tokens: int
    output_tokens: int
    raw_output_tokens: int
    thought_tokens: int
    cached_tokens: int
    intervention_count: int
    supervision_events: list[dict[str, object]] = field(default_factory=list)
    trajectory: list[dict[str, object]] = field(default_factory=list)


def _create_default_client() -> Any:
    try:
        from google import genai  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError(
            "o pacote 'google-genai' não está instalado. Instale com: pip install '.[runner]'"
        ) from error
    return genai.Client()


def _extract_usage(interaction: Any) -> tuple[int, int, int, int]:
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return 0, 0, 0, 0
    in_tok = int(getattr(usage, "total_input_tokens", None) or 0)
    out_tok = int(getattr(usage, "total_output_tokens", None) or 0)
    thought_tok = int(getattr(usage, "total_thought_tokens", None) or 0)
    cached_tok = int(getattr(usage, "total_cached_tokens", None) or 0)
    return in_tok, out_tok, thought_tok, cached_tok


def _extract_thought_summary(steps: list[Any]) -> str:
    """Extract concise thought summary text from Gemini 4 thought steps when present."""
    parts: list[str] = []
    for step in steps:
        if getattr(step, "type", None) != "thought":
            continue
        summary = getattr(step, "summary", None)
        if isinstance(summary, str) and summary.strip():
            parts.append(summary.strip())
        elif isinstance(summary, list):
            for item in summary:
                text = getattr(item, "text", None) if not isinstance(item, dict) else item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
    return "\n".join(parts)


def _sanitize_text(text: str, fallback: str = "(empty)") -> str:
    cleaned = text.replace("\x00", "")
    return cleaned if cleaned.strip() else fallback


def _build_recovery_prompt(
    task_id: str,
    repository: str,
    problem_statement: str,
    max_iterations: int,
    iterations: int,
    trajectory: list[dict[str, object]],
    workspace: RepoWorkspace,
    latest_steps: Any,
) -> str:
    """Build a self-contained continuation prompt if server-side previous_interaction_id fails."""
    recent_lines: list[str] = []
    for turn in trajectory[-6:]:
        it = turn.get("iteration")
        calls = turn.get("tool_calls") or []
        summary = ", ".join(f"{c['name']}(ok={c['ok']})" for c in calls) or "no_tool_call"
        recent_lines.append(f"- iter {it}: {summary}")
    latest_text = ""
    if isinstance(latest_steps, list):
        parts: list[str] = []
        for step in latest_steps:
            if isinstance(step, dict) and step.get("type") == "function_result":
                res_items = step.get("result") or []
                txt = res_items[0].get("text", "") if res_items and isinstance(res_items[0], dict) else ""
                parts.append(f"[{step.get('name')}]\n{txt[:2500]}")
            elif isinstance(step, dict) and step.get("type") == "user_input":
                content_items = step.get("content") or []
                txt = content_items[0].get("text", "") if content_items and isinstance(content_items[0], dict) else ""
                parts.append(txt[:2000])
        latest_text = "\n\n".join(parts)
    elif isinstance(latest_steps, str):
        latest_text = latest_steps[:2500]

    return (
        f"Continuing Task ID: {task_id} ({repository})\n"
        f"Iteration {iterations}/{max_iterations} ({max_iterations - iterations} remaining)\n\n"
        f"Issue Description:\n{problem_statement}\n\n"
        f"Recent actions completed:\n" + ("\n".join(recent_lines) or "(none)") + "\n\n"
        f"Current git diff stat:\n{workspace.diff_stat()}\n\n"
        f"Latest tool output / feedback:\n{latest_text or '(none)'}\n\n"
        "Continue solving the issue, test your fix, and call `submit_patch` before your budget runs out."
    )


def _create_interaction_with_recovery(
    genai_client: Any,
    create_kwargs: dict[str, Any],
    recovery_prompt_fn: Any,
) -> Any:
    """Call interactions.create with retry on transient errors and history reset on 400 chain errors."""
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            return genai_client.interactions.create(**create_kwargs)
        except Exception as error:  # noqa: BLE001
            last_error = error
            msg = str(error)
            is_bad_request = "400" in msg or "invalid_request" in msg or "Missing text" in msg
            if is_bad_request and "previous_interaction_id" in create_kwargs:
                # Server-side chained history occasionally rejects an empty model text part;
                # reset previous_interaction_id and continue seamlessly with a compact recap.
                fallback_kwargs = dict(create_kwargs)
                fallback_kwargs.pop("previous_interaction_id", None)
                fallback_kwargs["input"] = _sanitize_text(recovery_prompt_fn())
                return genai_client.interactions.create(**fallback_kwargs)
            if any(code in msg for code in ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    assert last_error is not None
    raise last_error


def _build_initial_prompt(
    task_id: str,
    repository: str,
    problem_statement: str,
    max_iterations: int,
) -> str:
    return (
        f"Task ID: {task_id}\n"
        f"Repository: {repository}\n"
        f"Iteration Budget: {max_iterations} turns\n\n"
        f"Issue Description:\n{problem_statement}\n\n"
        "Inspect the repository, localize the bug, call `submit_plan`, implement and test your fix, "
        "and finally call `submit_patch` before your iteration budget runs out."
    )


def run_coding_agent(
    task_id: str,
    repository: str,
    problem_statement: str,
    workspace: RepoWorkspace,
    supervision: SupervisionController,
    model: str = DEFAULT_MODEL,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    seed: int = 42,
    client: Any | None = None,
    difficulty_tier: str | None = None,
    verbose: bool = True,
) -> AgentRunResult:
    """Execute one repository-level task using Gemini Interactions API and a supervision policy."""
    genai_client = client if client is not None else _create_default_client()

    generation_config: dict[str, Any] = {
        "seed": seed,
        "thinking_level": thinking_level,
        "thinking_summaries": "auto",
    }

    trajectory: list[dict[str, object]] = []
    supervision.attach_runtime(
        workspace=workspace,
        task_context={
            "task_id": task_id,
            "repository": repository,
            "difficulty_tier": difficulty_tier,
            "problem_statement": problem_statement,
        },
        trajectory_ref=trajectory,
    )
    supervision.on_trial_start()

    wall_start = time.perf_counter()
    agent_seconds = 0.0
    iterations = 0
    total_input_tokens = 0
    total_raw_output_tokens = 0
    total_thought_tokens = 0
    total_cached_tokens = 0

    next_input: Any = _build_initial_prompt(task_id, repository, problem_statement, max_iterations)
    previous_id: str | None = None
    submitted = False
    stop_reason = "max_iterations_reached"
    midpoint_iter = max(4, max_iterations // 3)

    while iterations < max_iterations:
        iterations += 1
        turn_start = time.perf_counter()
        create_kwargs: dict[str, Any] = {
            "model": model,
            "input": next_input,
            "system_instruction": SYSTEM_INSTRUCTION,
            "tools": AGENT_TOOLS,
            "generation_config": generation_config,
        }
        if previous_id is not None:
            create_kwargs["previous_interaction_id"] = previous_id

        interaction = _create_interaction_with_recovery(
            genai_client=genai_client,
            create_kwargs=create_kwargs,
            recovery_prompt_fn=lambda: _build_recovery_prompt(
                task_id=task_id,
                repository=repository,
                problem_statement=problem_statement,
                max_iterations=max_iterations,
                iterations=iterations,
                trajectory=trajectory,
                workspace=workspace,
                latest_steps=next_input,
            ),
        )
        call_elapsed = time.perf_counter() - turn_start
        agent_seconds += call_elapsed
        previous_id = getattr(interaction, "id", None)

        in_tok, out_tok, thought_tok, cached_tok = _extract_usage(interaction)
        total_input_tokens += in_tok
        total_raw_output_tokens += out_tok
        total_thought_tokens += thought_tok
        total_cached_tokens += cached_tok

        steps = list(getattr(interaction, "steps", None) or [])
        function_calls = [s for s in steps if getattr(s, "type", None) == "function_call"]
        output_text = getattr(interaction, "output_text", None) or ""
        thought_summary = _extract_thought_summary(steps)

        turn_record: dict[str, object] = {
            "iteration": iterations,
            "interaction_id": previous_id,
            "input_tokens": in_tok,
            "output_tokens": out_tok + thought_tok,
            "raw_output_tokens": out_tok,
            "thought_tokens": thought_tok,
            "cached_tokens": cached_tok,
            "thought_summary": thought_summary[:2000],
            "output_text": output_text[:2000],
            "tool_calls": [],
            "guidance_injected": [],
        }

        if not function_calls:
            if verbose:
                print(
                    f"  [iter {iterations}/{max_iterations}] (no tool call) | "
                    f"{in_tok:,} in / {out_tok + thought_tok:,} out | {call_elapsed:.1f}s"
                )
            if supervision.condition == "checkpoint":
                approved, guidance = supervision.on_patch_submitted(
                    iteration=iterations,
                    summary=output_text[:500] or "(agent finished without calling submit_patch)",
                    diff_text=workspace.get_patch(),
                    thought_summary=thought_summary,
                )
                if not approved and guidance:
                    turn_record["guidance_injected"] = [guidance]
                    trajectory.append(turn_record)
                    next_input = f"[HUMAN SUPERVISOR GUIDANCE]\n{guidance}"
                    continue
            elif supervision.condition == "continuous":
                guidance = supervision.on_step_completed(
                    iteration=iterations,
                    actions_summary=f"Model message (no tool call): {output_text[:400]}",
                    diff_stat=workspace.diff_stat(),
                    thought_summary=thought_summary,
                )
                if guidance:
                    turn_record["guidance_injected"] = [guidance]
                    trajectory.append(turn_record)
                    next_input = f"[HUMAN SUPERVISOR GUIDANCE]\n{guidance}"
                    continue

            trajectory.append(turn_record)
            stop_reason = "completed_no_tool_call"
            break

        next_steps: list[dict[str, Any]] = []
        action_summaries: list[str] = []
        output_previews: list[str] = []
        guidance_messages: list[str] = []
        failure_trigger_reason: str | None = None
        last_failure_output = ""
        patch_approved = False
        called_names: list[str] = []
        edited_this_turn = False

        remaining = max_iterations - iterations
        budget_note = f"\n[Iteration {iterations}/{max_iterations}; {remaining} remaining]"

        for fc in function_calls:
            tool_name = str(getattr(fc, "name", ""))
            call_id = str(getattr(fc, "id", ""))
            raw_args = getattr(fc, "arguments", None) or {}
            args: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}
            called_names.append(tool_name)

            # Checkpoint 1 fallback: if agent tries to edit before calling submit_plan, review plan first.
            if (
                tool_name == "edit_file"
                and supervision.condition == "checkpoint"
                and not supervision.checkpoint_1_done
            ):
                cp_guidance = supervision.on_checkpoint_1_fallback(
                    iteration=iterations,
                    reason="first_edit_without_submit_plan",
                    actions_summary=f"About to edit {args.get('path', '?')}",
                    thought_summary=thought_summary,
                )
                if cp_guidance:
                    guidance_messages.append(cp_guidance)

            tool_start = time.perf_counter()
            if tool_name == "run_shell":
                result = workspace.run_shell(str(args.get("command", "")))
            elif tool_name == "read_file":
                result = workspace.read_file(
                    path=str(args.get("path", "")),
                    start_line=int(args.get("start_line", 1)),
                    end_line=int(args.get("end_line", 200)),
                )
            elif tool_name == "search_code":
                result = workspace.search_code(
                    pattern=str(args.get("pattern", "")),
                    path=str(args.get("path", ".")),
                )
            elif tool_name == "edit_file":
                edited_this_turn = True
                result = workspace.edit_file(
                    path=str(args.get("path", "")),
                    old_text=str(args.get("old_text", "")),
                    new_text=str(args.get("new_text", "")),
                )
            elif tool_name == "submit_plan":
                summary = str(args.get("summary", ""))
                target_files = [str(f) for f in (args.get("target_files") or [])]
                edit_plan = str(args.get("edit_plan", ""))
                result = ToolExecutionResult(
                    tool_name="submit_plan",
                    ok=True,
                    output="Plan recorded. Proceed with implementing and testing your edits.",
                )
                agent_seconds += time.perf_counter() - tool_start
                tool_start = None
                cp_guidance = supervision.on_plan_submitted(
                    iteration=iterations,
                    summary=summary,
                    target_files=target_files,
                    edit_plan=edit_plan,
                    thought_summary=thought_summary,
                )
                if cp_guidance:
                    guidance_messages.append(cp_guidance)
            elif tool_name == "submit_patch":
                summary = str(args.get("summary", ""))
                current_diff = workspace.get_patch()
                agent_seconds += time.perf_counter() - tool_start
                tool_start = None
                approved, cp_guidance = supervision.on_patch_submitted(
                    iteration=iterations,
                    summary=summary,
                    diff_text=current_diff,
                    thought_summary=thought_summary,
                )
                if approved:
                    patch_approved = True
                    result = ToolExecutionResult(
                        tool_name="submit_patch",
                        ok=True,
                        output="Patch submission approved.",
                    )
                else:
                    result = ToolExecutionResult(
                        tool_name="submit_patch",
                        ok=False,
                        output="Patch submission paused by supervisor. Address the supervisor's feedback and re-submit.",
                    )
                    if cp_guidance:
                        guidance_messages.append(cp_guidance)
            else:
                result = ToolExecutionResult(
                    tool_name=tool_name,
                    ok=False,
                    output=f"Error: unknown tool '{tool_name}'",
                    has_syntax_or_tool_error=True,
                )

            if tool_start is not None:
                agent_seconds += time.perf_counter() - tool_start

            turn_record["tool_calls"].append(
                {
                    "name": tool_name,
                    "arguments": args,
                    "ok": result.ok,
                    "exit_code": result.exit_code,
                    "is_test_run": result.is_test_run,
                    "output_preview": result.output[:600],
                }
            )
            action_summaries.append(
                f"- {tool_name}({json.dumps(args, ensure_ascii=False)[:180]}) -> ok={result.ok}"
            )
            output_previews.append(f"[{tool_name}] {result.output[:350]}")
            next_steps.append(
                {
                    "type": "function_result",
                    "name": tool_name,
                    "call_id": call_id,
                    "result": [{"type": "text", "text": _sanitize_text(result.output + budget_note)}],
                }
            )

            if tool_name not in {"submit_plan", "submit_patch"}:
                trig = supervision.observe_tool_call(iterations, tool_name, args, result)
                if trig and failure_trigger_reason is None:
                    failure_trigger_reason = trig
                    last_failure_output = result.output

        if verbose:
            print(
                f"  [iter {iterations}/{max_iterations}] {', '.join(called_names)} | "
                f"{in_tok:,} in / {out_tok + thought_tok:,} out | {call_elapsed:.1f}s"
            )

        if patch_approved:
            submitted = True
            stop_reason = "patch_submitted"
            trajectory.append(turn_record)
            break

        # Checkpoint 1 fallback: if agent reaches 1/3 budget without calling submit_plan or editing.
        if (
            supervision.condition == "checkpoint"
            and not supervision.checkpoint_1_done
            and iterations == midpoint_iter
            and not edited_this_turn
        ):
            cp_guidance = supervision.on_checkpoint_1_fallback(
                iteration=iterations,
                reason=f"exploration_milestone_iter_{midpoint_iter}",
                actions_summary="\n".join(action_summaries),
                thought_summary=thought_summary,
            )
            if cp_guidance:
                guidance_messages.append(cp_guidance)

        # Checkpoint 2 fallback: near budget end, let supervisor review current diff with 2 turns left.
        if (
            supervision.condition == "checkpoint"
            and not supervision.checkpoint_2_done
            and max_iterations >= 4
            and iterations == max_iterations - 2
        ):
            approved, cp_guidance = supervision.on_patch_submitted(
                iteration=iterations,
                summary=f"Pre-budget review (iteration {iterations}/{max_iterations})",
                diff_text=workspace.get_patch(),
                thought_summary=thought_summary,
            )
            if cp_guidance:
                guidance_messages.append(cp_guidance)
            elif approved and workspace.get_patch().strip():
                # Supervisor explicitly approved the existing diff near budget end.
                submitted = True
                stop_reason = "checkpoint_approved"
                trajectory.append(turn_record)
                break

        if failure_trigger_reason is not None:
            ft_guidance = supervision.on_failure_triggered(
                iteration=iterations,
                reason=failure_trigger_reason,
                last_output=last_failure_output,
                diff_stat=workspace.diff_stat(),
                thought_summary=thought_summary,
            )
            if ft_guidance:
                guidance_messages.append(ft_guidance)

        if supervision.condition == "continuous":
            cont_guidance = supervision.on_step_completed(
                iteration=iterations,
                actions_summary="\n".join(action_summaries),
                diff_stat=workspace.diff_stat(),
                thought_summary=thought_summary,
                output_preview="\n".join(output_previews),
            )
            if cont_guidance:
                guidance_messages.append(cont_guidance)

        if guidance_messages:
            combined_guidance = _sanitize_text("\n\n".join(guidance_messages))
            turn_record["guidance_injected"] = guidance_messages
            next_steps.append(
                {
                    "type": "user_input",
                    "content": [
                        {
                            "type": "text",
                            "text": f"[HUMAN SUPERVISOR GUIDANCE]\n{combined_guidance}",
                        }
                    ],
                }
            )

        trajectory.append(turn_record)
        next_input = next_steps

    wall_clock_seconds = time.perf_counter() - wall_start
    return AgentRunResult(
        patch=workspace.get_patch(),
        submitted=submitted,
        stop_reason=stop_reason,
        iterations=iterations,
        agent_seconds=agent_seconds,
        supervision_seconds=supervision.supervision_seconds,
        wall_clock_seconds=wall_clock_seconds,
        input_tokens=total_input_tokens,
        output_tokens=total_raw_output_tokens + total_thought_tokens,
        raw_output_tokens=total_raw_output_tokens,
        thought_tokens=total_thought_tokens,
        cached_tokens=total_cached_tokens,
        intervention_count=supervision.intervention_count,
        supervision_events=supervision.serialized_events(),
        trajectory=trajectory,
    )
