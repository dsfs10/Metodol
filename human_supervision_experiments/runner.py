"""Resumable experiment runner executing plan.json trials with Gemini 4 Hydrogen."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .agent import (
    AGENT_TOOLS,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MODEL,
    DEFAULT_THINKING_LEVEL,
    run_coding_agent,
)
from .planning import CONDITIONS, SUPERVISED_CONDITIONS, TRIAL_TEMPLATE_COLUMNS
from .supervision import PromptFn, SupervisionController
from .tasks import load_tasks
from .workspace import DockerWorkspace, LocalGitWorkspace, RepoWorkspace


def _load_completed_trial_ids(trials_csv: Path) -> set[str]:
    if not trials_csv.exists():
        return set()
    completed: set[str] = set()
    with trials_csv.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            trial_id = (row.get("trial_id") or "").strip()
            # Consider a trial completed if agent_seconds or iterations was recorded.
            if trial_id and ((row.get("iterations") or "").strip() or (row.get("agent_seconds") or "").strip()):
                completed.add(trial_id)
    return completed


def _upsert_trial_row(trials_csv: Path, new_row: dict[str, object]) -> None:
    """Insert or update a single trial row in trials.csv atomically."""
    trials_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(TRIAL_TEMPLATE_COLUMNS)
    rows: list[dict[str, str]] = []
    if trials_csv.exists():
        with trials_csv.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames:
                fieldnames = list(reader.fieldnames)
                rows = list(reader)

    serialized = {k: ("" if new_row.get(k) is None else str(new_row[k])) for k in fieldnames}
    replaced = False
    for idx, existing in enumerate(rows):
        if existing.get("trial_id") == serialized["trial_id"]:
            rows[idx] = serialized
            replaced = True
            break
    if not replaced:
        rows.append(serialized)

    tmp_path = trials_csv.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(trials_csv)


def _append_prediction(predictions_dir: Path, condition: str, model: str, task_id: str, patch: str) -> Path:
    """Upsert one SWE-bench prediction line in predictions/<condition>.jsonl."""
    predictions_dir.mkdir(parents=True, exist_ok=True)
    pred_path = predictions_dir / f"{condition}.jsonl"
    existing: dict[str, dict[str, str]] = {}
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[str(rec["instance_id"])] = rec

    existing[task_id] = {
        "instance_id": task_id,
        "model_name_or_path": f"{model}__{condition}",
        "model_patch": patch,
    }
    with pred_path.open("w", encoding="utf-8") as file:
        for rec in existing.values():
            file.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return pred_path


def _write_run_metadata(
    output_dir: Path,
    model: str,
    thinking_level: str,
    max_iterations: int,
    seed: int,
    backend: str,
    docker_image: str,
    command_timeout: int,
) -> Path:
    try:
        genai_version = importlib.metadata.version("google-genai")
    except importlib.metadata.PackageNotFoundError:
        genai_version = "not-installed"

    meta = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "thinking_level": thinking_level,
        "max_iterations": max_iterations,
        "seed": seed,
        "backend": backend,
        "docker_image": docker_image if backend == "docker" else None,
        "command_timeout_seconds": command_timeout,
        "python_version": platform.python_version(),
        "google_genai_version": genai_version,
        "tool_names": [tool["name"] for tool in AGENT_TOOLS],
    }
    meta_path = output_dir / "run_metadata.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta_path


def _condition_matches(condition: str, filter_value: str) -> bool:
    if filter_value == "all":
        return True
    if filter_value == "supervised":
        return condition in SUPERVISED_CONDITIONS
    return condition == filter_value


def run_experiment_plan(
    plan_path: Path,
    output_dir: Path,
    tasks_path: Path | None = None,
    condition_filter: str = "all",
    model: str = DEFAULT_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    seed: int = 42,
    backend: str = "local_git",
    docker_image: str = "python:3.11-slim",
    repo_cache_dir: Path | None = None,
    command_timeout: int = 120,
    limit: int | None = None,
    resume: bool = True,
    client: Any | None = None,
    prompt_fn: PromptFn | None = None,
    source_repo_map: dict[str, Path] | None = None,
) -> dict[str, object]:
    """Execute planned trials, saving trajectories, SWE-bench predictions, and trials.csv."""
    if condition_filter not in {"all", "supervised", *CONDITIONS}:
        raise ValueError(f"filtro de condição inválido: {condition_filter}")
    if backend not in {"local_git", "docker"}:
        raise ValueError(f"backend inválido: {backend} (use 'local_git' ou 'docker')")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    trials = list(plan.get("trials", []))

    task_statements: dict[str, str] = {}
    if tasks_path is not None:
        for task in load_tasks(tasks_path):
            if task.problem_statement:
                task_statements[task.task_id] = task.problem_statement

    output_dir.mkdir(parents=True, exist_ok=True)
    trials_csv = output_dir / "trials.csv"
    trajectories_dir = output_dir / "trajectories"
    predictions_dir = output_dir / "predictions"
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = repo_cache_dir or (output_dir / "repo_cache")

    _write_run_metadata(
        output_dir=output_dir,
        model=model,
        thinking_level=thinking_level,
        max_iterations=max_iterations,
        seed=seed,
        backend=backend,
        docker_image=docker_image,
        command_timeout=command_timeout,
    )

    completed_ids = _load_completed_trial_ids(trials_csv) if resume else set()
    executed = 0
    skipped = 0

    for trial in trials:
        trial_id = str(trial["trial_id"])
        condition = str(trial["condition"])
        if not _condition_matches(condition, condition_filter):
            continue
        if trial_id in completed_ids:
            skipped += 1
            continue
        if limit is not None and executed >= limit:
            break

        task_id = str(trial["task_id"])
        repository = str(trial["repository"])
        base_commit = str(trial["base_commit"])
        problem_statement = str(trial.get("problem_statement") or task_statements.get(task_id) or "").strip()
        if not problem_statement:
            raise ValueError(
                f"{trial_id}: problem_statement ausente no plano e em --tasks para a tarefa {task_id}"
            )

        print(f"\n>>> Running [{executed + 1}] {trial_id} ({repository} @ {base_commit[:10]}) [{condition}]")
        source_repo = source_repo_map.get(repository) if source_repo_map else None
        live_workspace_dir = output_dir / "workspaces" / trial_id

        workspace: RepoWorkspace
        if backend == "docker":
            workspace = DockerWorkspace(
                repository=repository,
                base_commit=base_commit,
                cache_dir=cache_dir,
                docker_image=docker_image,
                command_timeout=command_timeout,
                source_repo_path=source_repo,
                workspace_dir=live_workspace_dir,
                task_id=task_id,
            )
        else:
            workspace = LocalGitWorkspace(
                repository=repository,
                base_commit=base_commit,
                cache_dir=cache_dir,
                command_timeout=command_timeout,
                source_repo_path=source_repo,
                workspace_dir=live_workspace_dir,
            )

        supervision = SupervisionController(condition=condition, prompt_fn=prompt_fn)
        try:
            result = run_coding_agent(
                task_id=task_id,
                repository=repository,
                problem_statement=problem_statement,
                workspace=workspace,
                supervision=supervision,
                model=model,
                max_iterations=max_iterations,
                thinking_level=thinking_level,
                seed=seed,
                client=client,
                difficulty_tier=str(trial.get("difficulty_tier") or trial.get("complexity") or "") or None,
            )
        finally:
            workspace.cleanup()

        trajectory_payload = {
            "trial_id": trial_id,
            "task_id": task_id,
            "repository": repository,
            "base_commit": base_commit,
            "condition": condition,
            "repetition": trial.get("repetition", 1),
            "supervisor_id": trial.get("supervisor_id"),
            "model": model,
            "thinking_level": thinking_level,
            "stop_reason": result.stop_reason,
            "submitted": result.submitted,
            "iterations": result.iterations,
            "agent_seconds": round(result.agent_seconds, 3),
            "supervision_seconds": round(result.supervision_seconds, 3),
            "wall_clock_seconds": round(result.wall_clock_seconds, 3),
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "raw_output_tokens": result.raw_output_tokens,
            "thought_tokens": result.thought_tokens,
            "cached_tokens": result.cached_tokens,
            "intervention_count": result.intervention_count,
            "supervision_events": result.supervision_events,
            "patch": result.patch,
            "trajectory": result.trajectory,
        }
        (trajectories_dir / f"{trial_id}.json").write_text(
            json.dumps(trajectory_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _append_prediction(predictions_dir, condition, model, task_id, result.patch)

        row: dict[str, object] = {
            "trial_id": trial_id,
            "task_id": task_id,
            "condition": condition,
            "repetition": trial.get("repetition", 1),
            "supervisor_id": trial.get("supervisor_id") or "",
            "difficulty_tier": trial.get("difficulty_tier") or trial.get("complexity") or "",
            "gold_patch_lines": "" if trial.get("gold_patch_lines") is None else trial["gold_patch_lines"],
            "modified_files": "" if trial.get("modified_files") is None else trial["modified_files"],
            "resolved": "",
            "agent_seconds": f"{result.agent_seconds:.3f}",
            "supervision_seconds": f"{result.supervision_seconds:.3f}",
            "wall_clock_seconds": f"{result.wall_clock_seconds:.3f}",
            "iterations": result.iterations,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "intervention_count": result.intervention_count,
        }
        _upsert_trial_row(trials_csv, row)
        executed += 1

    return {
        "executed": executed,
        "skipped": skipped,
        "trials_csv": str(trials_csv),
        "predictions_dir": str(predictions_dir),
        "trajectories_dir": str(trajectories_dir),
    }
