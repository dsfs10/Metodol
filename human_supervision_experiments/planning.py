import csv
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from .tasks import Task

CONDITIONS = (
    "autonomous",
    "checkpoint",
    "failure_triggered",
    "continuous",
)
SUPERVISED_CONDITIONS = (
    "checkpoint",
    "failure_triggered",
    "continuous",
)
DESIGN_MODES = (
    "single_supervisor",
    "latin_square",
    "full",
)

TRIAL_TEMPLATE_COLUMNS = (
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


def _trial_record(
    task: Task,
    condition: str,
    repetition: int,
    order_index: int,
    supervisor_id: str | None,
) -> dict[str, object]:
    return {
        "trial_id": f"{task.task_id}__{condition}__r{repetition}",
        **asdict(task),
        "stratum": task.stratum(),
        "condition": condition,
        "repetition": repetition,
        "order_index": order_index,
        "supervisor_id": supervisor_id,
    }


def _summarize_allocation(trials: list[dict[str, object]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for condition in CONDITIONS:
        by_stratum: dict[str, int] = defaultdict(int)
        for trial in trials:
            if trial["condition"] == condition:
                by_stratum[str(trial["stratum"])] += 1
        if by_stratum:
            summary[condition] = dict(sorted(by_stratum.items()))
    return summary


def create_single_supervisor_plan(
    tasks: list[Task],
    seed: int,
    supervisor_id: str = "supervisor_1",
    autonomous_on_all: bool = True,
) -> dict[str, object]:
    """Plan a 1-supervisor experiment with zero human carryover bias.

    Each task is assigned to at most one supervised condition via stratified
    allocation by task difficulty/complexity so the single supervisor never
    evaluates the same task more than once. When ``autonomous_on_all`` is True
    (default), every task also runs unattended under ``autonomous``, enabling
    paired comparisons against the baseline and stratified independent
    comparisons across supervised strategies.
    """
    if not tasks:
        raise ValueError("é necessário fornecer pelo menos uma tarefa")
    supervisor_clean = supervisor_id.strip()
    if not supervisor_clean:
        raise ValueError("supervisor_id deve ser não vazio")

    randomizer = random.Random(seed)
    by_stratum: dict[str, list[Task]] = defaultdict(list)
    for task in tasks:
        by_stratum[task.stratum()].append(task)

    target_conditions = SUPERVISED_CONDITIONS if autonomous_on_all else CONDITIONS
    assignments: list[tuple[Task, str]] = []
    # Track cumulative counts across strata so overall condition sizes stay balanced
    # even when individual strata are not exact multiples of len(target_conditions).
    global_counts = {condition: 0 for condition in target_conditions}

    for stratum in sorted(by_stratum):
        stratum_tasks = list(by_stratum[stratum])
        randomizer.shuffle(stratum_tasks)
        local_counts = {condition: 0 for condition in target_conditions}
        for task in stratum_tasks:
            candidates = list(target_conditions)
            randomizer.shuffle(candidates)
            chosen = min(candidates, key=lambda c: (local_counts[c], global_counts[c]))
            local_counts[chosen] += 1
            global_counts[chosen] += 1
            assignments.append((task, chosen))

    raw_trials: list[dict[str, object]] = []
    for task, assigned_condition in assignments:
        if autonomous_on_all:
            raw_trials.append(
                _trial_record(
                    task=task,
                    condition="autonomous",
                    repetition=1,
                    order_index=0,
                    supervisor_id=None,
                )
            )
            raw_trials.append(
                _trial_record(
                    task=task,
                    condition=assigned_condition,
                    repetition=1,
                    order_index=0,
                    supervisor_id=supervisor_clean,
                )
            )
        else:
            raw_trials.append(
                _trial_record(
                    task=task,
                    condition=assigned_condition,
                    repetition=1,
                    order_index=0,
                    supervisor_id=None if assigned_condition == "autonomous" else supervisor_clean,
                )
            )

    # Randomize execution order globally to mitigate fatigue effects across sessions.
    # Autonomous runs are scheduled separately from supervised runs or interleaved randomly;
    # keep autonomous runs first (unattended batch) and randomize supervised execution order,
    # while recording global execution_order for traceability.
    autonomous_trials = [t for t in raw_trials if t["condition"] == "autonomous"]
    supervised_trials = [t for t in raw_trials if t["condition"] != "autonomous"]
    randomizer.shuffle(autonomous_trials)
    randomizer.shuffle(supervised_trials)

    trials: list[dict[str, object]] = []
    for order_index, trial in enumerate(autonomous_trials + supervised_trials, start=1):
        trial["order_index"] = order_index
        trials.append(trial)

    return {
        "schema_version": 2,
        "design": "single_supervisor",
        "autonomous_on_all": autonomous_on_all,
        "random_seed": seed,
        "repetitions": 1,
        "supervisors": [supervisor_clean],
        "conditions": list(CONDITIONS),
        "allocation_summary": _summarize_allocation(trials),
        "trials": trials,
    }


def create_latin_square_plan(
    tasks: list[Task],
    supervisors: list[str],
    seed: int,
) -> dict[str, object]:
    """Plan a multi-supervisor counterbalanced Latin-square experiment.

    Requires at least 3 distinct supervisors (one per supervised condition) so
    that every task is evaluated under all 4 conditions while no supervisor
    ever sees the same task twice.
    """
    if not tasks:
        raise ValueError("é necessário fornecer pelo menos uma tarefa")
    clean_supervisors = [s.strip() for s in supervisors if s.strip()]
    if len(set(clean_supervisors)) != len(clean_supervisors) or len(clean_supervisors) < len(
        SUPERVISED_CONDITIONS
    ):
        raise ValueError(
            "o design latin_square exige pelo menos 3 supervisores distintos (um por condição supervisionada)"
        )

    randomizer = random.Random(seed)
    by_stratum: dict[str, list[Task]] = defaultdict(list)
    for task in tasks:
        by_stratum[task.stratum()].append(task)

    ordered_tasks: list[Task] = []
    for stratum in sorted(by_stratum):
        stratum_tasks = list(by_stratum[stratum])
        randomizer.shuffle(stratum_tasks)
        ordered_tasks.extend(stratum_tasks)

    sup_count = len(clean_supervisors)
    trials: list[dict[str, object]] = []
    for task_index, task in enumerate(ordered_tasks):
        # Pick 3 distinct supervisors cyclically and rotate condition assignment by task_index.
        assigned_sups = [
            clean_supervisors[(task_index + offset) % sup_count]
            for offset in range(len(SUPERVISED_CONDITIONS))
        ]
        condition_to_sup = {
            "autonomous": None,
            **{
                condition: assigned_sups[(task_index + idx) % len(SUPERVISED_CONDITIONS)]
                for idx, condition in enumerate(SUPERVISED_CONDITIONS)
            },
        }
        order = list(CONDITIONS)
        randomizer.shuffle(order)
        for order_index, condition in enumerate(order, start=1):
            trials.append(
                _trial_record(
                    task=task,
                    condition=condition,
                    repetition=1,
                    order_index=order_index,
                    supervisor_id=condition_to_sup[condition],
                )
            )

    return {
        "schema_version": 2,
        "design": "latin_square",
        "autonomous_on_all": True,
        "random_seed": seed,
        "repetitions": 1,
        "supervisors": clean_supervisors,
        "conditions": list(CONDITIONS),
        "allocation_summary": _summarize_allocation(trials),
        "trials": trials,
    }


def create_plan(
    tasks: list[Task],
    repetitions: int = 1,
    seed: int = 42,
    design: str = "full",
    supervisors: list[str] | None = None,
    autonomous_on_all: bool = True,
) -> dict[str, object]:
    if design not in DESIGN_MODES:
        raise ValueError(f"design desconhecido: {design} (use um de {', '.join(DESIGN_MODES)})")
    if repetitions < 1:
        raise ValueError("repetitions deve ser pelo menos 1")
    if not tasks:
        raise ValueError("é necessário fornecer pelo menos uma tarefa")

    if design == "single_supervisor":
        if repetitions != 1:
            raise ValueError(
                "single_supervisor exige repetitions=1 para evitar efeito de aprendizagem (carryover)"
            )
        sup_list = supervisors or ["supervisor_1"]
        if len(sup_list) != 1:
            raise ValueError("single_supervisor aceita exatamente 1 supervisor")
        return create_single_supervisor_plan(
            tasks=tasks,
            seed=seed,
            supervisor_id=sup_list[0],
            autonomous_on_all=autonomous_on_all,
        )

    if design == "latin_square":
        if repetitions != 1:
            raise ValueError(
                "latin_square exige repetitions=1 para evitar efeito de aprendizagem (carryover)"
            )
        return create_latin_square_plan(
            tasks=tasks,
            supervisors=supervisors or [],
            seed=seed,
        )

    # Legacy full factorial design (all conditions per task and repetition).
    randomizer = random.Random(seed)
    trials: list[dict[str, object]] = []
    for task in tasks:
        for repetition in range(1, repetitions + 1):
            order = list(CONDITIONS)
            randomizer.shuffle(order)
            for order_index, condition in enumerate(order, start=1):
                trials.append(
                    _trial_record(
                        task=task,
                        condition=condition,
                        repetition=repetition,
                        order_index=order_index,
                        supervisor_id=None,
                    )
                )

    return {
        "schema_version": 2,
        "design": "full",
        "autonomous_on_all": True,
        "random_seed": seed,
        "repetitions": repetitions,
        "supervisors": list(supervisors or []),
        "conditions": list(CONDITIONS),
        "allocation_summary": _summarize_allocation(trials),
        "trials": trials,
    }


def write_trials_template(plan: dict[str, object], path: Path) -> None:
    """Write a pre-populated CSV template ready for recording experimental trials."""
    path.parent.mkdir(parents=True, exist_ok=True)
    trials = plan.get("trials", [])
    assert isinstance(trials, list)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_TEMPLATE_COLUMNS)
        writer.writeheader()
        for trial in trials:
            difficulty = trial.get("difficulty_tier") or trial.get("complexity") or ""
            is_autonomous = trial.get("condition") == "autonomous"
            writer.writerow(
                {
                    "trial_id": trial["trial_id"],
                    "task_id": trial["task_id"],
                    "condition": trial["condition"],
                    "repetition": trial["repetition"],
                    "supervisor_id": trial.get("supervisor_id") or "",
                    "difficulty_tier": difficulty,
                    "gold_patch_lines": "" if trial.get("gold_patch_lines") is None else trial["gold_patch_lines"],
                    "modified_files": "" if trial.get("modified_files") is None else trial["modified_files"],
                    "resolved": "",
                    "agent_seconds": "",
                    "supervision_seconds": "0" if is_autonomous else "",
                    "wall_clock_seconds": "",
                    "iterations": "",
                    "input_tokens": "",
                    "output_tokens": "",
                    "intervention_count": "0" if is_autonomous else "",
                }
            )
