from __future__ import annotations

import csv
import itertools
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .planning import CONDITIONS, SUPERVISED_CONDITIONS
from .stats import (
    chi_square_contingency,
    cochrans_q_test,
    descriptive_stats,
    fisher_exact_2x2,
    friedman_test,
    holm_bonferroni,
    kruskal_wallis_test,
    mann_whitney_u,
    mcnemar_test,
    wilcoxon_signed_rank,
)
from .tasks import Task, load_tasks

BASE_REQUIRED_COLUMNS = {
    "trial_id",
    "task_id",
    "condition",
    "repetition",
    "resolved",
    "iterations",
    "input_tokens",
    "output_tokens",
    "intervention_count",
    "supervision_seconds",
}
INTEGER_COLUMNS = {
    "repetition",
    "iterations",
    "input_tokens",
    "output_tokens",
    "intervention_count",
    "gold_patch_lines",
    "modified_files",
}
FLOAT_COLUMNS = {
    "agent_seconds",
    "wall_clock_seconds",
    "duration_seconds",
    "supervision_seconds",
}

SUMMARY_METRICS = (
    "agent_seconds",
    "wall_clock_seconds",
    "supervision_seconds",
    "iterations",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "intervention_count",
)

RQ2_METRICS = (
    "agent_seconds",
    "wall_clock_seconds",
    "iterations",
    "input_tokens",
    "output_tokens",
    "total_tokens",
)

SUMMARY_COLUMNS = (
    "condition",
    "runs",
    "unique_tasks",
    "resolved_count",
    "resolution_rate",
    *(
        f"{metric}_{stat}"
        for metric in SUMMARY_METRICS
        for stat in ("mean", "median", "iqr", "stdev")
    ),
)


@dataclass(frozen=True)
class TrialRecord:
    trial_id: str
    task_id: str
    condition: str
    repetition: int
    resolved: bool
    agent_seconds: float | None
    wall_clock_seconds: float | None
    supervision_seconds: float | None
    iterations: int | None
    input_tokens: int | None
    output_tokens: int | None
    intervention_count: int | None
    supervisor_id: str | None = None
    difficulty_tier: str | None = None
    gold_patch_lines: int | None = None
    modified_files: int | None = None

    @property
    def total_tokens(self) -> int | None:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens

    def metric_value(self, metric: str) -> float | None:
        if metric == "total_tokens":
            val = self.total_tokens
            return float(val) if val is not None else None
        val = getattr(self, metric)
        return float(val) if val is not None else None


def _parse_number(
    row: dict[str, str],
    column: str,
    trial_id: str,
    required: bool = False,
) -> float | None:
    raw_value = row.get(column)
    if raw_value is None:
        if required:
            raise ValueError(f"{trial_id}: valor ausente na coluna {column}")
        return None
    raw = raw_value.strip()
    if not raw:
        if column == "repetition":
            raise ValueError(f"{trial_id}: repetition é obrigatório")
        return None
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{trial_id}: {column} deve ser numérico ou vazio") from error
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{trial_id}: {column} deve ser um número finito não negativo")
    if column in INTEGER_COLUMNS and not value.is_integer():
        raise ValueError(f"{trial_id}: {column} deve ser um número inteiro")
    if column == "repetition" and value < 1:
        raise ValueError(f"{trial_id}: repetition deve ser pelo menos 1")
    return value


def _to_int(value: float | None) -> int | None:
    return int(value) if value is not None else None


def load_trials(path: Path, tasks_path: Path | None = None) -> list[TrialRecord]:
    task_lookup: dict[str, Task] = {}
    if tasks_path is not None:
        task_lookup = {task.task_id: task for task in load_tasks(tasks_path)}

    records: list[TrialRecord] = []
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: CSV sem cabeçalho")
        fieldnames = set(reader.fieldnames)
        missing = BASE_REQUIRED_COLUMNS - fieldnames
        if missing:
            raise ValueError(f"{path}: colunas obrigatórias ausentes: {', '.join(sorted(missing))}")

        has_new_time = "agent_seconds" in fieldnames or "wall_clock_seconds" in fieldnames
        has_legacy_time = "duration_seconds" in fieldnames
        if not has_new_time and not has_legacy_time:
            raise ValueError(
                f"{path}: informe colunas de tempo (agent_seconds/wall_clock_seconds ou duration_seconds)"
            )

        required_in_file = set(BASE_REQUIRED_COLUMNS)
        for col in ("agent_seconds", "wall_clock_seconds", "duration_seconds"):
            if col in fieldnames:
                required_in_file.add(col)

        seen_trials: set[str] = set()
        for line_number, row in enumerate(reader, start=2):
            missing_values = [column for column in required_in_file if row.get(column) is None]
            if missing_values:
                raise ValueError(
                    f"{path}:{line_number}: valores ausentes: {', '.join(sorted(missing_values))}"
                )

            trial_id = row["trial_id"].strip()
            if not trial_id:
                raise ValueError(f"{path}:{line_number}: trial_id vazio")
            if trial_id in seen_trials:
                raise ValueError(f"{path}:{line_number}: trial_id duplicado: {trial_id}")
            seen_trials.add(trial_id)

            condition = row["condition"].strip()
            if condition not in CONDITIONS:
                raise ValueError(f"{path}:{line_number}: condição desconhecida: {condition}")

            task_id = row["task_id"].strip()
            if not task_id:
                raise ValueError(f"{path}:{line_number}: task_id vazio")

            resolved_raw = row["resolved"].strip().lower()
            if resolved_raw not in {"true", "false", "1", "0"}:
                raise ValueError(f"{trial_id}: resolved deve ser true/false ou 1/0")
            resolved = resolved_raw in {"true", "1"}

            repetition = _to_int(_parse_number(row, "repetition", trial_id, required=True))
            assert repetition is not None
            iterations = _to_int(_parse_number(row, "iterations", trial_id, required=True))
            input_tokens = _to_int(_parse_number(row, "input_tokens", trial_id, required=True))
            output_tokens = _to_int(_parse_number(row, "output_tokens", trial_id, required=True))
            intervention_count = _to_int(_parse_number(row, "intervention_count", trial_id, required=True))
            supervision_seconds = _parse_number(row, "supervision_seconds", trial_id, required=True)

            agent_seconds = _parse_number(row, "agent_seconds", trial_id) if "agent_seconds" in fieldnames else None
            wall_clock_seconds = (
                _parse_number(row, "wall_clock_seconds", trial_id)
                if "wall_clock_seconds" in fieldnames
                else None
            )
            legacy_duration = (
                _parse_number(row, "duration_seconds", trial_id)
                if "duration_seconds" in fieldnames
                else None
            )
            if wall_clock_seconds is None and legacy_duration is not None:
                wall_clock_seconds = legacy_duration
            if agent_seconds is None and legacy_duration is not None and not has_new_time:
                if supervision_seconds is not None and legacy_duration >= supervision_seconds:
                    agent_seconds = legacy_duration - supervision_seconds
                else:
                    agent_seconds = legacy_duration

            supervisor_id = (row.get("supervisor_id") or "").strip() or None
            task_meta = task_lookup.get(task_id)

            difficulty_tier = (
                (row.get("difficulty_tier") or "").strip()
                or (row.get("complexity") or "").strip()
                or (task_meta.difficulty_tier if task_meta else None)
                or (task_meta.complexity if task_meta else None)
                or None
            )
            gold_patch_lines = _to_int(_parse_number(row, "gold_patch_lines", trial_id))
            if gold_patch_lines is None and task_meta is not None:
                gold_patch_lines = task_meta.gold_patch_lines

            modified_files = _to_int(_parse_number(row, "modified_files", trial_id))
            if modified_files is None and task_meta is not None:
                modified_files = task_meta.modified_files

            records.append(
                TrialRecord(
                    trial_id=trial_id,
                    task_id=task_id,
                    condition=condition,
                    repetition=repetition,
                    resolved=resolved,
                    agent_seconds=agent_seconds,
                    wall_clock_seconds=wall_clock_seconds,
                    supervision_seconds=supervision_seconds,
                    iterations=iterations,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    intervention_count=intervention_count,
                    supervisor_id=supervisor_id,
                    difficulty_tier=difficulty_tier,
                    gold_patch_lines=gold_patch_lines,
                    modified_files=modified_files,
                )
            )
    return records


def summarize_results(path: Path, tasks_path: Path | None = None) -> list[dict[str, object]]:
    records = load_trials(path, tasks_path=tasks_path)
    grouped: dict[str, list[TrialRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.condition].append(rec)

    output: list[dict[str, object]] = []
    for condition in CONDITIONS:
        rows = grouped.get(condition, [])
        if not rows:
            continue
        resolved_count = sum(1 for r in rows if r.resolved)
        summary: dict[str, object] = {
            "condition": condition,
            "runs": len(rows),
            "unique_tasks": len({r.task_id for r in rows}),
            "resolved_count": resolved_count,
            "resolution_rate": resolved_count / len(rows),
        }
        for metric in SUMMARY_METRICS:
            values = [v for r in rows if (v := r.metric_value(metric)) is not None]
            stats = descriptive_stats(values)
            summary[f"{metric}_mean"] = stats["mean"]
            summary[f"{metric}_median"] = stats["median"]
            summary[f"{metric}_iqr"] = stats["iqr"]
            summary[f"{metric}_stdev"] = stats["stdev"]
        output.append(summary)
    return output


def write_summary(path: Path, summary: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary)


def _aggregate_task_condition(
    records: list[TrialRecord],
) -> dict[str, dict[str, dict[str, object]]]:
    """Aggregate per (condition, task_id) so paired tests operate cleanly on one value per task."""
    grouped: dict[tuple[str, str], list[TrialRecord]] = defaultdict(list)
    for rec in records:
        grouped[(rec.condition, rec.task_id)].append(rec)

    by_condition: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for (condition, task_id), recs in grouped.items():
        resolved_rate = sum(1 for r in recs if r.resolved) / len(recs)
        agg: dict[str, object] = {
            "resolved": resolved_rate >= 0.5,
            "resolution_rate": resolved_rate,
        }
        for metric in SUMMARY_METRICS:
            vals = [v for r in recs if (v := r.metric_value(metric)) is not None]
            agg[metric] = statistics.mean(vals) if vals else None
        by_condition[condition][task_id] = agg
    return by_condition


def _detect_design(by_condition: dict[str, dict[str, dict[str, object]]]) -> str:
    present = [c for c in CONDITIONS if c in by_condition]
    if len(present) < 2:
        return "single_condition"

    task_sets = {c: set(by_condition[c].keys()) for c in present}
    common_all = set.intersection(*task_sets.values())
    if len(present) >= 2 and all(len(task_sets[c]) == len(common_all) and len(common_all) > 0 for c in present):
        return "fully_paired"

    present_sup = [c for c in SUPERVISED_CONDITIONS if c in task_sets]
    sup_overlap = any(
        bool(task_sets[a] & task_sets[b]) for a, b in itertools.combinations(present_sup, 2)
    )
    if "autonomous" in task_sets and present_sup and not sup_overlap:
        auto_overlaps_all_sup = all(bool(task_sets["autonomous"] & task_sets[c]) for c in present_sup)
        if auto_overlaps_all_sup:
            return "single_supervisor_paired_baseline"

    return "independent"


def _check_carryover(records: list[TrialRecord]) -> list[dict[str, object]]:
    seen: dict[tuple[str, str], list[str]] = defaultdict(list)
    for rec in records:
        if rec.supervisor_id:
            seen[(rec.supervisor_id, rec.task_id)].append(rec.condition)
    violations: list[dict[str, object]] = []
    for (supervisor_id, task_id), conditions in sorted(seen.items()):
        if len(conditions) > 1:
            violations.append(
                {
                    "supervisor_id": supervisor_id,
                    "task_id": task_id,
                    "conditions": conditions,
                }
            )
    return violations


def _apply_holm(comparisons: list[dict[str, object]]) -> list[dict[str, object]]:
    raw_ps = [comp.get("p_value") for comp in comparisons]
    adj_ps = holm_bonferroni([p if isinstance(p, (int, float)) else None for p in raw_ps])
    for comp, adj_p in zip(comparisons, adj_ps):
        comp["p_adjusted"] = adj_p
    return comparisons


def _analyze_rq1(
    by_condition: dict[str, dict[str, dict[str, object]]],
    design: str,
) -> dict[str, object]:
    present = [c for c in CONDITIONS if c in by_condition]
    result: dict[str, object] = {"design_used": design}

    if design == "fully_paired":
        common_tasks = sorted(set.intersection(*(set(by_condition[c]) for c in present)))
        matrix = [[bool(by_condition[c][tid]["resolved"]) for c in present] for tid in common_tasks]
        result["omnibus"] = {
            "conditions": present,
            **cochrans_q_test(matrix),
        }
        pairwise: list[dict[str, object]] = []
        for cond_a, cond_b in itertools.combinations(present, 2):
            a_vals = [bool(by_condition[cond_a][tid]["resolved"]) for tid in common_tasks]
            b_vals = [bool(by_condition[cond_b][tid]["resolved"]) for tid in common_tasks]
            pairwise.append({"condition_a": cond_a, "condition_b": cond_b, **mcnemar_test(a_vals, b_vals)})
        result["pairwise"] = _apply_holm(pairwise)
        return result

    if design == "single_supervisor_paired_baseline":
        present_sup = [c for c in SUPERVISED_CONDITIONS if c in by_condition]
        vs_baseline: list[dict[str, object]] = []
        for cond in present_sup:
            shared = sorted(set(by_condition["autonomous"]) & set(by_condition[cond]))
            a_vals = [bool(by_condition["autonomous"][tid]["resolved"]) for tid in shared]
            b_vals = [bool(by_condition[cond][tid]["resolved"]) for tid in shared]
            vs_baseline.append(
                {"condition_a": "autonomous", "condition_b": cond, **mcnemar_test(a_vals, b_vals)}
            )
        result["vs_baseline_paired"] = _apply_holm(vs_baseline)

        groups = [
            (
                sum(1 for rec in by_condition[c].values() if rec["resolved"]),
                len(by_condition[c]),
            )
            for c in present_sup
        ]
        result["supervised_omnibus"] = {
            "conditions": present_sup,
            **chi_square_contingency(groups),
        }
        sup_pairwise: list[dict[str, object]] = []
        for cond_a, cond_b in itertools.combinations(present_sup, 2):
            a_pos = sum(1 for rec in by_condition[cond_a].values() if rec["resolved"])
            b_pos = sum(1 for rec in by_condition[cond_b].values() if rec["resolved"])
            sup_pairwise.append(
                {
                    "condition_a": cond_a,
                    "condition_b": cond_b,
                    **fisher_exact_2x2(a_pos, len(by_condition[cond_a]), b_pos, len(by_condition[cond_b])),
                }
            )
        result["supervised_pairwise"] = _apply_holm(sup_pairwise)
        return result

    # Independent design across all present conditions.
    groups = [
        (sum(1 for rec in by_condition[c].values() if rec["resolved"]), len(by_condition[c]))
        for c in present
    ]
    result["omnibus"] = {"conditions": present, **chi_square_contingency(groups)}
    pairwise = []
    for cond_a, cond_b in itertools.combinations(present, 2):
        a_pos = sum(1 for rec in by_condition[cond_a].values() if rec["resolved"])
        b_pos = sum(1 for rec in by_condition[cond_b].values() if rec["resolved"])
        pairwise.append(
            {
                "condition_a": cond_a,
                "condition_b": cond_b,
                **fisher_exact_2x2(a_pos, len(by_condition[cond_a]), b_pos, len(by_condition[cond_b])),
            }
        )
    result["pairwise"] = _apply_holm(pairwise)
    return result


def _analyze_rq2(
    by_condition: dict[str, dict[str, dict[str, object]]],
    design: str,
) -> dict[str, object]:
    present = [c for c in CONDITIONS if c in by_condition]
    metrics_out: dict[str, object] = {}

    for metric in RQ2_METRICS:
        if design == "fully_paired":
            common_tasks = sorted(
                tid
                for tid in set.intersection(*(set(by_condition[c]) for c in present))
                if all(by_condition[c][tid][metric] is not None for c in present)
            )
            matrix = [[float(by_condition[c][tid][metric]) for c in present] for tid in common_tasks]
            pairwise: list[dict[str, object]] = []
            for cond_a, cond_b in itertools.combinations(present, 2):
                shared = sorted(
                    tid
                    for tid in (set(by_condition[cond_a]) & set(by_condition[cond_b]))
                    if by_condition[cond_a][tid][metric] is not None
                    and by_condition[cond_b][tid][metric] is not None
                )
                x = [float(by_condition[cond_a][tid][metric]) for tid in shared]
                y = [float(by_condition[cond_b][tid][metric]) for tid in shared]
                pairwise.append(
                    {"condition_a": cond_a, "condition_b": cond_b, **wilcoxon_signed_rank(x, y)}
                )
            metrics_out[metric] = {
                "omnibus": {"conditions": present, **friedman_test(matrix)},
                "pairwise": _apply_holm(pairwise),
            }
            continue

        if design == "single_supervisor_paired_baseline":
            present_sup = [c for c in SUPERVISED_CONDITIONS if c in by_condition]
            vs_baseline: list[dict[str, object]] = []
            for cond in present_sup:
                shared = sorted(
                    tid
                    for tid in (set(by_condition["autonomous"]) & set(by_condition[cond]))
                    if by_condition["autonomous"][tid][metric] is not None
                    and by_condition[cond][tid][metric] is not None
                )
                x = [float(by_condition["autonomous"][tid][metric]) for tid in shared]
                y = [float(by_condition[cond][tid][metric]) for tid in shared]
                vs_baseline.append(
                    {"condition_a": "autonomous", "condition_b": cond, **wilcoxon_signed_rank(x, y)}
                )
            groups = [
                [float(rec[metric]) for rec in by_condition[c].values() if rec[metric] is not None]
                for c in present_sup
            ]
            sup_pairwise: list[dict[str, object]] = []
            for cond_a, cond_b in itertools.combinations(present_sup, 2):
                x = [float(rec[metric]) for rec in by_condition[cond_a].values() if rec[metric] is not None]
                y = [float(rec[metric]) for rec in by_condition[cond_b].values() if rec[metric] is not None]
                sup_pairwise.append(
                    {"condition_a": cond_a, "condition_b": cond_b, **mann_whitney_u(x, y)}
                )
            metrics_out[metric] = {
                "vs_baseline_paired": _apply_holm(vs_baseline),
                "supervised_omnibus": {"conditions": present_sup, **kruskal_wallis_test(groups)},
                "supervised_pairwise": _apply_holm(sup_pairwise),
            }
            continue

        groups = [
            [float(rec[metric]) for rec in by_condition[c].values() if rec[metric] is not None]
            for c in present
        ]
        pairwise = []
        for cond_a, cond_b in itertools.combinations(present, 2):
            x = [float(rec[metric]) for rec in by_condition[cond_a].values() if rec[metric] is not None]
            y = [float(rec[metric]) for rec in by_condition[cond_b].values() if rec[metric] is not None]
            pairwise.append({"condition_a": cond_a, "condition_b": cond_b, **mann_whitney_u(x, y)})
        metrics_out[metric] = {
            "omnibus": {"conditions": present, **kruskal_wallis_test(groups)},
            "pairwise": _apply_holm(pairwise),
        }

    return {"design_used": design, "metrics": metrics_out}


def _stratify_records(
    records: list[TrialRecord],
    label_fn,
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[TrialRecord]] = defaultdict(list)
    strata_seen: set[str] = set()
    for rec in records:
        stratum = label_fn(rec)
        if stratum is None:
            continue
        strata_seen.add(stratum)
        grouped[(stratum, rec.condition)].append(rec)

    rows: list[dict[str, object]] = []
    for stratum in sorted(strata_seen):
        for condition in CONDITIONS:
            recs = grouped.get((stratum, condition), [])
            if not recs:
                continue
            resolved_count = sum(1 for r in recs if r.resolved)
            agent_vals = [r.agent_seconds for r in recs if r.agent_seconds is not None]
            sup_vals = [r.supervision_seconds for r in recs if r.supervision_seconds is not None]
            tok_vals = [float(r.total_tokens) for r in recs if r.total_tokens is not None]
            rows.append(
                {
                    "stratum": stratum,
                    "condition": condition,
                    "runs": len(recs),
                    "resolved_count": resolved_count,
                    "resolution_rate": resolved_count / len(recs),
                    "agent_seconds_median": descriptive_stats(agent_vals)["median"],
                    "supervision_seconds_median": descriptive_stats(sup_vals)["median"],
                    "total_tokens_median": descriptive_stats(tok_vals)["median"],
                }
            )
    return rows


def _analyze_rq3(records: list[TrialRecord]) -> dict[str, object]:
    by_difficulty = _stratify_records(records, lambda r: r.difficulty_tier)

    by_modified_files = _stratify_records(
        records,
        lambda r: (
            None
            if r.modified_files is None
            else ("single_file" if r.modified_files <= 1 else "multi_file")
        ),
    )

    patch_sizes = sorted({(r.task_id, r.gold_patch_lines) for r in records if r.gold_patch_lines is not None})
    size_values = [size for _, size in patch_sizes]
    by_patch_lines: list[dict[str, object]] = []
    if len(size_values) >= 3:
        t1, t2 = statistics.quantiles(size_values, n=3, method="inclusive")

        def patch_bucket(rec: TrialRecord) -> str | None:
            if rec.gold_patch_lines is None:
                return None
            if rec.gold_patch_lines <= t1:
                return f"small (<={int(round(t1))} LOC)"
            if rec.gold_patch_lines <= t2:
                return f"medium ({int(round(t1)) + 1}-{int(round(t2))} LOC)"
            return f"large (>{int(round(t2))} LOC)"

        by_patch_lines = _stratify_records(records, patch_bucket)
    elif size_values:
        med = statistics.median(size_values)

        def patch_bucket_binary(rec: TrialRecord) -> str | None:
            if rec.gold_patch_lines is None:
                return None
            return f"small (<={int(round(med))} LOC)" if rec.gold_patch_lines <= med else f"large (>{int(round(med))} LOC)"

        by_patch_lines = _stratify_records(records, patch_bucket_binary)

    return {
        "by_difficulty_tier": by_difficulty,
        "by_modified_files": by_modified_files,
        "by_gold_patch_lines": by_patch_lines,
    }


def _analyze_rq4(by_condition: dict[str, dict[str, dict[str, object]]]) -> list[dict[str, object]]:
    present = [c for c in CONDITIONS if c in by_condition]
    rows: list[dict[str, object]] = []

    auto_map = by_condition.get("autonomous", {})
    for cond in present:
        cond_map = by_condition[cond]
        n_tasks = len(cond_map)
        res_rate = sum(1 for rec in cond_map.values() if rec["resolved"]) / n_tasks
        sup_vals = [float(rec["supervision_seconds"]) for rec in cond_map.values() if rec["supervision_seconds"] is not None]
        tok_vals = [float(rec["total_tokens"]) for rec in cond_map.values() if rec["total_tokens"] is not None]
        mean_sup_sec = statistics.mean(sup_vals) if sup_vals else 0.0
        mean_sup_min = mean_sup_sec / 60.0
        mean_tokens = statistics.mean(tok_vals) if tok_vals else None

        # Compare against autonomous on matched paired tasks whenever available.
        paired_tasks = sorted(set(auto_map) & set(cond_map)) if auto_map else []
        if cond == "autonomous":
            baseline_rate = res_rate
            resolution_gain = 0.0
            extra_tokens = 0.0 if mean_tokens is not None else None
            comparison_basis = "baseline"
        elif paired_tasks:
            baseline_rate = sum(1 for tid in paired_tasks if auto_map[tid]["resolved"]) / len(paired_tasks)
            cond_paired_rate = sum(1 for tid in paired_tasks if cond_map[tid]["resolved"]) / len(paired_tasks)
            resolution_gain = cond_paired_rate - baseline_rate
            auto_toks = [
                float(auto_map[tid]["total_tokens"])
                for tid in paired_tasks
                if auto_map[tid]["total_tokens"] is not None and cond_map[tid]["total_tokens"] is not None
            ]
            cond_toks = [
                float(cond_map[tid]["total_tokens"])
                for tid in paired_tasks
                if auto_map[tid]["total_tokens"] is not None and cond_map[tid]["total_tokens"] is not None
            ]
            extra_tokens = (statistics.mean(cond_toks) - statistics.mean(auto_toks)) if auto_toks else None
            comparison_basis = f"paired ({len(paired_tasks)} tasks)"
        elif auto_map:
            baseline_rate = sum(1 for rec in auto_map.values() if rec["resolved"]) / len(auto_map)
            resolution_gain = res_rate - baseline_rate
            auto_toks = [float(rec["total_tokens"]) for rec in auto_map.values() if rec["total_tokens"] is not None]
            extra_tokens = (mean_tokens - statistics.mean(auto_toks)) if (mean_tokens is not None and auto_toks) else None
            comparison_basis = "unpaired"
        else:
            baseline_rate = None
            resolution_gain = None
            extra_tokens = None
            comparison_basis = "no_baseline"

        gain_per_sup_min = (
            (resolution_gain / mean_sup_min)
            if (resolution_gain is not None and mean_sup_min > 0)
            else None
        )
        gain_per_100k_tokens = (
            (resolution_gain / (extra_tokens / 100_000.0))
            if (resolution_gain is not None and extra_tokens is not None and extra_tokens > 0)
            else None
        )

        rows.append(
            {
                "condition": cond,
                "tasks": n_tasks,
                "comparison_basis": comparison_basis,
                "resolution_rate": res_rate,
                "baseline_resolution_rate": baseline_rate,
                "resolution_gain": resolution_gain,
                "mean_supervision_seconds": mean_sup_sec,
                "mean_supervision_minutes": mean_sup_min,
                "mean_total_tokens": mean_tokens,
                "extra_total_tokens": extra_tokens,
                "marginal_gain_per_supervision_min": gain_per_sup_min,
                "marginal_gain_per_100k_tokens": gain_per_100k_tokens,
                "pareto_efficient": True,
            }
        )

    # Identify Pareto frontier maximizing resolution_rate and minimizing supervision_seconds & total_tokens.
    for row in rows:
        r_rate = row["resolution_rate"]
        r_sup = row["mean_supervision_seconds"]
        r_tok = row["mean_total_tokens"]
        dominated = False
        for other in rows:
            if other["condition"] == row["condition"]:
                continue
            o_rate = other["resolution_rate"]
            o_sup = other["mean_supervision_seconds"]
            o_tok = other["mean_total_tokens"]
            tok_ok = True if (r_tok is None or o_tok is None) else (o_tok <= r_tok)
            tok_strict = False if (r_tok is None or o_tok is None) else (o_tok < r_tok)
            if o_rate >= r_rate and o_sup <= r_sup and tok_ok:
                if o_rate > r_rate or o_sup < r_sup or tok_strict:
                    dominated = True
                    break
        row["pareto_efficient"] = not dominated
    return rows


def analyze_experiment(path: Path, tasks_path: Path | None = None) -> dict[str, object]:
    """Run the full RQ1-RQ4 statistical, stratification, and cost-benefit analysis."""
    records = load_trials(path, tasks_path=tasks_path)
    summary = summarize_results(path, tasks_path=tasks_path)
    by_condition = _aggregate_task_condition(records)
    design = _detect_design(by_condition)
    carryover_violations = _check_carryover(records)

    return {
        "design_detected": design,
        "total_trials": len(records),
        "unique_tasks": len({r.task_id for r in records}),
        "carryover_violations": carryover_violations,
        "summary": summary,
        "rq1_effectiveness": _analyze_rq1(by_condition, design),
        "rq2_efficiency_cost": _analyze_rq2(by_condition, design),
        "rq3_complexity": _analyze_rq3(records),
        "rq4_cost_benefit": _analyze_rq4(by_condition),
    }


def _fmt(val: object, digits: int = 2, pct: bool = False) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "--"
    if pct:
        return f"{val * 100:.1f}\\%"
    return f"{val:.{digits}f}"


def _fmt_int_med_iqr(med: object, iqr: object) -> str:
    if med is None or not isinstance(med, (int, float)):
        return "--"
    if iqr is None or not isinstance(iqr, (int, float)):
        return f"{med:,.0f}"
    return f"{med:,.0f} ({iqr:,.0f})"


def _fmt_float_med_iqr(med: object, iqr: object, digits: int = 1) -> str:
    if med is None or not isinstance(med, (int, float)):
        return "--"
    if iqr is None or not isinstance(iqr, (int, float)):
        return f"{med:.{digits}f}"
    return f"{med:.{digits}f} ({iqr:.{digits}f})"


def _tex_escape(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%")


CONDITION_LABELS = {
    "autonomous": "Autonomous",
    "checkpoint": "Checkpoint",
    "failure_triggered": "Failure-Triggered",
    "continuous": "Continuous",
}


def format_latex_tables(report: dict[str, object]) -> str:
    """Render ACM sigconf (booktabs) LaTeX tables for Section 5 & Section 6."""
    summary = report["summary"]
    assert isinstance(summary, list)
    rq4 = report["rq4_cost_benefit"]
    assert isinstance(rq4, list)
    rq3 = report["rq3_complexity"]
    assert isinstance(rq3, dict)

    lines: list[str] = [
        "% Auto-generated by human_supervision_experiments analyze",
        f"% Detected experimental design: {report['design_detected']}",
        "",
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\caption{Summary of performance, execution efficiency, token consumption, and human effort per supervision strategy (median and IQR reported for skewed continuous metrics).}",
        "    \\label{tab:main-results}",
        "    \\begin{tabular}{lrrrrrrrr}",
        "        \\toprule",
        "        \\textbf{Strategy} & \\textbf{$n$} & \\textbf{Resolved} & \\textbf{Agent Time (s)} & \\textbf{Sup. Time (s)} & \\textbf{Iter.} & \\textbf{Input Tok.} & \\textbf{Output Tok.} & \\textbf{Interv.} \\\\",
        "        \\midrule",
    ]
    for row in summary:
        label = CONDITION_LABELS.get(str(row["condition"]), _tex_escape(str(row["condition"])))
        lines.append(
            "        "
            + " & ".join(
                [
                    label,
                    str(row["runs"]),
                    f"{row['resolved_count']}/{row['runs']} ({_fmt(row['resolution_rate'], pct=True)})",
                    _fmt_float_med_iqr(row["agent_seconds_median"], row["agent_seconds_iqr"]),
                    _fmt_float_med_iqr(row["supervision_seconds_median"], row["supervision_seconds_iqr"]),
                    _fmt_float_med_iqr(row["iterations_median"], row["iterations_iqr"]),
                    _fmt_int_med_iqr(row["input_tokens_median"], row["input_tokens_iqr"]),
                    _fmt_int_med_iqr(row["output_tokens_median"], row["output_tokens_iqr"]),
                    _fmt_float_med_iqr(row["intervention_count_median"], row["intervention_count_iqr"]),
                ]
            )
            + " \\\\"
        )
    lines.extend(
        [
            "        \\bottomrule",
            "    \\end{tabular}",
            "\\end{table*}",
            "",
            "\\begin{table}[t]",
            "    \\centering",
            "    \\caption{Cost--benefit trade-offs relative to the autonomous baseline (RQ4).}",
            "    \\label{tab:cost-benefit}",
            "    \\begin{tabular}{lrrrrl}",
            "        \\toprule",
            "        \\textbf{Strategy} & \\textbf{$\\Delta$ Res.} & \\textbf{Sup. (min)} & \\textbf{$\\Delta$/min} & \\textbf{$\\Delta$ Tok.} & \\textbf{Pareto} \\\\",
            "        \\midrule",
        ]
    )
    for row in rq4:
        label = CONDITION_LABELS.get(str(row["condition"]), _tex_escape(str(row["condition"])))
        delta_res = (
            f"{row['resolution_gain'] * 100:+.1f} pp"
            if isinstance(row["resolution_gain"], (int, float))
            else "--"
        )
        gain_min = (
            f"{row['marginal_gain_per_supervision_min'] * 100:+.2f}"
            if isinstance(row["marginal_gain_per_supervision_min"], (int, float))
            else "--"
        )
        delta_tok = (
            f"{row['extra_total_tokens']:+,.0f}"
            if isinstance(row["extra_total_tokens"], (int, float))
            else "--"
        )
        pareto = "Yes" if row["pareto_efficient"] else "No"
        lines.append(
            f"        {label} & {delta_res} & {_fmt(row['mean_supervision_minutes'], 2)} & {gain_min} & {delta_tok} & {pareto} \\\\"
        )
    lines.extend(
        [
            "        \\bottomrule",
            "    \\end{tabular}",
            "\\end{table}",
        ]
    )

    by_diff = rq3.get("by_difficulty_tier", [])
    if isinstance(by_diff, list) and by_diff:
        lines.extend(
            [
                "",
                "\\begin{table}[t]",
                "    \\centering",
                "    \\caption{Task resolution rate stratified by difficulty tier (RQ3).}",
                "    \\label{tab:complexity}",
                "    \\begin{tabular}{llrrr}",
                "        \\toprule",
                "        \\textbf{Difficulty} & \\textbf{Strategy} & \\textbf{$n$} & \\textbf{Resolved} & \\textbf{Sup. Med. (s)} \\\\",
                "        \\midrule",
            ]
        )
        for row in by_diff:
            label = CONDITION_LABELS.get(str(row["condition"]), _tex_escape(str(row["condition"])))
            lines.append(
                f"        {_tex_escape(str(row['stratum']))} & {label} & {row['runs']} & "
                f"{row['resolved_count']}/{row['runs']} ({_fmt(row['resolution_rate'], pct=True)}) & "
                f"{_fmt(row['supervision_seconds_median'], 1)} \\\\"
            )
        lines.extend(
            [
                "        \\bottomrule",
                "    \\end{tabular}",
                "\\end{table}",
            ]
        )

    return "\n".join(lines) + "\n"


def format_markdown_report(report: dict[str, object]) -> str:
    """Render a readable Markdown summary of RQ1-RQ4 results."""
    lines: list[str] = [
        "# Experiment Analysis Report",
        "",
        f"- **Detected design:** `{report['design_detected']}`",
        f"- **Total trials:** {report['total_trials']} ({report['unique_tasks']} unique tasks)",
        f"- **Carryover violations:** {len(report['carryover_violations'])}",
        "",
        "## Descriptive Summary",
        "",
        "| Condition | Runs | Resolved | Agent Time med (IQR) | Sup. Time med (IQR) | Iter med (IQR) | Input Tok med (IQR) | Output Tok med (IQR) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["summary"]:
        lines.append(
            f"| `{row['condition']}` | {row['runs']} | "
            f"{row['resolved_count']}/{row['runs']} ({row['resolution_rate'] * 100:.1f}%) | "
            f"{_fmt_float_med_iqr(row['agent_seconds_median'], row['agent_seconds_iqr'])} | "
            f"{_fmt_float_med_iqr(row['supervision_seconds_median'], row['supervision_seconds_iqr'])} | "
            f"{_fmt_float_med_iqr(row['iterations_median'], row['iterations_iqr'])} | "
            f"{_fmt_int_med_iqr(row['input_tokens_median'], row['input_tokens_iqr'])} | "
            f"{_fmt_int_med_iqr(row['output_tokens_median'], row['output_tokens_iqr'])} |"
        )

    lines.extend(["", "## RQ1: Resolution Effectiveness", ""])
    rq1 = report["rq1_effectiveness"]
    assert isinstance(rq1, dict)
    for key in ("omnibus", "supervised_omnibus"):
        if key in rq1 and isinstance(rq1[key], dict):
            omni = rq1[key]
            lines.append(
                f"- **{key}** (`{omni['test']}`): stat={_fmt(omni['statistic'], 3)}, p={_fmt(omni['p_value'], 4)}"
            )
    for key in ("vs_baseline_paired", "pairwise", "supervised_pairwise"):
        if key in rq1 and isinstance(rq1[key], list):
            lines.append(f"- **{key}:**")
            for comp in rq1[key]:
                lines.append(
                    f"  - `{comp['condition_a']}` vs `{comp['condition_b']}` (`{comp['test']}`): "
                    f"Δrate={_fmt(comp['rate_diff'], 3)}, p={_fmt(comp['p_value'], 4)}, "
                    f"p_adj={_fmt(comp['p_adjusted'], 4)}"
                )

    lines.extend(["", "## RQ4: Cost-Benefit & Pareto Frontier", ""])
    lines.append(
        "| Condition | Basis | Resolution | Δ vs Auto | Mean Sup (min) | Δ Res / min | Δ Total Tokens | Pareto |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |")
    for row in report["rq4_cost_benefit"]:
        delta = (
            f"{row['resolution_gain'] * 100:+.1f} pp"
            if isinstance(row["resolution_gain"], (int, float))
            else "--"
        )
        gain_min = (
            f"{row['marginal_gain_per_supervision_min'] * 100:+.2f} pp/min"
            if isinstance(row["marginal_gain_per_supervision_min"], (int, float))
            else "--"
        )
        delta_tok = (
            f"{row['extra_total_tokens']:+,.0f}"
            if isinstance(row["extra_total_tokens"], (int, float))
            else "--"
        )
        lines.append(
            f"| `{row['condition']}` | {row['comparison_basis']} | {row['resolution_rate'] * 100:.1f}% | "
            f"{delta} | {row['mean_supervision_minutes']:.2f} | {gain_min} | {delta_tok} | "
            f"{'Yes' if row['pareto_efficient'] else 'No'} |"
        )

    return "\n".join(lines) + "\n"
