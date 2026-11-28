import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from .planning import CONDITIONS

REQUIRED_COLUMNS = {
    "trial_id",
    "task_id",
    "condition",
    "repetition",
    "resolved",
    "duration_seconds",
    "iterations",
    "input_tokens",
    "output_tokens",
    "intervention_count",
    "supervision_seconds",
}
INTEGER_COLUMNS = {"repetition", "iterations", "input_tokens", "output_tokens", "intervention_count"}


def _number(row: dict[str, str], column: str, trial_id: str) -> float | None:
    raw_value = row.get(column)
    if raw_value is None:
        raise ValueError(f"{trial_id}: valor ausente na coluna {column}")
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


def _summary(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    mean = statistics.mean(values)
    median = statistics.median(values)
    deviation = statistics.stdev(values) if len(values) > 1 else None
    return mean, median, deviation


def summarize_results(path: Path) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: CSV sem cabeçalho")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: colunas obrigatórias ausentes: {', '.join(sorted(missing))}")

        seen_trials: set[str] = set()
        for line_number, row in enumerate(reader, start=2):
            missing_values = [column for column in REQUIRED_COLUMNS if row.get(column) is None]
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
            if not row["task_id"].strip():
                raise ValueError(f"{path}:{line_number}: task_id vazio")
            resolved = row["resolved"].strip().lower()
            if resolved not in {"true", "false", "1", "0"}:
                raise ValueError(f"{trial_id}: resolved deve ser true/false ou 1/0")

            # Validate every reported numeric value before calculating summaries.
            for column in REQUIRED_COLUMNS - {"trial_id", "task_id", "condition", "resolved"}:
                _number(row, column, trial_id)
            grouped[condition].append(row)

    output: list[dict[str, object]] = []
    metric_columns = (
        ("duration_seconds", "duration"),
        ("iterations", "iterations"),
        ("intervention_count", "intervention_count"),
        ("supervision_seconds", "supervision_seconds"),
    )
    for condition in CONDITIONS:
        rows = grouped.get(condition, [])
        if not rows:
            continue

        token_totals: list[float] = []
        for row in rows:
            input_tokens = _number(row, "input_tokens", row["trial_id"].strip())
            output_tokens = _number(row, "output_tokens", row["trial_id"].strip())
            if input_tokens is not None and output_tokens is not None:
                token_totals.append(input_tokens + output_tokens)

        summary: dict[str, object] = {
            "condition": condition,
            "runs": len(rows),
            "unique_tasks": len({row["task_id"].strip() for row in rows}),
            "resolution_rate": sum(
                row["resolved"].strip().lower() in {"true", "1"} for row in rows
            )
            / len(rows),
        }
        for column, label in metric_columns:
            values = [
                value
                for row in rows
                if (value := _number(row, column, row["trial_id"].strip())) is not None
            ]
            mean, median, deviation = _summary(values)
            summary[f"{label}_mean"] = mean
            summary[f"{label}_median"] = median
            summary[f"{label}_stdev"] = deviation

        mean, median, deviation = _summary(token_totals)
        summary["token_total_mean"] = mean
        summary["token_total_median"] = median
        summary["token_total_stdev"] = deviation
        output.append(summary)
    return output


SUMMARY_COLUMNS = (
    "condition",
    "runs",
    "unique_tasks",
    "resolution_rate",
    "duration_mean",
    "duration_median",
    "duration_stdev",
    "iterations_mean",
    "iterations_median",
    "iterations_stdev",
    "token_total_mean",
    "token_total_median",
    "token_total_stdev",
    "intervention_count_mean",
    "intervention_count_median",
    "intervention_count_stdev",
    "supervision_seconds_mean",
    "supervision_seconds_median",
    "supervision_seconds_stdev",
)


def write_summary(path: Path, summary: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary)
