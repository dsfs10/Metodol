"""SWE-bench dataset import, prediction export, and Docker evaluation helpers."""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

SWEBENCH_DATASETS = {
    "full": "princeton-nlp/SWE-bench",
    "verified": "princeton-nlp/SWE-bench_Verified",
    "lite": "princeton-nlp/SWE-bench_Lite",
}


def compute_patch_stats(patch_text: str) -> tuple[int, int]:
    """Return (changed_lines, modified_files) from a unified git diff.

    Used strictly for RQ3 complexity stratification; gold patches are never
    exposed to the coding agent or human supervisor.
    """
    changed_lines = 0
    modified_files = 0
    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            modified_files += 1
        elif line.startswith(("+++", "---", "@@")):
            continue
        elif line.startswith(("+", "-")):
            changed_lines += 1
    return changed_lines, modified_files


def infer_difficulty_tier(raw_difficulty: str | None, patch_lines: int) -> str:
    """Use benchmark difficulty label when present, else derive a consistent tier."""
    if raw_difficulty and raw_difficulty.strip():
        return raw_difficulty.strip()
    if patch_lines <= 15:
        return "low"
    if patch_lines <= 50:
        return "medium"
    return "high"


def convert_swebench_instance(instance: dict[str, object]) -> dict[str, object]:
    """Convert a raw SWE-bench record into our tasks.jsonl schema (excluding gold patch)."""
    patch_text = str(instance.get("patch") or "")
    patch_lines, modified_files = compute_patch_stats(patch_text)
    raw_difficulty = instance.get("difficulty")
    difficulty_str = str(raw_difficulty) if isinstance(raw_difficulty, str) else None
    difficulty_tier = infer_difficulty_tier(difficulty_str, patch_lines)

    return {
        "task_id": str(instance["instance_id"]).strip(),
        "repository": str(instance["repo"]).strip(),
        "base_commit": str(instance["base_commit"]).strip(),
        "difficulty_tier": difficulty_tier,
        "gold_patch_lines": patch_lines,
        "modified_files": modified_files,
        "problem_statement": str(instance.get("problem_statement") or "").strip(),
    }


def _stratified_subsample(
    items: list[dict[str, object]],
    limit: int,
    seed: int,
) -> list[dict[str, object]]:
    if limit <= 0 or limit >= len(items):
        return items
    rng = random.Random(seed)
    by_tier: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in items:
        by_tier[str(item.get("difficulty_tier") or "unspecified")].append(item)
    for tier_items in by_tier.values():
        rng.shuffle(tier_items)

    selected: list[dict[str, object]] = []
    tiers = sorted(by_tier.keys())
    while len(selected) < limit:
        added_in_round = False
        for tier in tiers:
            if len(selected) >= limit:
                break
            if by_tier[tier]:
                selected.append(by_tier[tier].pop())
                added_in_round = True
        if not added_in_round:
            break
    return selected


def fetch_swebench_tasks(
    dataset: str,
    output_path: Path,
    split: str = "test",
    limit: int | None = None,
    seed: int = 42,
    input_jsonl: Path | None = None,
) -> list[dict[str, object]]:
    """Fetch SWE-bench tasks from HuggingFace (or a local JSONL dump) and write tasks.jsonl."""
    raw_instances: list[dict[str, object]]
    if input_jsonl is not None:
        raw_instances = []
        with input_jsonl.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    raw_instances.append(json.loads(line))
    else:
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError(
                "o pacote 'datasets' não está instalado. Instale com: pip install '.[swebench]'"
            ) from error
        hf_name = SWEBENCH_DATASETS.get(dataset, dataset)
        ds = load_dataset(hf_name, split=split)
        raw_instances = [dict(row) for row in ds]

    converted = [convert_swebench_instance(row) for row in raw_instances]
    if limit is not None:
        converted = _stratified_subsample(converted, limit=limit, seed=seed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for item in converted:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    return converted


def run_swebench_evaluation(
    dataset: str,
    predictions_path: Path,
    run_id: str,
    max_workers: int = 4,
    split: str = "test",
) -> Path:
    """Invoke the official SWE-bench Docker evaluation harness on predictions.jsonl."""
    hf_name = SWEBENCH_DATASETS.get(dataset, dataset)
    cmd = [
        sys.executable,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        hf_name,
        "--split",
        split,
        "--predictions_path",
        str(predictions_path),
        "--max_workers",
        str(max_workers),
        "--run_id",
        run_id,
    ]
    subprocess.run(cmd, check=True)
    # SWE-bench writes a JSON report named `<model_name>.<run_id>.json` in cwd.
    matches = sorted(Path.cwd().glob(f"*{run_id}*.json"))
    if not matches:
        raise FileNotFoundError(f"relatório de avaliação SWE-bench para run_id='{run_id}' não encontrado")
    return matches[-1]


def apply_swebench_report_to_trials(
    trials_csv: Path,
    report_json: Path,
    condition_filter: str | None = None,
) -> int:
    """Update the `resolved` column in trials.csv from a SWE-bench evaluation report JSON."""
    report = json.loads(report_json.read_text(encoding="utf-8"))
    resolved_ids = set(report.get("resolved_ids", []))
    evaluated_ids = (
        resolved_ids
        | set(report.get("unresolved_ids", []))
        | set(report.get("error_ids", []))
        | set(report.get("empty_patch_ids", []))
    )

    with trials_csv.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{trials_csv}: CSV sem cabeçalho")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    updated = 0
    for row in rows:
        if condition_filter and row.get("condition") != condition_filter:
            continue
        task_id = row.get("task_id", "")
        if task_id in evaluated_ids:
            row["resolved"] = "true" if task_id in resolved_ids else "false"
            updated += 1

    with trials_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return updated
