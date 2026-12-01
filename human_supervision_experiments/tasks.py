import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    task_id: str
    repository: str
    base_commit: str
    complexity: str | None = None
    difficulty_tier: str | None = None
    gold_patch_lines: int | None = None
    modified_files: int | None = None
    problem_statement: str | None = None

    def stratum(self) -> str:
        """Return the stratification label used for balanced task assignment."""
        return self.difficulty_tier or self.complexity or "unspecified"


def _optional_non_empty_str(item: dict[str, object], key: str, location: str) -> str | None:
    value = item.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: {key} deve ser texto não vazio ou null")
    return value.strip()


def _optional_non_negative_int(item: dict[str, object], key: str, location: str) -> int | None:
    value = item.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{location}: {key} deve ser um inteiro não negativo ou null")
    return value


def load_tasks(path: Path) -> list[Task]:
    tasks: list[Task] = []
    seen_ids: set[str] = set()

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: JSON inválido: {error.msg}") from error
            if not isinstance(item, dict):
                raise ValueError(f"{location}: cada tarefa deve ser um objeto JSON")

            required = ("task_id", "repository", "base_commit")
            missing = [key for key in required if not isinstance(item.get(key), str) or not item[key].strip()]
            if missing:
                raise ValueError(
                    f"{location}: campos obrigatórios ausentes ou vazios: {', '.join(missing)}"
                )

            task_id = item["task_id"].strip()
            if task_id in seen_ids:
                raise ValueError(f"{location}: task_id duplicado: {task_id}")
            seen_ids.add(task_id)

            complexity = _optional_non_empty_str(item, "complexity", location)
            difficulty_tier = _optional_non_empty_str(item, "difficulty_tier", location)
            gold_patch_lines = _optional_non_negative_int(item, "gold_patch_lines", location)
            modified_files = _optional_non_negative_int(item, "modified_files", location)
            problem_statement = _optional_non_empty_str(item, "problem_statement", location)

            tasks.append(
                Task(
                    task_id=task_id,
                    repository=item["repository"].strip(),
                    base_commit=item["base_commit"].strip(),
                    complexity=complexity,
                    difficulty_tier=difficulty_tier,
                    gold_patch_lines=gold_patch_lines,
                    modified_files=modified_files,
                    problem_statement=problem_statement,
                )
            )

    if not tasks:
        raise ValueError(f"{path}: nenhuma tarefa encontrada")
    return tasks
