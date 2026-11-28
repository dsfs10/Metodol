import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    task_id: str
    repository: str
    base_commit: str
    complexity: str | None = None


def load_tasks(path: Path) -> list[Task]:
    tasks: list[Task] = []
    seen_ids: set[str] = set()

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: JSON inválido: {error.msg}") from error
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number}: cada tarefa deve ser um objeto JSON")

            required = ("task_id", "repository", "base_commit")
            missing = [key for key in required if not isinstance(item.get(key), str) or not item[key].strip()]
            if missing:
                raise ValueError(
                    f"{path}:{line_number}: campos obrigatórios ausentes ou vazios: {', '.join(missing)}"
                )

            task_id = item["task_id"].strip()
            if task_id in seen_ids:
                raise ValueError(f"{path}:{line_number}: task_id duplicado: {task_id}")
            seen_ids.add(task_id)

            complexity = item.get("complexity")
            if complexity is not None and (not isinstance(complexity, str) or not complexity.strip()):
                raise ValueError(f"{path}:{line_number}: complexity deve ser texto não vazio ou null")
            tasks.append(
                Task(
                    task_id=task_id,
                    repository=item["repository"].strip(),
                    base_commit=item["base_commit"].strip(),
                    complexity=complexity.strip() if complexity is not None else None,
                )
            )

    if not tasks:
        raise ValueError(f"{path}: nenhuma tarefa encontrada")
    return tasks
