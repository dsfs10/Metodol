import random
from dataclasses import asdict

from .tasks import Task

CONDITIONS = (
    "autonomous",
    "checkpoint",
    "failure_triggered",
    "continuous",
)


def create_plan(tasks: list[Task], repetitions: int, seed: int) -> dict[str, object]:
    if repetitions < 1:
        raise ValueError("repetitions deve ser pelo menos 1")
    if not tasks:
        raise ValueError("é necessário fornecer pelo menos uma tarefa")

    randomizer = random.Random(seed)
    trials: list[dict[str, object]] = []
    for task in tasks:
        for repetition in range(1, repetitions + 1):
            order = list(CONDITIONS)
            randomizer.shuffle(order)
            for order_index, condition in enumerate(order, start=1):
                trial_id = f"{task.task_id}__{condition}__r{repetition}"
                trials.append(
                    {
                        "trial_id": trial_id,
                        **asdict(task),
                        "condition": condition,
                        "repetition": repetition,
                        "order_index": order_index,
                    }
                )

    return {
        "schema_version": 1,
        "random_seed": seed,
        "repetitions": repetitions,
        "conditions": list(CONDITIONS),
        "trials": trials,
    }
