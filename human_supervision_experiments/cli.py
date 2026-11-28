import argparse
import json
from pathlib import Path

from .analysis import summarize_results, write_summary
from .planning import create_plan
from .tasks import load_tasks


def _plan(args: argparse.Namespace) -> None:
    tasks = load_tasks(args.tasks)
    plan = create_plan(tasks, args.repetitions, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Plano salvo em {args.output} ({len(plan['trials'])} execuções planejadas).")


def _summarize(args: argparse.Namespace) -> None:
    summary = summarize_results(args.results)
    write_summary(args.output, summary)
    print(f"Resumo salvo em {args.output} ({len(summary)} condições com resultados).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="supervision-experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="gerar matriz de execuções a partir de tarefas JSONL")
    plan.add_argument("--tasks", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--repetitions", type=int, default=1)
    plan.add_argument("--seed", type=int, default=42)
    plan.set_defaults(handler=_plan)

    summarize = commands.add_parser("summarize", help="resumir resultados coletados em CSV")
    summarize.add_argument("--results", type=Path, required=True)
    summarize.add_argument("--output", type=Path, required=True)
    summarize.set_defaults(handler=_summarize)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"erro: {error}\n")
    return 0
