import argparse
import json
from pathlib import Path

from .agent import DEFAULT_MAX_ITERATIONS, DEFAULT_MODEL, DEFAULT_THINKING_LEVEL
from .analysis import (
    analyze_experiment,
    format_latex_tables,
    format_markdown_report,
    summarize_results,
    write_summary,
)
from .planning import CONDITIONS, DESIGN_MODES, create_plan, write_trials_template
from .runner import run_experiment_plan
from .swebench_loader import (
    SWEBENCH_DATASETS,
    apply_swebench_report_to_trials,
    fetch_swebench_tasks,
    run_swebench_evaluation,
)
from .tasks import load_tasks


def _fetch_swebench(args: argparse.Namespace) -> None:
    items = fetch_swebench_tasks(
        dataset=args.dataset,
        output_path=args.output,
        split=args.split,
        limit=args.limit,
        seed=args.seed,
        input_jsonl=args.input_jsonl,
    )
    print(f"{len(items)} tarefas SWE-bench ('{args.dataset}') salvas em {args.output}.")


def _plan(args: argparse.Namespace) -> None:
    tasks = load_tasks(args.tasks)
    plan = create_plan(
        tasks=tasks,
        repetitions=args.repetitions,
        seed=args.seed,
        design=args.design,
        supervisors=args.supervisors,
        autonomous_on_all=not args.disjoint_all,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Plano ({plan['design']}) salvo em {args.output} "
        f"({len(plan['trials'])} execuções planejadas)."
    )
    if args.trials_template is not None:
        write_trials_template(plan, args.trials_template)
        print(f"Template CSV de execuções salvo em {args.trials_template}.")


def _run(args: argparse.Namespace) -> None:
    stats = run_experiment_plan(
        plan_path=args.plan,
        output_dir=args.output_dir,
        tasks_path=args.tasks,
        condition_filter=args.condition,
        model=args.model,
        thinking_level=args.thinking_level,
        max_iterations=args.max_iterations,
        seed=args.seed,
        backend=args.backend,
        docker_image=args.docker_image,
        repo_cache_dir=args.repo_cache,
        command_timeout=args.command_timeout,
        limit=args.limit,
        resume=not args.no_resume,
    )
    print(
        f"\nConcluído: {stats['executed']} execuções realizadas, {stats['skipped']} já existentes puladas.\n"
        f"Trials CSV: {stats['trials_csv']}\n"
        f"Predições SWE-bench: {stats['predictions_dir']}"
    )


def _evaluate(args: argparse.Namespace) -> None:
    predictions_dir = args.predictions_dir
    conditions_to_eval = list(CONDITIONS) if args.condition == "all" else [args.condition]
    total_updated = 0
    for condition in conditions_to_eval:
        pred_file = predictions_dir / f"{condition}.jsonl"
        if not pred_file.exists():
            continue
        run_id = f"{args.run_id}_{condition}"
        print(f"Avaliando {pred_file} no SWE-bench ({args.dataset}) com run_id={run_id}...")
        report_json = run_swebench_evaluation(
            dataset=args.dataset,
            predictions_path=pred_file,
            run_id=run_id,
            max_workers=args.max_workers,
            split=args.split,
        )
        updated = apply_swebench_report_to_trials(
            trials_csv=args.trials_csv,
            report_json=report_json,
            condition_filter=condition,
        )
        total_updated += updated
        print(f"Condição '{condition}': {updated} linhas atualizadas em {args.trials_csv}.")
    print(f"Avaliação finalizada ({total_updated} execuções atualizadas no total).")


def _summarize(args: argparse.Namespace) -> None:
    summary = summarize_results(args.results, tasks_path=args.tasks)
    write_summary(args.output, summary)
    print(f"Resumo salvo em {args.output} ({len(summary)} condições com resultados).")


def _analyze(args: argparse.Namespace) -> None:
    report = analyze_experiment(args.results, tasks_path=args.tasks)
    wrote_any = False

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Relatório JSON salvo em {args.output_json}.")
        wrote_any = True

    if args.output_latex is not None:
        args.output_latex.parent.mkdir(parents=True, exist_ok=True)
        args.output_latex.write_text(format_latex_tables(report), encoding="utf-8")
        print(f"Tabelas LaTeX salvas em {args.output_latex}.")
        wrote_any = True

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(format_markdown_report(report), encoding="utf-8")
        print(f"Relatório Markdown salvo em {args.output_markdown}.")
        wrote_any = True

    if not wrote_any:
        print(format_markdown_report(report), end="")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="supervision-experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser(
        "fetch-swebench",
        help="importar tarefas do SWE-bench (full, verified, lite ou dataset HuggingFace) para tasks.jsonl",
    )
    fetch.add_argument(
        "--dataset",
        default="full",
        help=f"atalho ({', '.join(SWEBENCH_DATASETS)}) ou nome de dataset HuggingFace (padrão: full)",
    )
    fetch.add_argument("--split", default="test")
    fetch.add_argument("--output", type=Path, required=True)
    fetch.add_argument("--limit", type=int, default=None, help="subamostra estratificada opcional")
    fetch.add_argument("--seed", type=int, default=42)
    fetch.add_argument("--input-jsonl", type=Path, default=None, help="arquivo JSONL local opcional")
    fetch.set_defaults(handler=_fetch_swebench)

    plan = commands.add_parser("plan", help="gerar matriz de execuções a partir de tarefas JSONL")
    plan.add_argument("--tasks", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument(
        "--design",
        choices=DESIGN_MODES,
        default="single_supervisor",
        help="modo de alocação experimental (padrão: single_supervisor)",
    )
    plan.add_argument(
        "--supervisors",
        nargs="+",
        default=None,
        help="identificadores dos supervisores humanos (1 para single_supervisor, >=3 para latin_square)",
    )
    plan.add_argument(
        "--disjoint-all",
        action="store_true",
        help="em single_supervisor, dividir tarefas em 4 subconjuntos disjuntos em vez de rodar autonomous em todas",
    )
    plan.add_argument("--repetitions", type=int, default=1)
    plan.add_argument("--seed", type=int, default=42)
    plan.add_argument(
        "--trials-template",
        type=Path,
        default=None,
        help="caminho opcional para salvar um trials.csv pré-preenchido pronto para coleta",
    )
    plan.set_defaults(handler=_plan)

    run = commands.add_parser(
        "run",
        help="executar execuções planejadas com Gemini 4 Hydrogen e protocolos de supervisão",
    )
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--tasks", type=Path, default=None, help="tasks.jsonl opcional se problem_statement não estiver no plano")
    run.add_argument(
        "--condition",
        choices=("all", "supervised", *CONDITIONS),
        default="all",
        help="filtrar quais condições executar nesta sessão (ex.: autonomous primeiro em lote, depois supervised)",
    )
    run.add_argument("--model", default=DEFAULT_MODEL, help=f"modelo Gemini (padrão: {DEFAULT_MODEL})")
    run.add_argument(
        "--thinking-level",
        choices=("minimal", "low", "medium", "high"),
        default=DEFAULT_THINKING_LEVEL,
    )
    run.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--backend", choices=("local_git", "docker"), default="docker")
    run.add_argument(
        "--docker-image",
        default="auto",
        help="imagem Docker ('auto' usa imagem oficial SWE-bench da tarefa com fallback para python:3.11-slim)",
    )
    run.add_argument("--repo-cache", type=Path, default=None)
    run.add_argument("--command-timeout", type=int, default=120)
    run.add_argument("--limit", type=int, default=None, help="executar no máximo N trials nesta sessão")
    run.add_argument("--no-resume", action="store_true", help="reexecutar mesmo trials já presentes em trials.csv")
    run.set_defaults(handler=_run)

    evaluate = commands.add_parser(
        "evaluate",
        help="rodar avaliação oficial Docker do SWE-bench nas predições e preencher `resolved` em trials.csv",
    )
    evaluate.add_argument("--dataset", default="full")
    evaluate.add_argument("--split", default="test")
    evaluate.add_argument("--predictions-dir", type=Path, required=True)
    evaluate.add_argument("--trials-csv", type=Path, required=True)
    evaluate.add_argument("--condition", choices=("all", *CONDITIONS), default="all")
    evaluate.add_argument("--run-id", default="supervision_eval")
    evaluate.add_argument("--max-workers", type=int, default=4)
    evaluate.set_defaults(handler=_evaluate)

    summarize = commands.add_parser("summarize", help="resumir resultados coletados em CSV")
    summarize.add_argument("--results", type=Path, required=True)
    summarize.add_argument("--tasks", type=Path, default=None)
    summarize.add_argument("--output", type=Path, required=True)
    summarize.set_defaults(handler=_summarize)

    analyze = commands.add_parser(
        "analyze",
        help="executar análise estatística completa (RQ1-RQ4) e gerar tabelas LaTeX/Markdown/JSON",
    )
    analyze.add_argument("--results", type=Path, required=True)
    analyze.add_argument("--tasks", type=Path, default=None)
    analyze.add_argument("--output-json", type=Path, default=None)
    analyze.add_argument("--output-latex", type=Path, default=None)
    analyze.add_argument("--output-markdown", type=Path, default=None)
    analyze.set_defaults(handler=_analyze)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"erro: {error}\n")
    return 0
