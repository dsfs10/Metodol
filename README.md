# Experimentos de supervisão de agentes de programação

Infraestrutura completa de planejamento experimental, execução com **Gemini 4 Hydrogen** (`gemini-4-hydrogen`, via Google GenAI Interactions API), avaliação SWE-bench em Docker e análise estatística para o estudo *Impact of Human Supervision on the Performance of Autonomous Coding Agents*.

## Condições experimentais

O estudo compara tarefas de engenharia de software sob quatro protocolos operacionais:

- `autonomous`: execução sem intervenção humana (baseline);
- `checkpoint`: pausa automática em dois marcos fixos — (1) após `submit_plan` (localização/plano) e (2) antes da submissão final (`submit_patch`, inspeção do `git diff`);
- `failure_triggered`: pausa automática quando ocorre (1) 3 falhas consecutivas de teste, (2) erro irrecuperável de ferramenta/sintaxe ou (3) loop de comandos repetidos;
- `continuous`: monitoramento a cada iteração com possibilidade de interrupção/orientação a qualquer passo.

## Instalação

- **Somente planejamento e análise estatística** (zero dependências externas, Python ≥ 3.11):
  nenhuma instalação adicional é necessária.
- **Execução com Gemini 4 Hydrogen + SWE-bench**:
  ```bash
  pip install -e ".[all]"
  export GEMINI_API_KEY="sua-chave-aqui"
  ```
  *(Requer Docker rodando localmente para execução isolada e avaliação oficial do SWE-bench.)*

## Fluxo completo do experimento (1 supervisor)

### 1. Importar o benchmark SWE-bench

Use `--dataset full` (SWE-bench completo, 2.294 tarefas), `verified` (500 tarefas) ou `lite` (300 tarefas). Opcionalmente passe `--limit N` para uma subamostra estratificada (por exemplo, para um piloto inicial):

```bash
python3 -m human_supervision_experiments fetch-swebench \
  --dataset full \
  --output data/swebench_full.jsonl
```

Os campos de complexidade (`difficulty_tier`, `gold_patch_lines`, `modified_files`) são extraídos automaticamente para estratificação (RQ3), mas o *gold patch* **nunca** é salvo em `tasks.jsonl` nem exibido ao agente ou ao supervisor.

### 2. Gerar plano experimental (1 supervisor, zero carryover)

O modo padrão `single_supervisor` garante que o supervisor veja cada tarefa **no máximo uma vez** (alocação estratificada disjunta entre `checkpoint`, `failure_triggered` e `continuous`), enquanto `autonomous` roda de forma não supervisionada em todas as tarefas para permitir comparação pareada com o baseline:

```bash
python3 -m human_supervision_experiments plan \
  --tasks data/swebench_full.jsonl \
  --output results/plan.json \
  --design single_supervisor \
  --supervisors supervisor_1 \
  --seed 42 \
  --trials-template results/trials.csv
```

*(Com ≥3 supervisores, também é suportado `--design latin_square --supervisors sup1 sup2 sup3`.)*

### 3. Executar com Gemini 4 Hydrogen (`gemini-4-hydrogen`)

O runner é **retomável** (salva cada execução imediatamente em `results/trials.csv`, `results/trajectories/<trial_id>.json` e `results/predictions/<condition>.jsonl`, pulando automaticamente execuções já concluídas) e grava `results/run_metadata.json` com todos os parâmetros fixos do experimento.

Recomenda-se rodar primeiro o baseline autônomo em lote e depois as execuções supervisionadas em sessões interativas (usando `--limit` para controlar o tamanho de cada sessão):

```bash
# Fase A: baseline autônomo em lote (sem supervisão humana)
python3 -m human_supervision_experiments run \
  --plan results/plan.json \
  --output-dir results \
  --condition autonomous \
  --model gemini-4-hydrogen \
  --thinking-level medium \
  --max-iterations 30 \
  --backend docker

# Fase B: execuções supervisionadas interativas (com cronômetro automático de supervision_seconds)
python3 -m human_supervision_experiments run \
  --plan results/plan.json \
  --output-dir results \
  --condition supervised \
  --model gemini-4-hydrogen \
  --thinking-level medium \
  --max-iterations 30 \
  --backend docker \
  --limit 10
```

*(Use `--backend local_git` se quiser testar rapidamente em worktrees locais sem Docker.)*

### 4. Avaliar patches no harness oficial do SWE-bench

Avalia cada `results/predictions/<condition>.jsonl` no Docker do SWE-bench e atualiza automaticamente a coluna `resolved` (`true`/`false`) em `results/trials.csv`:

```bash
python3 -m human_supervision_experiments evaluate \
  --dataset full \
  --predictions-dir results/predictions \
  --trials-csv results/trials.csv \
  --run-id gemini4_hydrogen_eval \
  --max-workers 4
```

### 5. Resumir e gerar análise estatística + tabelas LaTeX (RQ1–RQ4)

```bash
python3 -m human_supervision_experiments summarize \
  --results results/trials.csv \
  --tasks data/swebench_full.jsonl \
  --output results/summary.csv

python3 -m human_supervision_experiments analyze \
  --results results/trials.csv \
  --tasks data/swebench_full.jsonl \
  --output-json results/analysis.json \
  --output-markdown results/analysis.md \
  --output-latex results/tables.tex
```

## Testes

```bash
python3 -m unittest discover -s tests -v
```
