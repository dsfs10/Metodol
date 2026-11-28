# Experimentos de supervisão de agentes de programação

Estrutura inicial para apoiar o estudo *Impact of Human Supervision on the
Performance of Autonomous Coding Agents*.

## O que o artigo propõe

O estudo compara tarefas de engenharia de software executadas sob quatro
condições:

- `autonomous`: execução sem intervenção humana (baseline);
- `checkpoint`: intervenção em pontos definidos previamente;
- `failure_triggered`: intervenção após critérios de falha definidos;
- `continuous`: possibilidade de orientação durante toda a execução.

As perguntas de pesquisa tratam da taxa de resolução, eficiência e consumo de
recursos, efeito da complexidade das tarefas e trade-offs com o esforço humano.
As métricas propostas são resolução, tempo de execução, iterações, tokens de
entrada/saída, número de intervenções e tempo de supervisão.

O texto ainda não especifica o agente, a seleção final do benchmark, os limites
de cada intervenção ou o ambiente de execução. SWE-bench é citado como opção,
não como decisão final. Por isso, este repositório prepara a matriz
experimental e a análise descritiva, mas não executa um agente nem cria
resultados fictícios.

## Requisitos

- Python 3.11 ou superior
- Nenhuma dependência externa para planejar execuções ou resumir resultados

## Formato de tarefas

Crie um arquivo JSONL com uma tarefa por linha. Use identificadores e commits
reais do benchmark escolhido:

```json
{"task_id":"identificador-da-tarefa","repository":"org/repositorio","base_commit":"sha-do-commit","complexity":"baixa"}
```

`complexity` é opcional; defina previamente uma escala consistente se for
utilizá-la na análise. Não inclua credenciais ou dados sensíveis no arquivo.

## Gerar um plano experimental

Na raiz do repositório:

```bash
python -m human_supervision_experiments plan \
  --tasks tasks.jsonl \
  --output results/plan.json \
  --repetitions 1 \
  --seed 42
```

O plano inclui cada combinação tarefa-condição e embaralha, com semente fixa, a
ordem das condições para cada tarefa e repetição. Ele não executa as tarefas.
Guarde o plano junto aos resultados para registrar exatamente a matriz usada.

## Resumir resultados coletados

Preencha um CSV com uma linha por execução planejada e execute:

```bash
python -m human_supervision_experiments summarize \
  --results results/trials.csv \
  --output results/summary.csv
```

Colunas obrigatórias de `trials.csv`:

| Coluna | Conteúdo |
| --- | --- |
| `trial_id`, `task_id`, `condition`, `repetition` | Identificação conforme o plano |
| `resolved` | `true` ou `false`, conforme o avaliador do benchmark |
| `duration_seconds`, `iterations` | Tempo decorrido e iterações do agente |
| `input_tokens`, `output_tokens` | Tokens reportados pela plataforma |
| `intervention_count`, `supervision_seconds` | Número de intervenções e tempo humano |

O resumo informa taxa de resolução e estatísticas descritivas (média, mediana
e, quando possível, desvio-padrão) por condição. Campos numéricos vazios são
tratados como não reportados; valores informados devem ser não negativos. A
análise inferencial pareada e a estratificação por complexidade ficam para uma
etapa posterior, depois de definidos o protocolo e o volume de tarefas.

Registre também, em cada execução ou em metadados versionados junto aos dados,
o agente, modelo/versão, configuração, ambiente, ferramentas disponíveis,
commit inicial e procedimento de avaliação. Reinicie o estado do repositório
entre execuções, como previsto no artigo.

## Testes

```bash
python -m unittest discover -s tests -v
```

## Próximas decisões do protocolo

Antes da coleta principal, documente: (1) benchmark e subconjunto de tarefas;
(2) agente, modelo e versões; (3) critérios operacionais para checkpoint e
falha; (4) o que o supervisor pode ver e fazer; (5) procedimento de avaliação
de resolução; e (6) como medir tempo e esforço humano. Essas decisões precisam
ser iguais e rastreáveis entre condições.
