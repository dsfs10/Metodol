# Experiment Analysis Report

- **Detected design:** `single_supervisor_paired_baseline`
- **Total trials:** 18 (9 unique tasks)
- **Carryover violations:** 0

## Descriptive Summary

| Condition | Runs | Resolved | Agent Time med (IQR) | Sup. Time med (IQR) | Iter med (IQR) | Input Tok med (IQR) | Output Tok med (IQR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `autonomous` | 9 | 5/9 (55.6%) | 150.2 (56.9) | 0.0 (0.0) | 19.0 (2.0) | 259,016 (87,267) | 9,143 (4,259) |
| `checkpoint` | 3 | 2/3 (66.7%) | 202.3 (161.5) | 190.1 (203.6) | 18.0 (1.5) | 247,831 (92,148) | 12,730 (3,536) |
| `failure_triggered` | 3 | 2/3 (66.7%) | 173.2 (24.5) | 0.0 (31.6) | 20.0 (2.0) | 209,653 (14,556) | 9,571 (2,538) |
| `continuous` | 3 | 1/3 (33.3%) | 208.7 (352.8) | 702.8 (47.9) | 20.0 (0.5) | 240,036 (51,730) | 8,732 (3,507) |

## RQ1: Resolution Effectiveness

- **supervised_omnibus** (`chi_square`): stat=0.900, p=0.6376
- **vs_baseline_paired:**
  - `autonomous` vs `checkpoint` (`mcnemar_exact`): Δrate=0.000, p=1.0000, p_adj=1.0000
  - `autonomous` vs `failure_triggered` (`mcnemar_exact`): Δrate=0.000, p=1.0000, p_adj=1.0000
  - `autonomous` vs `continuous` (`mcnemar_exact`): Δrate=0.000, p=1.0000, p_adj=1.0000
- **supervised_pairwise:**
  - `checkpoint` vs `failure_triggered` (`fisher_exact`): Δrate=0.000, p=1.0000, p_adj=1.0000
  - `checkpoint` vs `continuous` (`fisher_exact`): Δrate=-0.333, p=1.0000, p_adj=1.0000
  - `failure_triggered` vs `continuous` (`fisher_exact`): Δrate=-0.333, p=1.0000, p_adj=1.0000

## RQ4: Cost-Benefit & Pareto Frontier

| Condition | Basis | Resolution | Δ vs Auto | Mean Sup (min) | Δ Res / min | Δ Total Tokens | Pareto |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `autonomous` | baseline | 55.6% | +0.0 pp | 0.00 | -- | +0 | Yes |
| `checkpoint` | paired (3 tasks) | 66.7% | +0.0 pp | 5.18 | +0.00 pp/min | -24,405 | No |
| `failure_triggered` | paired (3 tasks) | 66.7% | +0.0 pp | 0.35 | +0.00 pp/min | -38,507 | Yes |
| `continuous` | paired (3 tasks) | 33.3% | +0.0 pp | 11.77 | +0.00 pp/min | +14,449 | No |
