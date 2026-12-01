"""Pure-Python non-parametric statistical tests and descriptive summaries.

Implements the statistical procedures specified in the study methodology
(Section 3.5) with zero external dependencies:
- Descriptive stats: mean, median, Q1, Q3, IQR, sample standard deviation
- Binary paired tests: Cochran's Q, exact McNemar test
- Binary independent tests: Pearson chi-square, exact 2x2 Fisher test
- Continuous paired tests: Friedman test, Wilcoxon signed-rank + rank-biserial r
- Continuous independent tests: Kruskal-Wallis test, Mann-Whitney U + rank-biserial r
- Multiple-testing adjustment: Holm-Bonferroni step-down correction
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict


def descriptive_stats(values: list[float]) -> dict[str, float | int | None]:
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "q1": None,
            "q3": None,
            "iqr": None,
            "stdev": None,
        }
    if n == 1:
        val = float(values[0])
        return {
            "n": 1,
            "mean": val,
            "median": val,
            "q1": val,
            "q3": val,
            "iqr": 0.0,
            "stdev": None,
        }
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {
        "n": n,
        "mean": statistics.mean(values),
        "median": q2,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "stdev": statistics.stdev(values),
    }


def _gammainc_lower_series(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) via series expansion."""
    gln = math.lgamma(a)
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(1000):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-14:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _gammainc_upper_cf(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) via modified Lentz's method."""
    gln = math.lgamma(a)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x: float, df: int) -> float:
    """Survival function P(X >= x) for chi-square distribution with df degrees of freedom."""
    if df < 1:
        raise ValueError("df deve ser pelo menos 1")
    if x <= 0.0:
        return 1.0
    a = df / 2.0
    z = x / 2.0
    if z < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gammainc_lower_series(a, z)))
    return max(0.0, min(1.0, _gammainc_upper_cf(a, z)))


def normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _average_ranks(values: list[float]) -> tuple[list[float], list[int]]:
    """Return 1-based average ranks and tie group sizes (>1)."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * n
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for pos in range(i, j):
            ranks[indexed[pos][0]] = avg_rank
        group_size = j - i
        if group_size > 1:
            tie_counts.append(group_size)
        i = j
    return ranks, tie_counts


def holm_bonferroni(p_values: list[float | None]) -> list[float | None]:
    """Apply Holm-Bonferroni step-down p-value adjustment."""
    indexed = [(idx, p) for idx, p in enumerate(p_values) if p is not None]
    m = len(indexed)
    if m == 0:
        return [None for _ in p_values]

    indexed.sort(key=lambda item: item[1])
    adjusted: list[float | None] = [None] * len(p_values)
    running_max = 0.0
    for rank_idx, (orig_idx, p_val) in enumerate(indexed):
        scaled = (m - rank_idx) * p_val
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def mcnemar_test(a: list[bool], b: list[bool]) -> dict[str, float | int | str | None]:
    """Exact two-sided McNemar test for paired binary outcomes."""
    if len(a) != len(b):
        raise ValueError("as listas pareadas devem ter o mesmo tamanho")
    n = len(a)
    if n == 0:
        return {
            "test": "mcnemar_exact",
            "n_pairs": 0,
            "b01": 0,
            "b10": 0,
            "rate_a": None,
            "rate_b": None,
            "rate_diff": None,
            "statistic": None,
            "p_value": None,
        }

    b01 = sum(1 for x, y in zip(a, b) if not x and y)
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    n_disc = b01 + b10
    rate_a = sum(a) / n
    rate_b = sum(b) / n

    if n_disc == 0:
        chi2_cc = 0.0
        p_val = 1.0
    else:
        chi2_cc = ((max(0.0, abs(b01 - b10) - 1.0)) ** 2) / n_disc
        k = min(b01, b10)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2**n_disc)
        p_val = min(1.0, 2.0 * tail)

    return {
        "test": "mcnemar_exact",
        "n_pairs": n,
        "b01": b01,
        "b10": b10,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "rate_diff": rate_b - rate_a,
        "statistic": chi2_cc,
        "p_value": p_val,
    }


def cochrans_q_test(matrix: list[list[bool]]) -> dict[str, float | int | str | None]:
    """Cochran's Q test across k >= 2 paired binary conditions."""
    if not matrix or len(matrix[0]) < 2:
        return {"test": "cochrans_q", "n_tasks": len(matrix), "k": 0, "df": 0, "statistic": None, "p_value": None}
    k = len(matrix[0])
    if any(len(row) != k for row in matrix):
        raise ValueError("todas as linhas da matriz devem ter o mesmo número de condições")

    col_sums = [sum(1 for row in matrix if row[j]) for j in range(k)]
    row_sums = [sum(1 for val in row if val) for row in matrix]
    total = sum(col_sums)

    numerator = (k - 1) * (k * sum(t * t for t in col_sums) - total * total)
    denominator = k * total - sum(r * r for r in row_sums)
    if denominator <= 0:
        return {
            "test": "cochrans_q",
            "n_tasks": len(matrix),
            "k": k,
            "df": k - 1,
            "statistic": 0.0,
            "p_value": 1.0,
        }
    q_stat = numerator / denominator
    return {
        "test": "cochrans_q",
        "n_tasks": len(matrix),
        "k": k,
        "df": k - 1,
        "statistic": q_stat,
        "p_value": chi2_sf(q_stat, k - 1),
    }


def fisher_exact_2x2(
    a_pos: int,
    a_total: int,
    b_pos: int,
    b_total: int,
) -> dict[str, float | int | str | None]:
    """Exact two-sided Fisher's exact test for two independent binary proportions."""
    if a_total <= 0 or b_total <= 0:
        return {
            "test": "fisher_exact",
            "n_a": a_total,
            "n_b": b_total,
            "rate_a": None,
            "rate_b": None,
            "rate_diff": None,
            "odds_ratio": None,
            "p_value": None,
        }
    a_neg = a_total - a_pos
    b_neg = b_total - b_pos
    total = a_total + b_total
    col_pos = a_pos + b_pos
    col_neg = a_neg + b_neg

    denom = math.comb(total, a_total)
    low = max(0, a_total - col_neg)
    high = min(a_total, col_pos)

    def hypergeom(k: int) -> float:
        return (math.comb(col_pos, k) * math.comb(col_neg, a_total - k)) / denom

    p_obs = hypergeom(a_pos)
    threshold = p_obs * (1.0 + 1e-12)
    p_val = min(1.0, sum(hypergeom(k) for k in range(low, high + 1) if hypergeom(k) <= threshold))
    odds_ratio = (a_pos * b_neg) / (a_neg * b_pos) if (a_neg * b_pos) > 0 else None

    rate_a = a_pos / a_total
    rate_b = b_pos / b_total
    return {
        "test": "fisher_exact",
        "n_a": a_total,
        "n_b": b_total,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "rate_diff": rate_b - rate_a,
        "odds_ratio": odds_ratio,
        "p_value": p_val,
    }


def chi_square_contingency(groups: list[tuple[int, int]]) -> dict[str, float | int | str | None]:
    """Pearson chi-square test of independence across k >= 2 binary groups (pos, total)."""
    k = len(groups)
    if k < 2 or any(total <= 0 for _, total in groups):
        return {"test": "chi_square", "k": k, "df": max(0, k - 1), "statistic": None, "p_value": None}

    total_n = sum(total for _, total in groups)
    total_pos = sum(pos for pos, _ in groups)
    total_neg = total_n - total_pos
    if total_pos == 0 or total_neg == 0:
        return {"test": "chi_square", "k": k, "df": k - 1, "statistic": 0.0, "p_value": 1.0}

    chi2 = 0.0
    for pos, group_n in groups:
        neg = group_n - pos
        exp_pos = group_n * total_pos / total_n
        exp_neg = group_n * total_neg / total_n
        chi2 += ((pos - exp_pos) ** 2) / exp_pos + ((neg - exp_neg) ** 2) / exp_neg

    return {
        "test": "chi_square",
        "k": k,
        "df": k - 1,
        "statistic": chi2,
        "p_value": chi2_sf(chi2, k - 1),
    }


def wilcoxon_signed_rank(x: list[float], y: list[float]) -> dict[str, float | int | str | None]:
    """Paired Wilcoxon signed-rank test (y - x) with rank-biserial correlation effect size."""
    if len(x) != len(y):
        raise ValueError("as listas pareadas devem ter o mesmo tamanho")
    n_pairs = len(x)
    if n_pairs == 0:
        return {
            "test": "wilcoxon_signed_rank",
            "n_pairs": 0,
            "n_nonzero": 0,
            "statistic": None,
            "p_value": None,
            "rank_biserial": None,
            "median_diff": None,
        }

    diffs = [b - a for a, b in zip(x, y)]
    nonzero = [d for d in diffs if d != 0.0]
    n_nz = len(nonzero)
    median_diff = statistics.median(diffs)
    if n_nz == 0:
        return {
            "test": "wilcoxon_signed_rank",
            "n_pairs": n_pairs,
            "n_nonzero": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "rank_biserial": 0.0,
            "median_diff": median_diff,
        }

    abs_diffs = [abs(d) for d in nonzero]
    ranks, tie_counts = _average_ranks(abs_diffs)
    w_plus = sum(r for d, r in zip(nonzero, ranks) if d > 0)
    w_minus = sum(r for d, r in zip(nonzero, ranks) if d < 0)
    w_stat = min(w_plus, w_minus)
    total_rank = w_plus + w_minus
    rank_biserial = (w_plus - w_minus) / total_rank if total_rank > 0 else 0.0

    if n_nz <= 20:
        # Exact two-sided distribution over all 2^n_nz sign flips using doubled integer ranks.
        doubled_ranks = [int(round(2.0 * r)) for r in ranks]
        dp: dict[int, int] = {0: 1}
        for dr in doubled_ranks:
            next_dp: dict[int, int] = defaultdict(int)
            for s, count in dp.items():
                next_dp[s] += count
                next_dp[s + dr] += count
            dp = next_dp
        target = int(round(2.0 * w_stat))
        total_outcomes = 2**n_nz
        tail = sum(count for s, count in dp.items() if s <= target) / total_outcomes
        p_val = min(1.0, 2.0 * tail)
    else:
        mean_w = n_nz * (n_nz + 1) / 4.0
        tie_adj = sum(t**3 - t for t in tie_counts) / 48.0
        var_w = (n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0) - tie_adj
        if var_w <= 0.0:
            p_val = 1.0
        else:
            z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
            p_val = normal_two_sided_p(max(0.0, z))

    return {
        "test": "wilcoxon_signed_rank",
        "n_pairs": n_pairs,
        "n_nonzero": n_nz,
        "statistic": w_stat,
        "p_value": p_val,
        "rank_biserial": rank_biserial,
        "median_diff": median_diff,
    }


def friedman_test(matrix: list[list[float]]) -> dict[str, float | int | str | None]:
    """Friedman non-parametric repeated-measures test across k >= 2 conditions."""
    n = len(matrix)
    if n == 0 or len(matrix[0]) < 2:
        return {"test": "friedman", "n_tasks": n, "k": 0, "df": 0, "statistic": None, "p_value": None}
    k = len(matrix[0])
    if any(len(row) != k for row in matrix):
        raise ValueError("todas as linhas da matriz devem ter o mesmo número de condições")

    col_rank_sums = [0.0] * k
    tie_term = 0.0
    for row in matrix:
        ranks, tie_counts = _average_ranks(row)
        for j, rank in enumerate(ranks):
            col_rank_sums[j] += rank
        tie_term += sum(t**3 - t for t in tie_counts)

    denom_ties = n * k * (k * k - 1)
    c_factor = 1.0 - (tie_term / denom_ties) if denom_ties > 0 else 0.0
    if c_factor <= 0.0:
        return {
            "test": "friedman",
            "n_tasks": n,
            "k": k,
            "df": k - 1,
            "statistic": 0.0,
            "p_value": 1.0,
        }

    chi2_f = (12.0 / (n * k * (k + 1))) * sum(r * r for r in col_rank_sums) - 3.0 * n * (k + 1)
    chi2_adj = max(0.0, chi2_f / c_factor)
    return {
        "test": "friedman",
        "n_tasks": n,
        "k": k,
        "df": k - 1,
        "statistic": chi2_adj,
        "p_value": chi2_sf(chi2_adj, k - 1),
    }


def mann_whitney_u(x: list[float], y: list[float]) -> dict[str, float | int | str | None]:
    """Two-sided Mann-Whitney U test (y vs x) with rank-biserial correlation effect size."""
    nx = len(x)
    ny = len(y)
    if nx == 0 or ny == 0:
        return {
            "test": "mann_whitney_u",
            "n_a": nx,
            "n_b": ny,
            "statistic": None,
            "p_value": None,
            "rank_biserial": None,
            "median_diff": None,
        }

    combined = list(x) + list(y)
    ranks, tie_counts = _average_ranks(combined)
    rank_sum_y = sum(ranks[nx:])
    u_y = rank_sum_y - ny * (ny + 1) / 2.0
    u_x = nx * ny - u_y
    u_stat = min(u_x, u_y)
    # Positive rank_biserial indicates y tends to be larger than x.
    rank_biserial = (2.0 * u_y / (nx * ny)) - 1.0
    median_diff = statistics.median(y) - statistics.median(x)

    n_total = nx + ny
    if not tie_counts and n_total <= 20:
        # Exact Mann-Whitney distribution via DP on rank sums of size ny drawn from 1..n_total.
        dp: list[dict[int, int]] = [defaultdict(int) for _ in range(ny + 1)]
        dp[0][0] = 1
        for rank_val in range(1, n_total + 1):
            for count in range(min(ny, rank_val), 0, -1):
                for prev_sum, ways in dp[count - 1].items():
                    dp[count][prev_sum + rank_val] += ways
        min_rank_sum = ny * (ny + 1) // 2
        target_u = int(round(u_stat))
        total_ways = math.comb(n_total, ny)
        tail = (
            sum(
                ways
                for r_sum, ways in dp[ny].items()
                if (r_sum - min_rank_sum) <= target_u
            )
            / total_ways
        )
        p_val = min(1.0, 2.0 * tail)
    else:
        mean_u = nx * ny / 2.0
        tie_correction = sum(t**3 - t for t in tie_counts) / (n_total * (n_total - 1)) if n_total > 1 else 0.0
        var_u = (nx * ny / 12.0) * ((n_total + 1) - tie_correction)
        if var_u <= 0.0:
            p_val = 1.0
        else:
            z = (abs(u_y - mean_u) - 0.5) / math.sqrt(var_u)
            p_val = normal_two_sided_p(max(0.0, z))

    return {
        "test": "mann_whitney_u",
        "n_a": nx,
        "n_b": ny,
        "statistic": u_stat,
        "p_value": p_val,
        "rank_biserial": rank_biserial,
        "median_diff": median_diff,
    }


def kruskal_wallis_test(groups: list[list[float]]) -> dict[str, float | int | str | None]:
    """Kruskal-Wallis H test across k >= 2 independent continuous groups."""
    non_empty = [g for g in groups if g]
    k = len(non_empty)
    if k < 2:
        return {"test": "kruskal_wallis", "k": k, "df": 0, "statistic": None, "p_value": None}

    combined: list[float] = []
    sizes: list[int] = []
    for group in non_empty:
        combined.extend(group)
        sizes.append(len(group))

    n_total = len(combined)
    ranks, tie_counts = _average_ranks(combined)

    offset = 0
    sum_sq = 0.0
    for size in sizes:
        rank_sum = sum(ranks[offset : offset + size])
        sum_sq += (rank_sum * rank_sum) / size
        offset += size

    h_raw = (12.0 / (n_total * (n_total + 1))) * sum_sq - 3.0 * (n_total + 1)
    denom = n_total**3 - n_total
    c_factor = 1.0 - (sum(t**3 - t for t in tie_counts) / denom) if denom > 0 else 0.0
    if c_factor <= 0.0:
        return {"test": "kruskal_wallis", "k": k, "df": k - 1, "statistic": 0.0, "p_value": 1.0}

    h_adj = max(0.0, h_raw / c_factor)
    return {
        "test": "kruskal_wallis",
        "k": k,
        "df": k - 1,
        "statistic": h_adj,
        "p_value": chi2_sf(h_adj, k - 1),
    }
