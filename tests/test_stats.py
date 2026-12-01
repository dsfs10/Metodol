import unittest

from human_supervision_experiments.stats import (
    chi2_sf,
    chi_square_contingency,
    cochrans_q_test,
    descriptive_stats,
    fisher_exact_2x2,
    friedman_test,
    holm_bonferroni,
    kruskal_wallis_test,
    mann_whitney_u,
    mcnemar_test,
    wilcoxon_signed_rank,
)


class StatsTests(unittest.TestCase):
    def test_descriptive_stats_iqr(self) -> None:
        stats = descriptive_stats([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(stats["mean"], 3.0)
        self.assertEqual(stats["median"], 3.0)
        self.assertEqual(stats["q1"], 2.0)
        self.assertEqual(stats["q3"], 4.0)
        self.assertEqual(stats["iqr"], 2.0)

    def test_chi2_sf_reference_values(self) -> None:
        # Known critical values: chi2(df=1) at 3.841459 -> p ≈ 0.05; chi2(df=3) at 7.814728 -> p ≈ 0.05
        self.assertAlmostEqual(chi2_sf(3.8414588, 1), 0.05, places=4)
        self.assertAlmostEqual(chi2_sf(7.8147279, 3), 0.05, places=4)
        self.assertAlmostEqual(chi2_sf(0.0, 2), 1.0, places=6)

    def test_holm_bonferroni(self) -> None:
        adjusted = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
        # Sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotonic max -> 0.06
        self.assertAlmostEqual(adjusted[3], 0.02, places=6)
        self.assertAlmostEqual(adjusted[0], 0.03, places=6)
        self.assertAlmostEqual(adjusted[2], 0.06, places=6)
        self.assertAlmostEqual(adjusted[1], 0.06, places=6)

    def test_mcnemar_exact(self) -> None:
        # b01=6, b10=0 -> exact two-sided p = 2 * (1 / 64) = 0.03125
        a = [False] * 6 + [True, True]
        b = [True] * 6 + [True, True]
        res = mcnemar_test(a, b)
        self.assertEqual(res["b01"], 6)
        self.assertEqual(res["b10"], 0)
        self.assertAlmostEqual(res["p_value"], 0.03125, places=6)

    def test_cochrans_q(self) -> None:
        # Strong difference across 3 conditions over 8 tasks
        matrix = [
            [False, True, True],
            [False, True, True],
            [False, True, True],
            [False, False, True],
            [False, False, True],
            [False, False, True],
            [True, True, True],
            [False, False, False],
        ]
        res = cochrans_q_test(matrix)
        self.assertEqual(res["df"], 2)
        self.assertGreater(res["statistic"], 6.0)
        self.assertLess(res["p_value"], 0.05)

    def test_fisher_exact_2x2(self) -> None:
        # Classic lady tasting tea: 4/4 vs 0/4 -> two-sided p = 2 / C(8,4) = 2/70 ≈ 0.028571
        res = fisher_exact_2x2(4, 4, 0, 4)
        self.assertAlmostEqual(res["p_value"], 2.0 / 70.0, places=6)

    def test_chi_square_contingency(self) -> None:
        res = chi_square_contingency([(1, 10), (5, 10), (9, 10)])
        self.assertEqual(res["df"], 2)
        self.assertAlmostEqual(res["statistic"], 12.8, places=4)
        self.assertLess(res["p_value"], 0.005)

    def test_wilcoxon_signed_rank_exact_and_effect_size(self) -> None:
        x = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        y = [12.0, 25.0, 34.0, 46.0, 58.0, 70.0]
        res = wilcoxon_signed_rank(x, y)
        # All 6 positive differences -> W=0, exact two-sided p = 2/64 = 0.03125, rank_biserial = 1.0
        self.assertEqual(res["statistic"], 0.0)
        self.assertAlmostEqual(res["p_value"], 0.03125, places=6)
        self.assertAlmostEqual(res["rank_biserial"], 1.0, places=6)

    def test_friedman_test(self) -> None:
        matrix = [
            [1.0, 2.0, 3.0],
            [1.5, 2.5, 3.5],
            [2.0, 3.0, 4.0],
            [1.0, 3.0, 5.0],
            [2.0, 4.0, 6.0],
        ]
        res = friedman_test(matrix)
        # Perfect consistent ordering across 5 blocks x 3 conditions -> chi2_F = 10.0
        self.assertAlmostEqual(res["statistic"], 10.0, places=6)
        self.assertLess(res["p_value"], 0.01)

    def test_mann_whitney_u_exact(self) -> None:
        x = [1.0, 2.0, 3.0, 4.0]
        y = [5.0, 6.0, 7.0, 8.0]
        res = mann_whitney_u(x, y)
        # Completely separated -> U=0, exact two-sided p = 2 / C(8,4) = 2/70, rank_biserial = +1.0
        self.assertEqual(res["statistic"], 0.0)
        self.assertAlmostEqual(res["p_value"], 2.0 / 70.0, places=6)
        self.assertAlmostEqual(res["rank_biserial"], 1.0, places=6)

    def test_kruskal_wallis(self) -> None:
        res = kruskal_wallis_test([[1.0, 2.0, 3.0], [10.0, 11.0, 12.0], [20.0, 21.0, 22.0]])
        self.assertEqual(res["df"], 2)
        self.assertAlmostEqual(res["statistic"], 7.2, places=6)
        self.assertLess(res["p_value"], 0.05)
