"""每一個定理的「可執行版本」：pytest 斷言。

    python -m pytest tests -q
"""
from __future__ import annotations

import math
import random
from fractions import Fraction as F

import pytest

from pedigree_algebra import branching, coalescent, pedigree, recomb_network, species, spectrum


# ---------------------------------------------------------------- species ---
def test_lagrange_equals_fixed_point():
    phi = [F(1)] * 11
    lag = species.lagrange_coefficients(phi, 10)
    fixed = species.ps_solve_functional(
        lambda T, n: species.ps_inv(species.ps_add([F(1)], species.ps_scale(T, -1, n), n), n), 11)
    assert lag == fixed
    assert [int(c) for c in lag[1:]] == [1, 1, 2, 5, 14, 42, 132, 429, 1430, 4862]


def test_cayley_and_topologies():
    cat = species.rooted_labeled_trees(9)
    assert [cat[n] // n for n in range(2, 10)] == [n ** (n - 2) for n in range(2, 10)]
    assert [species.rooted_binary_trees(n) for n in range(2, 7)] == [1, 3, 15, 105, 945]
    assert species.labeled_histories(5) == 180


def test_pedigree_species_is_catalan():
    g = species.pedigree_gf([], 6)
    assert [int(g[m]) for m in range(1, 7)] == [1, 1, 2, 5, 14, 42]


# -------------------------------------------------------------- branching ---
def test_borel_tanner_closed_form():
    q = F(1, 3)
    phi = branching.geometric_phi(q, 30)
    pmf = branching.total_progeny_pmf(phi, 30)
    assert pmf[1:] == [branching.borel_tanner_closed_form(q, n) for n in range(1, 31)]
    assert abs(float(sum(pmf)) - 1) < 2e-3


def test_yaglom_limit():
    m = 0.5
    p = [(1 - m / (1 - m)) * 0 + (1 - 1 / 3) * (1 / 3) ** k for k in range(30)]
    res = branching.yaglom_check(p, 20, [0.0] + [(1 - 0.5) * 0.5 ** (k - 1) for k in range(1, 60)])
    assert res["final_sup_distance"] < 1e-4


def test_spine_is_size_biased():
    rng = random.Random(11)
    p = [1 / 3, 1 / 3, 1 / 3]
    n = 12
    exact = branching.z_distribution(p, n, 200)[n]
    reps = 4000
    emp = [0] * 200
    for _ in range(reps):
        emp[branching.spine_tree_z(p, n, rng)] += 1
    sup = max(abs(emp[k] / reps - k * exact[k]) for k in range(1, 100))
    assert sup < 0.02
    # martingale identity
    alive = sum(exact[1:])
    assert abs(sum(k * exact[k] for k in range(200)) / alive - 1 / alive) < 1e-9


def test_crt_scaling_increases_slowly():
    rows = branching.crt_scaling(sizes=(51, 201), reps=60, seed=3)
    assert rows[0]["H_over_sqrt_n_mean"] > 1.0
    assert abs(rows[1]["H_over_sqrt_n_mean"] - rows[0]["H_over_sqrt_n_mean"]) < 1.5


# ------------------------------------------------------------- coalescent ---
def test_kingman_moments():
    ex = coalescent.exact_kingman(12)
    assert abs(ex["E_TMRCA"] - 2 * (1 - 1 / 12)) < 1e-12
    assert abs(ex["E_total_length"] - 2 * sum(1 / k for k in range(1, 12))) < 1e-12
    assert abs(sum(ex["E_L_i"].values()) - ex["E_total_length"]) < 1e-12


def test_yule_sackin_by_enumeration():
    for n in (3, 4, 5):
        row = coalescent.yule_sackin_enumeration(n)
        assert row["histories"] == math.factorial(n) * math.factorial(n - 1) // 2 ** (n - 1)
        assert row["mean_Sackin"] == pytest.approx(row["E_Sackin_formula_2n(Hn-1)"])


def test_lambda_closed_form_matches_integral():
    for b, k in ((5, 2), (5, 3), (8, 2)):
        assert coalescent.lambda_beta(1.5, b, k) == pytest.approx(
            coalescent.lambda_beta_numeric(1.5, b, k), abs=1e-8)


def test_alpha_two_gives_kingman():
    assert coalescent.expected_tmrca_beta(1.9999, 12) == pytest.approx(2 * (1 - 1 / 12), abs=1e-3)


def test_multiple_merger_tmrca_is_bounded():
    s = coalescent.expected_tmrca_beta_series(1.5, 400)
    assert s[400] < 2.2 and s[400] > s[10]      # grows far slower than 2 log n


def test_wright_fisher_pair_coalescence():
    assert coalescent.wf_two_lineage_theory(25)["E_T2_generations"] == 25.0


# --------------------------------------------------------------- pedigree ---
def test_henderson_identities():
    h = pedigree.henderson(pedigree.demo_pedigree())
    assert h["(I-P)A(I-P)^T_diagonal"]
    assert h["G_formula_1-(a_ss+a_dd)/4"]
    assert h["A_eq_(I-P)^-1_G_(I-P)^-T"]
    assert h["A^-1_eq_(I-P)^T_G^-1_(I-P)"]
    assert h["A_inv_nonzeros"] < h["A_is_dense_nonzero"]


def test_neumann_series():
    assert pedigree.neumann_series(pedigree.demo_pedigree())["A_eq_sum_P^k_G_P^lT"]


def test_inbreeding_matrix_equals_paths():
    ped = pedigree.demo_pedigree()
    A = pedigree.tabular(ped)
    for i in range(len(ped)):
        assert A[i][i] - 1 == pedigree.inbreeding_by_paths(ped, i)


def test_memory_partition_of_unity():
    C = pedigree.foundation_coefficients([(None, None), (None, None), (0, 1)])
    assert sum(C[2]) - C[2][2] == 1


# ---------------------------------------------------------- recombination ---
def test_matrix_tree_theorem_counts_displayed_trees():
    for r in range(4):
        n, edges, retic = recomb_network.make_network(r) if r else (2, [(0, 1)], [])
        assert recomb_network.arborescence_count(n, edges, 0) == 2 ** r
        assert recomb_network.displayed_trees_by_enumeration(n, edges, retic) == 2 ** r


def test_four_gamete_rule():
    assert recomb_network.four_gamete_verification()["rule_compatible_iff_at_most_3_gametes"]


def test_ld_decays_geometrically():
    rows = recomb_network.ld_decay_exact(F(1, 10), 5)
    D = [F(r["D"]) for r in rows]
    assert D[1] == F(9, 40) and D[5] == D[1] * F(9, 10) ** 4


# --------------------------------------------------------------- spectrum ---
def test_trace_and_kirchhoff():
    rng = random.Random(5)
    root, _ = spectrum.build_kingman_tree(7, rng)
    t = spectrum.as_tree(root)
    spec = spectrum.spectrum_report(t)
    assert spec["trace_C"] == pytest.approx(spec["sum_eigenvalues"], rel=1e-9)
    lap = spectrum.laplacian_check(t)
    assert lap["sum_eigenvalues"] == pytest.approx(lap["2_times_total_length"], rel=1e-9)
    assert lap["product_nonzero_over_n"] == pytest.approx(1.0, rel=1e-9)


def test_pic_contrasts_are_iid():
    rng = random.Random(7)
    res = spectrum.pic_simulation(7, 400, 1.0, rng)
    assert res["var_z"] == pytest.approx(1.0, abs=0.15)
    assert abs(res["corr_consecutive"]) < 0.1


def test_stratified_polygenic_variance():
    p = [F(1, 10), F(2, 5), F(1, 2)]
    a = [F(1, 5), F(1, 25), F(1, 10)]
    res = spectrum.polygenic_strata(p, a, {"pathway_A": [0, 2], "pathway_B": [1]})
    assert res["sum_matches_total"]


def test_mutation_spectrum():
    rng = random.Random(3)
    res = spectrum.mutation_age_simulation(8, 2.0, 2500, rng)
    for row in res["rows"]:
        assert row["E_mutations"] == pytest.approx(row["theta/i"], abs=0.12)
        assert row["E_total_length"] == pytest.approx(row["E_total_length_theory_2_over_i"], abs=0.1)
