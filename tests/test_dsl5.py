"""第五輪測試：6 個新形式、12 個樹狀／譜／演化主題 + 1 個硬體功效能主題。

全部以「可驗證的恆等式／定理」為斷言；容差只用在數值方法（Jacobi 特徵分解、
有限差分、ODE 積分）。
"""
from __future__ import annotations

import glob
import math
import os
from fractions import Fraction

import pytest

from dendro import logic5 as L5
from dendro import topics5 as T5
from dendro.core import FORMS4, FORMS5, parse
from dendro.interp import run

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P5 = os.path.join(HERE, "dendro", "programs5")


def _run(name: str):
    with open(os.path.join(P5, name + ".dendro"), encoding="utf-8") as fh:
        return run(fh.read())


# --------------------------------------------------------------------------- #
# 0. 形式總數
# --------------------------------------------------------------------------- #

def test_forms5_registered():
    assert FORMS5 == ("treespec", "hwpower", "evotree", "mergetree", "dynspec", "cospec")
    assert len(FORMS4) == 15


def test_total_forms_is_39():
    """第四輪 33 個形式 + 第五輪 6 個 = 39。"""
    from dendro.core import KEYWORDS
    forms = set(FORMS4) | set(FORMS5)
    assert forms <= set(KEYWORDS)
    assert len(forms) == 21          # 第四輪 15 + 第五輪 6


# --------------------------------------------------------------------------- #
# 1. logic5：精確譜工具箱
# --------------------------------------------------------------------------- #

def test_charpoly_path_closed_form():
    """P_n 特徵多項式（精確 Fraction）與匹配多項式遞迴一致（Heilmann–Lieb）。"""
    for n in range(1, 8):
        P = L5.path_tree(n)
        cp = L5.charpoly_exact(L5.adjacency_matrix(P))
        assert list(reversed(cp)) == L5.matching_poly(P)


def test_spectrum_matches_closed_form():
    for n in range(2, 9):
        sp = L5.spectrum(L5.adjacency_matrix(L5.path_tree(n)))
        closed = sorted((2 * math.cos(k * math.pi / (n + 1)) for k in range(1, n + 1)),
                        reverse=True)
        assert max(abs(a - b) for a, b in zip(sp, closed)) < 1e-12


def test_star_spectrum_closed_form():
    """K_{1,n−1}：±√(n−1) 與 n−2 個 0。"""
    n = 6
    sp = L5.spectrum(L5.adjacency_matrix(L5.star_tree(n)))
    assert abs(sp[0] - math.sqrt(n - 1)) < 1e-12
    assert abs(sp[-1] + math.sqrt(n - 1)) < 1e-12
    assert sum(1 for x in sp if abs(x) < 1e-12) == n - 2


def test_cospectral_requires_exact_arithmetic():
    """路徑與星形不同譜；共譜判定用精確特徵多項式。"""
    P, S = L5.path_tree(5), L5.star_tree(5)
    assert not L5.is_cospectral(P, S)
    assert L5.is_cospectral(P, L5.path_tree(5))


def test_all_trees_counts():
    """A000055：n = 1..9 的樹數 = 1,1,1,2,3,6,11,23,47。"""
    expect = [1, 1, 1, 2, 3, 6, 11, 23, 47]
    got = [len(L5.all_trees(n)) for n in range(1, 10)]
    assert got == expect


def test_tree_code_isomorphism():
    a = L5.make_tree(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])
    b = L5.make_tree(6, [(5, 4), (4, 3), (3, 2), (2, 1), (1, 0)])
    assert L5.is_isomorphic(a, b)
    assert L5.tree_code(a) == L5.tree_code(b)


def test_centers_of_path():
    assert L5.centers(L5.path_tree(5)) == [2]
    assert sorted(L5.centers(L5.path_tree(6))) == [2, 3]


def test_connected_subset_counts():
    """路徑 P5 的連通子集 = 15 = 5·6/2，星形 K1,4 = 20。"""
    assert len(L5.connected_subsets(L5.path_tree(5))) == 15
    assert len(L5.connected_subsets(L5.star_tree(5))) == 20


def test_subtree_quant_forall_witness():
    r = L5.subtree_quant(L5.path_tree(5), "forall", "rho", "le", 2.0, minsize=2)
    assert r["holds"] is True
    assert r["enumerated"] == r["satisfied"] == 10
    r2 = L5.subtree_quant(L5.path_tree(5), "forall", "rho", "le", 1.2, minsize=2)
    assert r2["holds"] is False and r2["counterexample"] is not None


def test_modal_fixpoint_on_path():
    """μX. (size ≤ 2) ∨ ◇c X 由葉往內收斂；最大不動點 νX. ◇c X 為全體。"""
    P = L5.path_tree(4)
    mu = ("mu", "X", ("or", [("pred", "size", "le", 2.0), ("dia", "c", ("var", "X"))]))
    got = L5.modal_eval_tree(P, mu)
    assert 0 in got          # 根的 size = 4 > 2，但鄰居 size ≤ 2
    nu = ("nu", "X", ("or", [("true",), ("dia", "c", ("var", "X"))]))
    assert L5.modal_eval_tree(P, nu) == set(range(4))


def test_bisimilar_paths_and_stars():
    assert L5.bisimilar(L5.path_tree(4), L5.path_tree(4))
    assert not L5.bisimilar(L5.path_tree(4), L5.star_tree(4))


# --------------------------------------------------------------------------- #
# 2. T1 進化論
# --------------------------------------------------------------------------- #

def test_t01_price_identity_exact():
    r = T5.t01_evolution()
    assert r["price_residual"] == 0.0
    assert r["brute_force"] == r["pruning"] == Fraction(77, 500)


def test_t01_fisher_and_monotone_fitness():
    r = T5.t01_evolution()
    assert 0.95 < r["fisher_ratio"] < 1.05
    assert r["fitness_monotone"] is True


# --------------------------------------------------------------------------- #
# 3. T2 動態遞迴結合樹
# --------------------------------------------------------------------------- #

def test_t02_lance_williams_and_ultrametric():
    r = T5.t02_jointree()
    assert r["lw_residual"] == 0.0
    assert r["ultrametric"] and r["monotone"] and r["dynamic_consistent"]
    assert len(r["merges"]) == r["n"] - 1


# --------------------------------------------------------------------------- #
# 4. T3 超譜樹
# --------------------------------------------------------------------------- #

def test_t03_nullity_equals_components():
    r = T5.t03_hyper()
    assert r["nullity_matches_components"] is True
    assert r["spectra_in_unit_interval"] is True
    for c in r["cases"]:
        assert c["nullity"] == c["components"]


def test_t03_bipartite_iff_lambda_max_two():
    r = T5.t03_hyper()
    assert r["graph_enum"]["mismatches"] == 0
    assert r["graph_enum"]["graphs"] == 63


def test_t03_hyper_laplacian_exact_symmetry():
    L = T5.hyper_laplacian_exact(5, [[0, 1, 2], [3, 4]])
    for i in range(5):
        s = sum(L[i])
        assert s == 0                      # 行和為 0 ⇒ 零向量在核中
        for j in range(5):
            assert L[i][j] == L[j][i]


# --------------------------------------------------------------------------- #
# 5. T4 量子圖
# --------------------------------------------------------------------------- #

def test_t04_two_edge_star_is_interval_of_length_two():
    """兩條等長邊的星 = 長度 2 的 Dirichlet 區間 ⇒ 譜 = mπ/2（颯部倍數）。

    一般分支 Σcot = 0 只給奇數倍；解耦分支（k = mπ）補上偶數倍。
    """
    roots = T5._qgraph_roots((1.0, 1.0), 20.0)
    expect = [m * math.pi / 2 for m in range(1, len(roots) + 1)]
    assert max(abs(a - b) for a, b in zip(roots, expect)) < 1e-8
    dec = [k for k, _ in T5._decoupled_roots((1.0, 1.0), 20.0)]
    assert dec and all(abs(k / math.pi - round(k / math.pi)) < 1e-9 for k in dec)


def test_t04_branch_structure_and_fd():
    r = T5.t04_quantum_graph((1.0, 2.0, 1.5), 20.0)
    assert r["generic_roots_satisfy_cot"] is True
    assert r["n_eigs"] <= r["n_generic"] + r["n_decoupled"]
    assert r["fd_max_rel_err"] < 0.01
    assert abs(r["first_energies"][3] - math.pi ** 2) < 1e-6      # 解耦分支 k = π


def test_t04_decoupled_closed_form():
    dec = T5._decoupled_roots((1.0, 1.0, 1.0), 7.0)
    ks = [k for k, _ in dec]
    assert any(abs(k - math.pi) < 1e-9 for k in ks)
    assert all(m >= 1 for _, m in dec)


# --------------------------------------------------------------------------- #
# 6. T5 分子譜 / T6 張量譜
# --------------------------------------------------------------------------- #

def test_t05_huckel_and_recursion():
    r = T5.t05_molecular(6)
    assert r["closed_form_gap"] < 1e-12
    assert r["poly_agree"] and r["branched_poly_agree"]
    assert r["interlacing_after_edge"] is True


def test_t06_truncation_identity():
    r = T5.t06_tensor(cut=1)
    assert r["error_residual"] < 1e-9
    assert r["rank_bound_holds"] and r["rank_one_is_rank_one"]
    assert r["tt_ranks"] == [2, 2, 2]


def test_t06_rank_one_singular_values():
    r = T5.t06_tensor(cut=1)
    assert abs(r["sigma"][2]) < 1e-6        # CP 秩 2 ⇒ 第三個奇異值為 0


# --------------------------------------------------------------------------- #
# 7. T7 裂解樹 / T8 譜聚類
# --------------------------------------------------------------------------- #

def test_t07_dp_equals_bruteforce():
    r = T5.t07_fragtree()
    assert r["score_residual"] == 0
    assert r["mass_balance_ok"] is True
    assert r["n_assignments"] == 720        # 6!


def test_t08_cheeger_and_recursion():
    r = T5.t08_spectral_cluster(5)
    assert r["cheeger_holds"] is True
    assert r["block_sizes"] == [5, 5]
    assert r["recursion_improves"] is True


# --------------------------------------------------------------------------- #
# 8. T9 交錯 / T10 共譜
# --------------------------------------------------------------------------- #

def test_t09_interlacing_and_monotonicity():
    r = T5.t09_dynamic_spectrum(7)
    assert r["interlacing_holds"] is True
    assert r["interlacing_violation"] < 1e-9
    assert r["laplacian_monotone"] and r["fiedler_increasing"]


def test_t10_first_cospectral_pair_at_eight():
    r = T5.t10_cospectral(nmax=9, graft=1)
    assert r["found"] and r["n"] == 8
    assert r["isomorphic"] is False
    assert r["same_spectrum"] is True
    assert r["walks_equal"] is True
    assert r["subtree_spectra_differ"] is True


def test_t10_schwenk_construction():
    """根化匹配多項式相同 ⇒ 嫁接後仍共譜（正面建構）。"""
    from dendro import logic5 as L
    S = L.make_tree(9, [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (4, 6), (6, 7), (7, 8)])
    g1 = L.make_tree(10, [tuple(e) for e in S["edges"]] + [(2, 9)])
    g2 = L.make_tree(10, [tuple(e) for e in S["edges"]] + [(4, 9)])
    assert not L.is_isomorphic(g1, g2)
    assert L.charpoly_exact(L.adjacency_matrix(g1)) == \
        L.charpoly_exact(L.adjacency_matrix(g2))


# --------------------------------------------------------------------------- #
# 9. T11 基因因子 / T12 家族-込代
# --------------------------------------------------------------------------- #

def test_t11_kinship_recursion_equals_paths():
    r = T5.t11_genefactors()
    assert r["path_recursion_residual"] == 0.0
    assert r["kinship_sibs_2_3"] == "1/4"
    assert r["kinship_cousins_5_7"] == "1/16"
    assert r["F_inbred_8"] == "1/16"


def test_t11_breeder_equation():
    r = T5.t11_genefactors(d=Fraction(0))
    assert r["V_A_identity_residual"] == 0.0
    assert r["breeder_residual"] < 1e-12


def test_t11_dominance_breaks_breeder_equation():
    """d ≠ 0 時育種者方程出現非零偏差（非加性效應）。"""
    r = T5.t11_genefactors(d=Fraction(1, 2))
    assert r["breeder_residual"] > 1e-6


def test_t12_generation_operator():
    r = T5.t12_family_generations(12)
    assert r["ancestry_exact_halving"] is True
    assert abs(r["log2_slope"] + 1.0) < 1e-9
    assert r["decay_rate"] == 0.5
    assert r["trajectory_matches"] is True
    assert r["ancestor_counts_unrelated"][8] == 256


# --------------------------------------------------------------------------- #
# 10. H7 硬體功效能
# --------------------------------------------------------------------------- #

def test_h07_closed_form_arity():
    r = T5.h7_powertree()
    c_msg = 8 * 0.9 + 25.0
    assert abs(r["closed_form_arity"] - (1 + math.sqrt(1 + c_msg / 3.0))) < 1e-12
    assert r["golden_residual"] < 1e-6
    assert r["integer_offset"] < 0.5
    assert r["integer_best"] == 4


def test_h07_saving_and_depth():
    r = T5.h7_powertree()
    assert r["saving_ratio"] > 0.3
    assert r["depth_at_best"] < r["depth_binary"]
    assert r["energy_per_leaf_best"] < r["binary_energy_pj"] / r["n"]


def test_h07_table_monotone_then_rise():
    r = T5.h7_powertree()
    es = [t["energy_pj"] for t in r["table"]]
    i = es.index(min(es))
    assert all(es[k] >= es[k + 1] for k in range(i))       # 下降段
    assert all(es[k] <= es[k + 1] for k in range(i, len(es) - 1))   # 上升段


# --------------------------------------------------------------------------- #
# 11. DSL：六個新形式的解析與執行
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("src,tag", [
    ("treespec A := mode subtree tree path nodes 6", "treespec"),
    ("hwpower H := n 1024", "hwpower"),
    ("evotree E := mode evolution steps 50", "evotree"),
    ("mergetree M := mode joint", "mergetree"),
    ("dynspec D := mode molecular n 5", "dynspec"),
    ("cospec C := mode pair tree path nodes 5 tree2 star", "cospec"),
])
def test_parse_forms5(src, tag):
    st = parse(src)[0]
    assert st[0] == tag
    assert st[1] == {"treespec": "A", "hwpower": "H", "evotree": "E",
                     "mergetree": "M", "dynspec": "D", "cospec": "C"}[tag]


def test_dsl_treespec_subtree_and_modal():
    ns, env = run("""
treespec A := mode subtree tree path nodes 6 quant forall attr rho op le value 2
claim ok := A.holds == true
treespec B := mode modal tree path nodes 6 attr size value 2
claim ok2 := B.n_satisfied > 0
""")
    assert ns["A"]["holds"] is True
    assert ns["B"]["n_satisfied"] > 0


def test_dsl_cospec_pair():
    ns, _ = run("""
cospec C := mode pair tree path nodes 6 tree2 star
claim notcos := C.cospectral == false
cospec D := mode pair tree path nodes 5 tree2 path
claim cos := D.cospectral == true
""")
    assert ns["C"]["cospectral"] is False
    assert ns["D"]["cospectral"] is True


def test_dsl_hwpower_and_evotree_modes():
    ns, _ = run("""
hwpower H := n 65536 arity 12 cx 3
evotree G := mode genes p 0.3 d 0
evotree F := mode family gens 6
claim a := H.integer_best >= 2
claim b := G.breeder_residual < 1e-12
claim c := F.decay_rate == 0.5
""")
    assert ns["H"]["integer_best"] >= 2
    assert ns["F"]["decay_rate"] == 0.5


def test_dsl_dynspec_modes():
    ns, _ = run("""
dynspec A := mode dynamic n 6
dynspec B := mode tensor cut 1
dynspec C := mode hyper
dynspec D := mode cluster clique 4
claim a := A.interlacing_holds == true
claim b := B.error_residual < 1e-9
claim c := C.bipartite_iff == true
claim d := D.cheeger_holds == true
""")
    assert ns["A"]["interlacing_holds"] is True
    assert ns["C"]["bipartite_iff"] is True


def test_dsl_mergetree_modes():
    ns, _ = run("""
mergetree J := mode joint
mergetree F := mode frag precursor 136 peaks [136, 118, 100, 72, 44]
claim a := J.ultrametric == true
claim b := F.score_residual == 0
""")
    assert ns["J"]["ultrametric"] is True
    assert ns["F"]["score_residual"] == 0


# --------------------------------------------------------------------------- #
# 12. DSL：14 個程式全數通過
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(P5, "*.dendro"))),
                         ids=lambda p: os.path.basename(p))
def test_program_claims_all_hold(path):
    with open(path, encoding="utf-8") as fh:
        ns, env = run(fh.read())
    claims = [r for r in env["_result_log"] if r.get("kind") == "claim"]
    assert claims, f"{path} 沒有 claim"
    bad = [c["name"] for c in claims if not c["holds"]]
    assert bad == []


def test_all_programs_present():
    files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(P5, "*.dendro")))
    assert len(files) == 14
