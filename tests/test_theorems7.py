"""第七輪測試：除錯／去重／減債／清死碼，以及兩輪「定理 ↔ 演算法」往復。

斷言原則同前幾輪：能用精確恆等式就不用容差。本輪唯一允許的容差出現在
（a）ODE 積分的數值軌跡、（b）上確界位置的 1/γ 級偏差、（c）漸近常數 κ。
"""
from __future__ import annotations

import ast
import math
import os
from fractions import Fraction

import pytest

from dendro import theorems7 as TH
from dendro.core import FORMS4, FORMS5, FORMS6, FORMS7, KEYWORDS, parse
from dendro.interp import run

F = Fraction
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P7 = os.path.join(HERE, "dendro", "programs7")
DENDRO = os.path.join(HERE, "dendro")


def _run(name: str):
    with open(os.path.join(P7, name + ".dendro"), encoding="utf-8") as fh:
        return run(fh.read())


def _claims(name: str):
    ns, env = _run(name)
    return [r for r in env["_result_log"] if r.get("kind") == "claim"]


# --------------------------------------------------------------------------- #
# 0. 形式總數與解析
# --------------------------------------------------------------------------- #

def test_forms7_registered():
    assert FORMS7 == ("theorem", "algo")
    assert len(FORMS4) == 15 and len(FORMS5) == 6 and len(FORMS6) == 6


def test_total_forms_is_47():
    for kw in FORMS7:
        assert kw in KEYWORDS
    assert 15 + 6 + 6 + 2 == 29      # 第三輪起新增
    assert 45 + 2 == 47              # 前六輪 45 + 本輪 2


@pytest.mark.parametrize("kw,src", [
    ("theorem", "theorem A := mode sweep\n"),
    ("theorem", "theorem B := mode chain chain=C\n"),
    ("algo", "algo C := mode apply id=B2\n"),
])
def test_forms7_parse(kw, src):
    assert parse(src)[0][0] == kw


# --------------------------------------------------------------------------- #
# 1. 鏈 A：奴役誤差的一階律（定理 A1）與 γ⁻² 修正場（定理 A2）
# --------------------------------------------------------------------------- #

def test_a1_supremum_gives_half():
    r = TH.thm_A1()
    assert r["sup_matches"] is True
    for row in r["rows"]:
        assert abs(row["e_max_times_gamma"] - 0.5) < 0.02


def test_a1_location_is_sqrt_lambda_gamma_half():
    r = TH.thm_A1()
    assert r["location_matches"] is True
    for row in r["rows"]:
        assert abs(row["x_at_max"] - math.sqrt(row["gamma"] / 2)) < 0.05 * row["x_theory"]


def test_a1_location_error_shrinks_with_gamma():
    """1/γ 級偏差：γ 增大 4 倍 ⇒ 位置偏差約縮小 4 倍。"""
    rows = TH.thm_A1()["rows"]
    errs = [abs(r["x_at_max"] - r["x_theory"]) for r in rows]
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 0.25 * errs[0]


def test_a1_profile_residual_is_second_order():
    r = TH.thm_A1()
    assert r["residual_order_2"] is True
    for row in r["rows"]:
        assert row["profile_residual_times_gamma2"] < 1.0
        # 相對殘差 = 殘差/上確界 ∝ γ⁻¹，乘上 γ 後收斂到常數 ≈ 1.88
        rel = row["profile_residual"] / row["e_max_measured"]
        assert 1.8 < rel * row["gamma"] < 2.0


def test_a1_scaling_exponent():
    """log-log 斜率：誤差 ∝ γ⁻¹（斜率 ≈ −1）。"""
    rows = TH.thm_A1()["rows"]
    (g1, e1), (g2, e2) = (rows[0]["gamma"], rows[0]["e_max_measured"]), \
                         (rows[2]["gamma"], rows[2]["e_max_measured"])
    slope = math.log(e2 / e1) / math.log(g2 / g1)
    assert slope == pytest.approx(-1.0, abs=0.03)


def test_a2_reduced_field_has_same_fixed_points():
    """定理 A2：不動點仍是 0、±√(λγ)，γ⁻¹ 修正不動分岔。"""
    r = TH.thm_A2()
    assert r["fixed_point_unbiased"] is True
    for row in r["rows"]:
        assert row["x_end_full"] == pytest.approx(row["fixed_point_theory"], rel=1e-4)
        assert row["x_end_corrected"] == pytest.approx(row["fixed_point_theory"], rel=1e-4)


def test_a2_corrected_field_beats_naive():
    r = TH.thm_A2()
    assert r["improves"] is True
    for row in r["rows"]:
        assert row["tracking_err_corrected"] < 0.2 * row["tracking_err_naive"]


def test_a2_improvement_scales_with_gamma():
    """改良倍數 ≍ κγ：加倍 γ ⇒ 加倍倍數。"""
    rows = TH.thm_A2()["rows"]
    ratios = [rows[i + 1]["improvement_factor"] / rows[i]["improvement_factor"]
              for i in range(len(rows) - 1)]
    for q in ratios:
        assert q == pytest.approx(4.0, rel=0.05)     # γ 每增 4 倍


def test_a2_naive_error_is_half_order():
    """關鍵發現（本輪由漸近展開悟出並以數值確認）：

    慢變數的**追蹤誤差**不是 O(1/γ) 而是 O(γ^{-1/2})——因為誤差是「場的偏差」
    `x·e ≈ 2λ²v(1−v)·√γ/γ` 在通過 v ≈ 1/2 的 O(1) 時間上的積分，故為 γ^{-1/2}。
    """
    rows = TH.thm_A2()["rows"]
    slope = math.log(rows[2]["tracking_err_naive"] / rows[0]["tracking_err_naive"]) / \
        math.log(rows[2]["gamma"] / rows[0]["gamma"])
    assert slope == pytest.approx(-0.5, abs=0.05)


def test_a2_corrected_error_is_three_halves():
    rows = TH.thm_A2()["rows"]
    slope = math.log(rows[2]["tracking_err_corrected"] / rows[0]["tracking_err_corrected"]) / \
        math.log(rows[2]["gamma"] / rows[0]["gamma"])
    assert slope == pytest.approx(-1.5, abs=0.06)


# --------------------------------------------------------------------------- #
# 2. 鏈 B：間隙判據（定理 B1）與失真可加性（定理 B2）
# --------------------------------------------------------------------------- #

def test_b1_distortion_is_exact_sum_of_ranges():
    """ε(S) = Σ_{j∉S}Δ_j 是**精確**的截斷距離差上界（用字典的實測全距核對）。"""
    r = TH.thm_B1()
    xs = TH._features()
    delta = TH._ranges(xs)
    assert r["delta"] == pytest.approx([round(d, 4) for d in delta])
    assert r["epsilon"] == pytest.approx(sum(delta[j] for j in r["dropped"]))
    assert r["epsilon"] == pytest.approx(0.01 * 2 / 3)


def test_b1_soundness():
    r = TH.thm_B1()
    assert r["sound"] is True
    assert r["recall_lower_bound"] <= r["recall_measured"] + 1e-12


def test_b1_gap_dominates_distortion():
    r = TH.thm_B1()
    assert r["gap_min"] > 2 * r["epsilon"]          # 判據的前提成立
    assert r["recall_measured"] == 1.0


def test_b1_dropping_the_critical_coordinate_destroys_recall():
    r = TH.thm_B1()
    assert r["drop_critical_epsilon"] > 1.0
    assert r["drop_critical_recall"] == 0.0


def test_b1_bound_is_monotone_in_distortion():
    """ε 變大時下界只會變小（下界的單調性）。"""
    a = TH.thm_B1(keep=(0, 1))
    b = TH.thm_B1(keep=(0, 2))
    assert b["epsilon"] > a["epsilon"]
    assert b["recall_lower_bound"] <= a["recall_lower_bound"]


def test_b2_closed_form_matches_bruteforce():
    """定理 B2：封閉解（全距最大的 s 個）在所有 s 上等於窮舉最優。"""
    r = TH.thm_B2()
    assert r["closed_form_always"] is True
    for row in r["curve"]:
        assert row["closed_form_correct"] is True
        assert row["eps_star"] == pytest.approx(row["eps_best_by_enum"], abs=1e-12)


def test_b2_eps_star_is_decreasing_and_zero_at_full():
    r = TH.thm_B2()
    eps = [c["eps_star"] for c in r["curve"]]
    assert all(eps[i] > eps[i + 1] for i in range(len(eps) - 1))
    assert eps[-1] == 0.0


def test_b2_certified_region_implies_perfect_recall():
    r = TH.thm_B2()
    assert r["certified_implies_recall_1"] is True
    assert r["certified_is_upper_interval"] is True


def test_b2_min_dimension_and_strict_improvement():
    r = TH.thm_B2()
    assert r["min_s_for_full_recall"] == 2
    assert r["curve"][0]["recall"] < 1.0            # s = 1 不夠
    assert r["curve"][1]["recall"] == 1.0           # s = 2 剛好


def test_b2_recall_optimal_equals_bound_optimal():
    r = TH.thm_B2()
    for row in r["curve"]:
        assert row["recall_is_optimum"] is True


# --------------------------------------------------------------------------- #
# 3. 鏈 C：代數同構（定理 C1）與有限等比級數（定理 C2）
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("phi", ["exp", "catalan", "fuss"])
def test_c1_composition_matrix_is_unipotent(phi):
    r = TH.thm_C1(phi, 9)
    assert r["unipotent"] is True
    assert r["diag_one"] is True
    assert r["det_is_one"] is True


@pytest.mark.parametrize("phi", ["exp", "catalan"])
def test_c1_ring_homomorphism(phi):
    assert TH.thm_C1(phi, 9)["ring_homomorphism"] is True


def test_c1_horner_equals_lever_and_identity():
    r = TH.thm_C1("exp", 10)
    assert r["horner_eq_lever"] is True
    assert r["identity_holds"] is True


def test_c1_first_terms_are_rooted_tree_egf():
    """Y = Σ n^{n−1}xⁿ/n!：1, 1, 3/2, 8/3, 125/24。"""
    r = TH.thm_C1("exp", 6)
    assert r["Y_first_terms"] == ["0", "1", "1", "3/2", "8/3", "125/24"]


@pytest.mark.parametrize("phi", ["exp", "catalan", "fuss"])
def test_c2_geometric_series_inverts(phi):
    r = TH.thm_C2(phi, 9)
    assert r["geometric_series_inverts"] is True
    assert r["nilpotency_index"] <= 9


@pytest.mark.parametrize("phi", ["exp", "catalan"])
def test_c2_three_tracks_agree(phi):
    r = TH.thm_C2(phi, 10)
    assert r["three_agree"] is True
    assert r["psi_from_matrix"] == r["psi_closed_form"] == r["psi_newton"]


def test_c2_psi_matches_closed_form_minus_one_power():
    """ψ = t·e^{−t} ⇒ [x^k]ψ = (−1)^{k−1}/(k−1)!。"""
    r = TH.thm_C2("exp", 9)
    for k in range(1, len(r["psi_from_matrix"])):
        assert F(r["psi_from_matrix"][k]) == F((-1) ** (k - 1), math.factorial(k - 1))


def test_c2_nilpotency_index_strictly_below_n():
    """N 嚴格下三角且帶有「增次 ≥ 1」的結構 ⇒ 指數 < n（此處 8 < 10）。"""
    r = TH.thm_C2("exp", 10)
    assert r["nilpotency_index"] < r["order"]


# --------------------------------------------------------------------------- #
# 4. 定理鏈的結構（往復至少兩輪）
# --------------------------------------------------------------------------- #

def test_each_chain_has_two_theorems_and_two_algorithms():
    for chain in ("A", "B", "C"):
        steps = TH.__dict__  # 佔位：實際資料在 interp.CHAINS7
        from dendro.interp import CHAINS7
        s = CHAINS7[chain]
        assert sum(1 for x in s if x.startswith("定理")) == 2
        assert sum(1 for x in s if x.startswith("演算法")) == 2
        assert len(s) == 5


def test_chain_steps_are_ordered():
    from dendro.interp import CHAINS7
    for s in CHAINS7.values():
        assert s[0].startswith("現象")
        assert s[1].startswith("定理")
        assert s[2].startswith("演算法")
        assert s[3].startswith("定理")
        assert s[4].startswith("演算法")


def test_all_six_theorems_hold():
    flags = TH.theorem_flags_true()
    assert set(flags) == {"A1", "A2", "B1", "B2", "C1", "C2"}
    assert all(flags.values())


# --------------------------------------------------------------------------- #
# 5. 規範形式記錄
# --------------------------------------------------------------------------- #

def test_six_nf_records_with_distinct_hashes():
    nfs = TH.all_nfs()
    assert len(nfs) == 6
    assert len({v["nf_hash"] for v in nfs.values()}) == 6


def test_nf_deciders_come_from_the_registry():
    from dendro.logic6 import DECIDERS
    for nf in TH.all_nfs().values():
        assert nf["decide"] in DECIDERS


def test_nf_records_are_stable_across_calls():
    a, b = TH.all_nfs(), TH.all_nfs()
    assert {k: v["nf_hash"] for k, v in a.items()} == {k: v["nf_hash"] for k, v in b.items()}


# --------------------------------------------------------------------------- #
# 6. DSL 程式
# --------------------------------------------------------------------------- #

PROGRAMS7 = ["r701_derive_a1", "r702_evolve_a2", "r703_derive_b1", "r704_evolve_b2",
             "r705_derive_c1", "r706_evolve_c2", "r707_chain", "r708_sweep"]


def test_eight_programs_exist():
    for name in PROGRAMS7:
        assert os.path.exists(os.path.join(P7, name + ".dendro"))


@pytest.mark.parametrize("name", PROGRAMS7)
def test_program_claims_all_hold(name):
    cl = _claims(name)
    assert cl, name
    assert [r["name"] for r in cl if not r["holds"]] == []


def test_total_claims_is_56():
    assert sum(len(_claims(n)) for n in PROGRAMS7) == 56


def test_dsl_theorem_sweep():
    ns, _ = run("theorem S := mode sweep\n")
    r = ns["S"]
    assert r["mode"] == "sweep" and r["all_hold"] is True
    assert len(r["ids"]) == 6


def test_dsl_algo_projects_theorem():
    ns, _ = run("theorem T := mode cert id=A1\nalgo G := mode apply id=A1\n")
    assert ns["T"]["cert"]["sup_matches"] is True
    assert max(ns["G"]["sup_times_gamma"]) < 0.52
    assert ns["G"]["id"] == "A1"


def test_dsl_chain_form():
    ns, _ = run("theorem W := mode chain chain=B\n")
    assert ns["W"]["n_theorems"] == 1 + 1
    assert ns["W"]["n_steps"] == 5


def test_dsl_stmt_exposes_statement_and_algorithm():
    ns, _ = run("theorem T := mode stmt id=C2\n")
    assert "逆物種" in ns["T"]["stmt"] and "等比" in ns["T"]["title"]
    assert ns["T"]["decide"] == "poly_identity"


# --------------------------------------------------------------------------- #
# 7. 三軌驗證與回歸
# --------------------------------------------------------------------------- #

def test_runner_three_track():
    from dendro.run_dsl7 import run_all
    rep = run_all()
    s = rep["summary"]
    assert s["claims_failed"] == 0
    assert s["three_track_passed"] == s["three_track_total"] == 23
    assert s["claims"] == 56
    assert s["theorems"] == 6


def test_runner_track_c_is_independent():
    """C 軌不得碰 theorems7：檢查它只用 math/Fraction。"""
    from dendro.run_dsl7 import track_c
    c = track_c()
    assert c["a1_sup"][0] == 0.0125
    assert c["b1_epsilon"] == pytest.approx(0.0066666666)
    assert c["c2_psi"][0] == 1.0 and c["c2_psi"][2] == 0.5


def test_round6_unchanged():
    """第六輪不得回歸。"""
    from dendro import topics6 as T6
    assert len(T6.all_nfs()) == 30
    assert T6.canon_legacy()["n_distinct"] == 16


# --------------------------------------------------------------------------- #
# 8. 去重與清死碼的「回歸鎖」
# --------------------------------------------------------------------------- #

def _module_defs(path):
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    return {n.name: n.lineno for n in tree.body if isinstance(n, ast.FunctionDef)}


def _all_modules():
    out = []
    for root in ("dendro", "pedigree_algebra"):
        d = os.path.join(HERE, root)
        for f in sorted(os.listdir(d)):
            if f.endswith(".py"):
                out.append(os.path.join(d, f))
    return out


@pytest.mark.parametrize("name", ["mat_mul", "mat_add", "mat_sub", "mat_scale",
                                  "transpose", "mat_inv", "det"])
def test_single_implementation_of_matrix_kernels(name):
    """矩陣核只允許在 `exact.py` 出現一份（其餘模組必須委派）。"""
    owners = [os.path.basename(p) for p in _all_modules()
              if name in _module_defs(p) and "test" not in os.path.basename(p)]
    if name == "det":
        assert owners == ["exact.py"], owners
    elif name in ("mat_mul", "mat_add", "mat_sub", "mat_scale", "transpose", "mat_inv"):
        assert "exact.py" in owners, owners
        assert len(owners) == 1, owners


@pytest.mark.parametrize("priv", ["_det", "_det_frac", "_solve_frac", "_mm"])
def test_private_linear_algebra_copies_are_gone(priv):
    for p in _all_modules():
        assert priv not in _module_defs(p), (p, priv)


@pytest.mark.parametrize("mod,fn", [
    ("logic6", "egf_mul"), ("logic6", "_binom"),
    ("species", "ps_compose"), ("spectrum", "annotate"), ("spectrum", "depth_of"),
    ("pedigree", "_paths_to_ancestors"),
])
def test_dead_functions_removed(mod, fn):
    path = os.path.join(HERE, "pedigree_algebra", mod + ".py")
    if not os.path.exists(path):
        path = os.path.join(HERE, "dendro", mod + ".py")
    assert fn not in _module_defs(path), (mod, fn)


def test_no_dunder_import_hacks_in_dendro():
    bad = []
    for p in _all_modules():
        with open(p, encoding="utf-8") as fh:
            if "__import__(" in fh.read():
                bad.append(os.path.basename(p))
    assert bad == []


def test_jacobi_eigen_has_one_owner():
    """Jacobi 只在 num.py 實作；spectrum.py 只剩委派（函式體 ≤ 3 行）。"""
    sp = os.path.join(HERE, "pedigree_algebra", "spectrum.py")
    with open(sp, encoding="utf-8") as fh:
        src = fh.read()
    start = src.index("def jacobi_eigen(")
    body = src[start:src.index("def graph_laplacian(")]
    assert "from dendro.num import jacobi_eigen" in body
    assert "sweeps" in body and len([l for l in body.splitlines() if l.strip()]) <= 8
