"""第四輪測試：15 個新形式、12+3 個主題、三軌恆等式。

全部以「可驗證的恆等式／定律」為斷言，容差僅用於數值方法（迭代、蒙地卡羅、RK4）。
"""
from __future__ import annotations

import math
import os

import pytest

from dendro import logic3 as L3
from dendro import num as N
from dendro import topics4 as T4
from dendro.core import hol_to_sequent, parse
from dendro.interp import run

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P4 = os.path.join(HERE, "dendro", "programs4")


def _run(name: str):
    with open(os.path.join(P4, name + ".dendro"), encoding="utf-8") as fh:
        return run(fh.read())


# --------------------------------------------------------------------------- #
# 解析器：15 個新形式
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("src,tag", [
    ("orbitgen O := steps 30 eps 0.05", "orbitgen"),
    ("cegar C := bits 4 bad 13", "cegar"),
    ("depend D := term plus n 2 m 1", "depend"),
    ("tensor T := chimax 4 steps 6", "tensor"),
    ("prism P := p 2 n 4 depth 6", "prism"),
    ("spectral H nwalk 40", "spectral"),
    ("milstein M := levels 6 trials 50", "milstein"),
    ("teich X := p 3 prec 4", "teich"),
    ("mirror K := order 10", "mirror"),
    ("floer F := k 1 steps 500", "floer"),
    ("cstar A := blocks [2, 2] incidence [[2, 2]]", "cstar"),
    ("dendroid D := size 3", "dendroid"),
    ("pipeline P := stages 5 ops 40 dep 1", "pipeline"),
    ("dvfs V := vdd 1.0 vth 0.3 alpha 1.3", "dvfs"),
    ("sparsity S := n 128 density 0.25 overhead 1.6", "sparsity"),
])
def test_forms4_parse(src, tag):
    st = parse(src)[0]
    assert st[0] == tag
    assert isinstance(st[1], str) and st[2]


def test_forms4_option_kinds():
    st = parse("cstar A := blocks [2, 2] incidence [[2, 2]]")[0]
    assert st[2]["blocks"][0] == "nums"
    st = parse("depend D := term plus goal A -> B given [A, B]")[0]
    assert st[2]["term"] == ("word", "plus")
    assert st[2]["goal"][0] == "formula"
    assert st[2]["given"][0] == "formulas"


def test_hol_to_sequent_translation():
    st = parse("depend D := goal A -> B given [A]")[0]
    goal = hol_to_sequent(st[2]["goal"][1])
    assert goal == ("imp", ("atom", "A"), ("atom", "B"))
    nt = hol_to_sequent(parse("depend D := goal !A")[0][2]["goal"][1])
    assert nt == ("imp", ("atom", "A"), ("false",))


# --------------------------------------------------------------------------- #
# 形式處理器：每個程式都能跑，且 claim 全過
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", [
    "t01_orbitgen", "t02_cegar", "t03_depend", "t03_sequent", "t04_tensor",
    "t05_prism", "t06_spectral", "t07_milstein", "t08_teich", "t09_mirror",
    "t10_floer", "t11_cstar", "t12_dendroid", "h04_pipeline", "h05_dvfs",
    "h06_sparsity",
])
def test_programs4_claims(name):
    ns, env = _run(name)
    log = env["_result_log"]
    cl = [r for r in log if r.get("kind") == "claim"]
    assert cl, "程式至少有一個 claim"
    assert all(r["holds"] for r in cl), [r["name"] for r in cl if not r["holds"]]


# --------------------------------------------------------------------------- #
# 邏輯核心（L6 語言：模態／μ-演算）
# --------------------------------------------------------------------------- #

LTS = L3.lts(3, [(0, 1, "a"), (1, 2, "a"), (2, 2, "a")])
VAL = {"P": {2}}


def test_modal_box_dia():
    r = L3.modal_check(("dia", "a", ("box", "a", ("atom", "P"))), LTS, VAL, 0)
    assert r["holds"] is True and r["models"] == [0, 1, 2]
    r2 = L3.modal_check(("box", "a", ("atom", "P")), LTS, VAL, 0)
    assert r2["holds"] is False        # 0→1 且 1 ∉ P


def test_mucalc_alternation():
    r = L3.mucalc_check(("mu", "X", ("or", [("atom", "P"),
                                           ("dia", "a", ("var", "X"))])), LTS, VAL, 0)
    assert r["holds"] is True and r["models"] == [0, 1, 2]
    assert r["alternation"] >= 1
    r2 = L3.mucalc_check(("nu", "Z", ("and", [("atom", "P"),
                                              ("box", "a", ("var", "Z"))])),
                         LTS, {"P": {0}}, 0)
    assert r2["holds"] is False and r2["models"] == []   # 不變式不成立


# --------------------------------------------------------------------------- #
# T2 CEGAR：閉環、單調、可證安全
# --------------------------------------------------------------------------- #

def test_cegar_closes_in_n_plus_one():
    r = L3.cegar(4, 13)
    assert r["iterations"] == 5
    assert r["predicates"] == [3, 2, 1, 0]
    assert r["abstract_safe"] and not r["concrete_reachable"]
    assert r["block_sizes"] == [16, 8, 4, 2, 1]
    assert r["nested"] is True


def test_cegar_without_guard_is_unsafe():
    r = L3.cegar(4, 13, guard=False)
    assert r["concrete_reachable"] is True
    assert r["iterations"] == 1


# --------------------------------------------------------------------------- #
# T3 依賴型別 + 相繼式
# --------------------------------------------------------------------------- #

def test_dependent_types_plus():
    r = T4.t03_depend("plus", 2, 1)
    assert r["type"] == "('pi', '_', ('Nat',), ('pi', '_', ('Nat',), ('Nat',)))"
    assert r["normal_form"].count("succ") == 3
    assert "zero" in r["normal_form"]
    assert r["subject_reduction_ok"] is True


def test_normalisation_spectrum_slope_is_three():
    r = T4.t03_depend("plus", 5, 1)
    assert r["iteration_spectrum"] == [3, 6, 9, 12, 15, 18]
    assert abs(r["spectrum_slope"] - 3.0) < 1e-12


def test_identity_type_is_pi():
    from dendro import logic3 as L
    ty = L.infer(("lam", ("type",), ("lam", ("var", 0), ("var", 0))))
    assert ty == ("pi", "_", ("type",), ("pi", "_", ("var", 0), ("var", 1)))


@pytest.mark.parametrize("hyps,goal,holds", [
    ([("and", ("atom", "A"), ("atom", "B"))], ("atom", "A"), True),
    ([("imp", ("atom", "A"), ("atom", "B")), ("atom", "A")], ("atom", "B"), True),
    ([("or", ("atom", "A"), ("atom", "B"))], ("or", ("atom", "B"), ("atom", "A")), True),
    ([], ("or", ("atom", "A"), ("imp", ("atom", "A"), ("false",))), False),
    ([], ("imp", ("imp", ("imp", ("atom", "A"), ("atom", "B")), ("atom", "A")),
          ("atom", "A")), False),
    ([("atom", "A")], ("atom", "B"), False),
])
def test_sequent_soundness(hyps, goal, holds):
    assert L3.prove(hyps, goal)["holds"] is holds


# --------------------------------------------------------------------------- #
# T1 / T4 / T5
# --------------------------------------------------------------------------- #

def test_orbit_rate_equals_spectral_radius():
    r = T4.t01_orbitgen()
    assert abs(r["rate_measured"] - r["spectral_radius"]) < 1e-9
    assert abs(r["spectral_radius"] - (1.2 + math.sqrt(0.12)) / 2) < 1e-12
    assert r["lipschitz_ok"] is True


def test_tensor_truncation_error_is_next_eigenvalue():
    r = T4.t04_tensor()
    w = r["eigs"]
    for i in range(3):
        assert abs(r["trunc_err"][i] - abs(w[i + 1])) < 1e-12
    assert r["one_step_fixed_point_gap"] < 1e-12
    assert r["rel_saturates"] is True


def test_prism_filtration_ladder():
    r = T4.t05_prism(p=2, n=4, depth=6)
    assert r["filtration_dims"][:6] == [16, 8, 4, 2, 1, 1]
    assert r["frobenius_is_ring_hom"] is True
    assert r["FV_eq_VF_eq_p"] is True
    assert r["roots_ok"] is True


# --------------------------------------------------------------------------- #
# T6 / T7 / T8
# --------------------------------------------------------------------------- #

def test_subriemannian_exponents():
    r = T4.t06_spectral(nwalk=30)
    assert abs(r["geo_exponent"] - 0.5) < 1e-9
    assert 3.5 < r["Q_measured"] < 4.5
    assert abs(r["diffusion_exponent"] + 2.0) < 0.2


def test_milstein_orders():
    r = T4.t07_milstein(sizes=(16, 64, 256), trials=60)
    assert 0.3 < r["euler_order"] < 0.7        # 強收斂階 ½
    assert 0.8 < r["milstein_order"] < 1.2     # 強收斂階 1
    assert r["milstein_better"] is True


def test_teichmuller_log_identity():
    r = T4.t08_teich()
    assert r["log_residual"] < 1e-12
    assert r["n_lifts"] == 2                  # p−1 = 2
    assert r["p_adic_log_ok"] and r["p_adic_log_additive"]


# --------------------------------------------------------------------------- #
# T9 / T10 / T11 / T12
# --------------------------------------------------------------------------- #

def test_mirror_period_ode_derived():
    r = T4.t09_mirror(order=10)
    assert r["ode_residual_max"] < 1e-24
    A, B = r["period_ode"]["A"], r["period_ode"]["B"]
    assert A[1] == 0.0 and A[2] == 0.0        # A = Θ²
    assert (B[0], B[1], B[2]) == (1.0, 1.0, 0.25)   # B = (Θ+½)²
    assert r["lambda_series"][:5] == [0, 16, -128, 704, -3072]
    assert r["jacobi_theta_identity"] and r["lambda_is_integral"]
    assert r["fm_is_minus_I"] and r["s_involution"]


def test_floer_homology_of_circle():
    r = T4.t10_floer(k=1)
    assert r["d2_zero"] is True
    assert r["hf_ranks"] == (1, 1)
    assert r["area_residual_max"] < 1e-2


@pytest.mark.parametrize("k,ranks", [(1, (1, 1)), (2, (1, 1)), (3, (1, 1))])
def test_floer_continuation_invariance(k, ranks):
    r = T4.t10_floer(k=k, steps=800)
    assert r["hf_ranks"] == ranks


def test_cstar_k_theory():
    r = T4.t11_cstar()
    assert r["k0_rank"] == 2 and r["k1"] == 0
    assert r["snf_invariants"] == [2]          # coker(ℤ² →ℤ, (2,2)) = ℤ/2
    assert r["snf_selfcheck"] and r["trace_invariance_ok"]


def test_dendroid_grafting_and_catalan():
    r = T4.t12_dendroid(maxsize=3)
    assert r["associativity_ok"] is True
    assert r["catalan"] == [1, 1, 2, 5]
    assert r["fuss3"] == [1, 1, 3, 12]


# --------------------------------------------------------------------------- #
# H4 / H5 / H6
# --------------------------------------------------------------------------- #

def test_pipeline_cycles_formula():
    r = T4.h04_pipeline(k=5, n=40, dep_latency=1)
    assert r["cycles_simulated"] == r["cycles_closed_form"] == 44
    assert abs(r["speedup_at_n"] - 200 / 44) < 1e-12
    r2 = T4.h04_pipeline(k=5, n=40, dep_latency=3)
    assert r2["cycles_simulated"] == 3 * 39 + 5


def test_dvfs_optimum():
    r = T4.h05_dvfs()
    assert r["interior_optimum"] is True
    assert abs(r["v_opt_grid"] - 3 * 0.3 / (3 - 1.3)) < 0.01
    assert r["euler_residual"] < 1e-3
    assert r["energy_saving"] > 0.3


def test_sparsity_roofline():
    r = T4.h06_sparsity()
    assert r["ops_sparse"] * 4 == r["ops_dense"]
    assert r["memory_bound_sparse"] is True
    assert 1.5 < r["speedup_roofline"] < 4.0
    assert r["energy_ratio"] < 1.0


# --------------------------------------------------------------------------- #
# 第四輪總驗收：三軌交叉驗證
# --------------------------------------------------------------------------- #

def test_three_track_report():
    from dendro import run_dsl4
    rep = run_dsl4.run_all(quick=True)
    s = rep["summary"]
    assert s["claims_failed"] == 0
    assert s["three_track_passed"] == s["three_track_total"]
    assert s["programs"] == 16


# --------------------------------------------------------------------------- #
# 函式庫層：三階函數量化與自由範疇的泛性質
# --------------------------------------------------------------------------- #

def test_hol3_function_quantification():
    """對「函數」而非關係量化：每個點都有不動點 / 有不動點的函數存在。"""
    fixpoint = ("all", "x", ("some", "y", ("appl", "f", "x", "y"), 3), 3)
    r = L3.hol3_query("forall", ["f"], 3, "all", fixpoint)
    assert r["holds"] is True and r["checked"] == 27
    has_fix = ("some", "x", ("appl", "f", "x", "x"), 3)
    r2 = L3.hol3_query("exists", ["f"], 3, "perm", has_fix)
    assert r2["holds"] is True          # 恆等置換
    no_fix = ("not", has_fix)
    r3 = L3.hol3_query("forall", ["f"], 2, "perm", no_fix)
    assert r3["holds"] is False         # 有限置換必有固定點（反例存在）


def test_free_category_universal_property():
    """自由範疇上的乘積：菱形圖的 product(1,2) 頂點為 0，泛性質精確成立。"""
    cat = L3.build_category([0, 1, 2, 3], [("f", 0, 1), ("g", 0, 2),
                                          ("h", 1, 3), ("k", 2, 3)])
    r = L3.product_universal(cat, [1, 2])
    assert r["product_exists"] is True
    assert r["product"]["apex"] == 0
    assert r["product"]["projections"] == [["f"], ["g"]]
    # 自由範疇裡沒有對角配對 ⇒ product(3,3) 不存在
    assert L3.product_universal(cat, [3, 3])["product_exists"] is False
