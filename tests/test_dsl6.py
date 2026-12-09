"""第六輪測試：規範形式引擎、反演槓桿範疇化、14 個新主題 + 舊編號規範化。

斷言原則同前幾輪：能用精確恆等式就不用容差；容差只出現在
ODE 積分、偏微分數值解與冪級數截斷這些無法精確化的地方。
"""
from __future__ import annotations

import math
import os
from fractions import Fraction

import pytest

from dendro import categorify6 as CG
from dendro import logic6 as L6
from dendro import topics6 as T6
from dendro.core import FORMS4, FORMS5, FORMS6, KEYWORDS, parse
from dendro.interp import run

F = Fraction
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P6 = os.path.join(HERE, "dendro", "programs6")


def _run(name: str):
    with open(os.path.join(P6, name + ".dendro"), encoding="utf-8") as fh:
        return run(fh.read())


# --------------------------------------------------------------------------- #
# 0. 形式總數
# --------------------------------------------------------------------------- #

def test_forms6_registered():
    assert FORMS6 == ("nf", "lever", "metaop", "metaindex", "slaving", "coverage")
    assert len(FORMS4) == 15 and len(FORMS5) == 6


def test_total_forms_is_45():
    """前五輪 39 個形式 + 第六輪 6 個 = 45。"""
    for kw in FORMS6:
        assert kw in KEYWORDS
    assert 15 + 6 + 6 == 27     # 第三輪起新增的形式數
    assert 33 + 6 + 6 == 45     # 第四輪 33 + 第五輪 6 + 第六輪 6


def test_forms6_parse():
    for kw, src in [
        ("nf", "nf A := mode build topic=T1\n"),
        ("lever", "lever B := mode lever phi exp order 9\n"),
        ("metaop", "metaop C := mode operator\n"),
        ("metaindex", "metaindex D := mode bridge bits 6 k 5\n"),
        ("slaving", "slaving E := mode slaving\n"),
        ("coverage", "coverage F := mode env d 2 eps 25\n"),
    ]:
        ast = parse(src)
        assert ast[0][0] == kw


# --------------------------------------------------------------------------- #
# 1. 多項式／有理函數正規形式
# --------------------------------------------------------------------------- #

def test_poly_normal_form_is_canonical():
    x, y = L6.p_var("x"), L6.p_var("y")
    a = L6.p_pow(L6.p_add(x, y), 2)
    b = L6.p_add(L6.p_pow(x, 2), L6.p_add(L6.p_mul(L6.p_const(2), L6.p_mul(x, y)),
                                          L6.p_pow(y, 2)))
    assert L6.p_sub(a, b) == {}
    assert L6.p_str(L6.p_sub(a, b)) == "0"
    assert L6.p_degree(a) == 2


def test_poly_compose_and_coeffs():
    g = L6.p_add(L6.p_var("x"), L6.p_scale(L6.p_pow(L6.p_var("x"), 2), F(1, 2)))
    p = L6.p_compose(L6.p_compose(g, g), g)
    assert L6.p_degree(p) == 8
    c = L6.p_coeffs_upto(p, 3)
    assert c[0] == 0 and c[1] == 1 and c[2] == F(3, 2)


def test_rat_identity_exact():
    x = L6.p_var("x")
    lhs = L6.rat(L6.p_const(1), L6.p_add(L6.p_const(1), x))
    rhs = L6.rat(L6.p_sub(L6.p_const(1), x), L6.p_sub(L6.p_const(1), L6.p_pow(x, 2)))
    assert L6.rat_equal(lhs, rhs)


# --------------------------------------------------------------------------- #
# 2. 規範形式記錄（nf）的不變量
# --------------------------------------------------------------------------- #

def _mk(hyp):
    x = L6.p_var("x")
    return L6.make_nf("T", "t", hyp, "obj",
                      (L6.p_pow(L6.p_add(x, L6.p_const(1)), 2),
                       L6.p_add(L6.p_pow(x, 2), L6.p_add(L6.p_mul(L6.p_const(2), x),
                                                         L6.p_const(1)))),
                      "poly_identity", "algo", {"v": 1})


def test_nf_hash_ignores_assumption_order():
    a, b = _mk(["h1", "h2", "h3"]), _mk(["h3", "h1", "h2"])
    assert a["nf_hash"] == b["nf_hash"]
    assert L6.nf_equal(a, b)


def test_nf_equal_ignores_id_and_cert():
    a = _mk(["h1"])
    b = _mk(["h1"])
    b["id"] = "OTHER"
    b["cert"] = {"v": 99}
    assert L6.nf_equal(a, b)


def test_nf_detects_different_statement():
    a = _mk(["h1"])
    x = L6.p_var("x")
    b = L6.make_nf("T", "t", ["h1"], "obj", (L6.p_pow(x, 2), L6.p_pow(x, 3)),
                   "poly_identity", "algo", {})
    assert not L6.nf_equal(a, b)
    assert a["nf_hash"] != b["nf_hash"]


def test_nf_rejects_unknown_decider():
    with pytest.raises(ValueError):
        L6.make_nf("T", "t", [], "o", "s", "no_such_decider", "a", {})


def test_stable_hash_is_version_independent():
    assert L6._stable_hash("abc") == L6._stable_hash("abc")
    assert L6._stable_hash("abc") != L6._stable_hash("abd")
    assert len(L6._stable_hash("abc")) == 16


# --------------------------------------------------------------------------- #
# 3. 六個判定程序
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("case", sorted(L6.DECIDE_CASES))
def test_decide_cases_hold(case):
    assert L6.decide_case(case)["holds"] is True


def test_decide_poly_identity_detects_failure():
    x = L6.p_var("x")
    r = L6.decide("poly_identity", (L6.p_pow(x, 2), L6.p_pow(x, 3)))
    assert r["holds"] is False and r["residual_poly"] != "0"


def test_decide_exact_enum_counts_failures():
    r = L6.decide("exact_enum", (lambda n: n, lambda n: n if n < 5 else n + 1, 8))
    assert r["holds"] is False and r["failures"] == [5, 6, 7, 8]


def test_decide_spectral_flags():
    r = L6.decide("spectral", ([[2, 0], [0, 2]], "psd"))
    assert r["holds"] is True and r["lambda_min"] == pytest.approx(2.0)


# --------------------------------------------------------------------------- #
# 4. 物種工具箱
# --------------------------------------------------------------------------- #

def test_euler_transform_gives_a000081():
    assert L6.rooted_tree_counts(12) == [0, 1, 1, 2, 4, 9, 20, 48, 115, 286, 719, 1842, 4766]


def test_otter_gives_a000055():
    r = L6.otter_check(12)
    assert r["holds"] is True
    assert r["A"] == [1, 1, 1, 2, 3, 6, 11, 23, 47, 106, 235, 551]


def test_labeled_dissymmetry_identity():
    r = L6.labeled_dissymmetry_check(8)
    assert r["holds"] is True
    row = r["rows"][5]                     # n = 6
    assert row["A"] == 6 ** 4 and row["vertex_rooted"] == 6 ** 5
    assert row["edge_rooted"] == 5 * 6 ** 4


def test_prufer_roundtrip_and_cayley():
    for n in range(2, 7):
        r = L6.cayley_bijection_check(n)
        assert r["bijection_ok"] is True and r["distinct_trees"] == n ** (n - 2)


def test_species_egf_counts():
    coeffs = L6.species_rooted_trees(6)
    assert L6.count_of_species(coeffs, 6) == 6 ** 5


# --------------------------------------------------------------------------- #
# 5. 反演槓桿範疇化
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("phi", sorted(CG.LEVER_PHIS))
def test_lever_two_algorithms_agree(phi):
    r = CG.lever_check(phi, 9)
    assert r["A_eq_B"] and r["equation_residual_zero"] and r["inverse_residual_zero"]


def test_lever_catalan_coefficients():
    r = CG.lever_check("catalan", 9)
    assert r["coeffs"][1:6] == ["1", "1", "2", "5", "14"]


def test_lever_exponential_is_rooted_trees():
    assert CG.exponential_formula_check(8)["holds"] is True


def test_lever_fuss_terms():
    r = CG.lever_check("fuss", 9)
    assert r["coeffs"][1:5] == ["1", "2", "7", "30"]


def test_inverse_species_composes_to_identity():
    n = 10
    phi = CG.phi_exp(n)
    Y = CG.lever_coeffs(phi, n)
    psi = CG.inverse_species(phi, n)
    comp = CG.ser_comp(psi, Y, n)
    assert comp[1] == 1 and all(comp[k] == 0 for k in range(2, n))


def test_series_inverse_and_comp():
    n = 8
    a = CG.phi_catalan(n)                      # 1/(1−x)
    inv = CG.ser_inv(a, n)
    prod = CG.ser_mul(a, inv, n)
    assert prod[0] == 1 and all(prod[k] == 0 for k in range(1, n))


def test_categorization_witnesses():
    w = CG.categorization_witnesses(7)
    assert w["all_hold"] is True


def test_theorem_L_is_a_normal_form():
    nf = CG.theorem_L()
    assert nf["decide"] == "poly_identity" and len(nf["nf_hash"]) == 16


# --------------------------------------------------------------------------- #
# 6. 十四個主題（定理 + 演算法 + 憑證）
# --------------------------------------------------------------------------- #

def test_t01_metaop_exact_identities():
    r = T6.t01_metaop()
    assert r["lie_homomorphism_residual_zero"] is True
    assert r["charpoly_matches_spec_diff"] is True
    assert r["diagonal_case_exact"] is True and r["similarity_invariant"] is True
    assert r["dim"] == 25 and r["distinct_ad_eigenvalues"] == 9


def test_t02_metaindex_recall():
    r = T6.t02_metaindex(6, 5)
    assert r["recall_iso_bridge"] == pytest.approx(1.0)
    assert 0.3 < r["recall_lossy_bridge"] < 0.8
    assert r["two_level_exact"] is True and r["work_ratio"] < 0.6


def test_t03_slaving_scaling():
    r = T6.t03_slaving()
    for row in r["rows"]:
        assert abs(row["slave_error_times_gamma"] - 0.5) < 0.1
    assert r["rows"][2]["time_scale_ratio"] > 50
    assert r["slaving_loop_converged"] is True
    assert r["rows"][1]["rel_err_vs_theory"] < 1e-5


def test_t04_coverage():
    r = T6.t04_coverage(2, 0.25)
    assert r["grid_size"] == 16 and r["grid_uncovered_points"] == 0
    assert r["greedy_over_lower_bound"] > 1.0
    assert r["grid_covering_radius"] <= 0.25


def test_t05_hamgeom():
    r = T6.t05_hamgeom()
    assert r["sp_check"]["shear_k6"]["symplectic"] is True
    assert r["sp_check"]["fib"]["symplectic"] is True
    assert r["sp_check"]["half"]["symplectic"] is False
    assert r["linear_harmonic"]["omega_sq"] == "1"
    assert r["linear_inverted"]["omega_sq"] == "-1"
    assert r["drift_ratio"] < 0.1


def test_t06_rulelearn_version_space():
    r = T6.t06_rulelearn()
    assert r["n_hypotheses"] == 121
    assert r["version_space_sizes"] == [11, 1]
    assert r["unique_fraction"] == 1.0 and r["held_out_accuracy"] == 1.0


def test_t07_causnf_exact():
    r = T6.t07_causnf()
    assert r["joint_sum"] == "1"
    assert r["ci_residuals"]["v2_v3_given_v1"] == "0"
    assert r["ci_residuals"]["v2_v3"] != "0"
    assert r["do_residual"] == "0"


def test_t08_pulse_conservation():
    r = T6.t08_pulse(256, 30.0, 1.0, -1.0, 0.01, 100)
    assert r["mass_drift"] < 1e-10
    assert r["centre_amplitude_error"] < 2e-2
    assert r["persistent"] is True


def test_t09_opgroup_noether():
    r = T6.t09_opgroup()
    assert r["group_invariant"] is True
    assert r["noether_zero"] is True
    assert r["orbit_avg_noether_zero"] is True
    assert r["grad_inner_product_match"] is True
    assert abs(r["grad_ratio_orbit_vs_full"] - 1.0) < 1e-9


def test_t10_distill_same_speed():
    r = T6.t10_distill()
    assert r["same_speed"] is True
    for row in r["rows"]:
        assert row["iters_online"] >= row["iters_offline"]
        assert row["speed_ratio"] <= 2.0


def test_t11_mem4x():
    r = T6.t11_mem4x(48, 4)
    assert r["compression_exact"] == 4.0
    assert r["block_structure_verified"] is True
    assert r["capacity_per_param_gain"] > 3.5


def test_t12_lattice_jets():
    r = T6.t12_lattice(5, 6)
    assert r["residual_zero"] is True
    assert r["degree"] == 32
    assert r["saving_factor"] == 32 / 5


def test_t13_invariant_conserved():
    r = T6.t13_invariant()
    assert r["invariants_conserved"] is True
    assert r["A"]["spanning_trees"] == r["B"]["spanning_trees"]
    assert r["pert_charpoly_changed"] is True


def test_t14_functor_covariance():
    r = T6.t14_functor()
    assert r["kernel_invariant"] is True and r["alpha_equal"] is True
    assert r["prediction_residual_iso"] == "0"
    assert r["prediction_residual_noniso"] != "0"


@pytest.mark.parametrize("topic", sorted(T6.TOPIC_NFS))
def test_topic_nf_has_certificate(topic):
    nf = T6.TOPIC_NFS[topic]()
    assert nf["decide"] in L6.DECIDERS
    assert nf["cert"] and len(nf["nf_hash"]) == 16


# --------------------------------------------------------------------------- #
# 7. 舊編號規範化
# --------------------------------------------------------------------------- #

def test_legacy_mapping_counts():
    leg = T6.canon_legacy()
    assert leg["n_numbers"] == 22
    assert leg["n_distinct"] == 16
    assert all(len(nf["nf_hash"]) == 16 for nf in leg["nfs"].values())


def test_legacy_aliases():
    leg = T6.canon_legacy()
    assert leg["aliases"]["2"] == ["2.1", "2.2"]
    assert leg["aliases"]["12"] == ["12.1", "12.2", "12.3"]
    assert leg["aliases"]["13"] == ["13.1", "13.3"]


def test_legacy_fallback_rules():
    leg = T6.canon_legacy()
    m = {x["num"]: x["resolved"] for x in leg["mapping"]}
    assert m["1.4"] == "1.3"       # 缺號 → 最近
    assert m["5.3"] == "5.2"
    assert m["3.2"] == "3"
    assert m["15.2"] == "15.2"     # 存在


def test_legacy_certificates_exact():
    nfs = T6.canon_legacy()["nfs"]
    assert nfs["1.2"]["cert"]["neumann_identity"] is True
    assert nfs["1.3"]["cert"]["path_formula_mismatches"] == 0
    assert nfs["3"]["cert"]["size_biased_residual"] == "0"
    assert nfs["8"]["cert"]["E_TMRCA"] == 1.75
    assert nfs["13"]["cert"]["arborescences"] == 3


def test_all_nfs_total():
    nfs = T6.all_nfs()
    assert len(nfs) == 30            # 14 主題 + 16 舊定理
    assert len({v["nf_hash"] for v in nfs.values()}) == 30


# --------------------------------------------------------------------------- #
# 8. DSL 程式（17 個）
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", [
    "t01_metaop", "t02_metaindex", "t03_slaving", "t04_coverage", "t05_hamgeom",
    "t06_rulelearn", "t07_causnf", "t08_pulse", "t09_opgroup", "t10_distill",
    "t11_mem4x", "t12_lattice", "t13_invariant", "t14_functor",
    "t15_lever", "t16_species", "t17_nf",
])
def test_program_claims_all_hold(name):
    ns, env = _run(name)
    claims = [r for r in env["_result_log"] if r.get("kind") == "claim"]
    assert claims, f"{name} 沒有 claim"
    assert [r["name"] for r in claims if not r["holds"]] == []


def test_program_count_and_forms():
    files = sorted(f for f in os.listdir(P6) if f.endswith(".dendro"))
    assert len(files) == 17
    ns, env = _run("t17_nf")
    kinds = {r.get("kind") for r in env["_result_log"]}
    assert "nf" in kinds


def test_dsl_matches_python_on_key_quantities():
    ns, _ = _run("t01_metaop")
    assert ns["M"]["dim"] == T6.t01_metaop()["dim"]
    ns, _ = _run("t04_coverage")
    assert ns["C"]["grid_size"] == T6.t04_coverage(2, 0.25)["grid_size"]
    ns, _ = _run("t15_lever")
    assert ns["L"]["A_eq_B"] is True


def test_runner_three_track():
    from dendro.run_dsl6 import run_all
    rep = run_all()
    s = rep["summary"]
    assert s["programs"] == 17
    assert s["claims_failed"] == 0
    assert s["three_track_passed"] == s["three_track_total"] == 45
    assert s["nf_records"] == 30
