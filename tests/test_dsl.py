"""Tests for the Dendro DSL (12 surface forms) and topics 16-25."""
from __future__ import annotations

import functools
import math

import pytest

from dendro.core import parse, tokenize
from dendro.interp import run, Env, base_env, Species
from dendro import num as N
from dendro import topics16_25 as T
from dendro.run_dsl import PROGRAMS, main as run_programs

PROG = dict(PROGRAMS)


# --------------------------------------------------------------------------- #
# lexer / parser: all twelve surface forms
# --------------------------------------------------------------------------- #


def test_tokenizer_numbers_and_opers():
    toks = [(t.kind, t.val) for t in tokenize("claim x := 1e-9 <= 2.5 * 3")]
    assert ("KW", "claim") in toks and ("NUM", 1e-09) in toks and ("OP", ":=") in toks


@pytest.mark.parametrize("src,head", [
    ("claim a := 1 < 2", "claim"),                       # L1
    ("forall x in [1,2] { x > 0 }", "forall"),           # L2
    ('let q = lfp \\x -> x / 2 from 1 eps 1e-9 max 40', "bind"),   # L3
    ("kernel threads=2 lanes=4 dtype=f32 { 1 + 1 }", "kernel"),    # H1
    ("tree T = {1 | {2 | 3}}", "tree"),                  # D1
    ("tree T = {1|2}\nlet w = walk postorder T as V { V.arity }", "tree"),   # D2
    ("tree T = {1|2}\nlet m = match T { leaf(x) => x ; branch(xs) => 0 }", "tree"),  # D3
    ("species S = X * SEQ(S) order 6", "species"),       # D4
    ("let p = eye(2) |> trace", "let"),                  # D5
    ("let o = orbit x' = x / 2 from 1 steps 4 watch abs(x)", "let"),   # D6
    ("let u = uncertain radius 0.1 around eye(2) { 1 }", "let"),       # D7
    ("let c = consistent(net(2, [[0,1]], [eye(2), eye(2)]))", "let"),  # D8
])
def test_each_surface_form_parses(src, head):
    assert parse(src)[0][0] == head


def test_precedence_and_pipe():
    ast = parse("let z = 1 + 2 * 3 ^ 2")[0]
    assert ast[2] == ("bin", "+", ("num", 1),
                      ("bin", "*", ("num", 2), ("bin", "^", ("num", 3), ("num", 2))))
    ast = parse("let z = eye(2) |> trace |> abs")[0]
    assert ast[2][0] == "pipe"


# --------------------------------------------------------------------------- #
# interpreter semantics of each form
# --------------------------------------------------------------------------- #


def test_claim_and_forall():
    ns, env = run("claim a := abs(2 - 2) < 1e-12\n"
                  "forall x in [1, 2, 3] { x > 0 }\n"
                  "forall x in [1, 0, 3] { x > 0 }")
    assert ns["a"]["holds"] is True
    log = env["_result_log"]
    assert [r["holds"] for r in log if r["kind"] == "forall"] == [True, False]
    assert [r["witness"] for r in log if r["kind"] == "forall"] == [None, 0]


def test_lfp_geometric_and_golden():
    ns, _ = run("let g = lfp \\x -> 0.5 * x + 1 from 0 eps 1e-13 max 200\n"
                "let p = lfp \\x -> (1 + x) ^ 0.5 from 0.5 eps 1e-13 max 200")
    assert abs(ns["g"]["x"] - 2.0) < 1e-10
    assert abs(ns["p"]["x"] - (1 + 5 ** 0.5) / 2) < 1e-9
    assert 0.2 < ns["p"]["contraction"] < 0.4          # 1/(2 phi)
    assert ns["p"]["a_posteriori_bound"] < 1e-9 or ns["p"]["iters"] < 60


def test_tree_walk_and_match():
    src = ("tree T = {1 | {2 | 3}}\n"
           "let sum_l = walk postorder T as V { 1 + sum(V.kids) }\n"
           "let kind = match T { leaf(x) => 0 ; branch(xs) => len(xs) }\n"
           "let lbl = walk preorder T as V { V.arity }")
    ns, _ = run(src)
    assert ns["sum_l"] == 5          # root + 1 + branch + 2 + 3
    assert ns["kind"] == 2
    assert ns["lbl"] == 2            # root arity


def test_species_catalan_motzkin():
    ns, _ = run("species S = X * SEQ(S) order 10\n"
                "species M = 1 + X * M + X * X * M * M order 10\n"
                "species Y = X * SET(Y) order 10")
    assert [int(ns["S"][k]) for k in range(8)] == [0, 1, 1, 2, 5, 14, 42, 132]
    assert [int(ns["M"][k]) for k in range(7)] == [1, 1, 2, 4, 9, 21, 51]
    # Y = X exp(Y)  =>  n! [x^n] Y = n^{n-1}  (Cayley)
    for n in range(1, 7):
        assert abs(float(ns["Y"][n]) * math.factorial(n) - n ** (n - 1)) < 1e-9


def test_orbit_rates():
    ns, _ = run("let o = orbit x' = 0.9 * x from 1 steps 50 watch abs(x)\n"
                "let v = orbit u' = [0.5 * u[0], 1.4 * u[1]] from [1e-3, 1e-3] "
                "steps 30 watch abs(atan(u[1] / u[0]) - pi / 2)")
    assert abs(ns["o"]["rate"] - math.log(0.9)) < 1e-9
    assert abs(ns["v"]["rate"] - math.log(0.5 / 1.4)) < 1e-2


def test_consistent_and_uncertain():
    src = ("let I2 = eye(2)\n"
           "let F = [[1, 0.2], [0, 0.9]]\n"
           "let G = [[1, 0.2], [0.1, 0.9]]\n"
           "let e = [[0, 1], [0, 2], [1, 3], [2, 3]]\n"
           "let ok = consistent(net(4, e, [I2, F, F, I2]))\n"
           "let bad = consistent(net(4, e, [I2, F, G, I2]))\n"
           "let u = uncertain radius 0.1 around [[0, -1], [1, 0]] { 1 }")
    ns, _ = run(src)
    assert ns["ok"]["consistent"] is True and ns["ok"]["max_residual"] < 1e-12
    assert ns["bad"]["max_residual"] > 0.09
    assert ns["u"]["normal"] is True and abs(ns["u"]["rho"] - 1) < 1e-12


def test_kernel_schedules_agree():
    ns, env = run("kernel threads=4 lanes=8 dtype=f32 { dot([1,2,3,4,5], [2,3,4,5,6]) }")
    k = [r for r in env["_result_log"] if r["kind"] == "kernel"][0]
    assert k["agree"] is True
    assert abs(k["naive"]["value"] - 70) < 1e-9
    assert k["naive"]["ops"] == 10 and k["lanes_run"]["ops"] == 10
    assert k["energy_estimate_nJ"] > 0


# --------------------------------------------------------------------------- #
# topics 16-25: the theorems
# --------------------------------------------------------------------------- #


@functools.lru_cache(maxsize=1)
def _topics():
    return T.compute_all(quick=True)


def test_t16_defect_bound():
    d = _topics()["t16"]
    assert d["max_ratio"] <= 1.0 + 1e-12
    assert abs(d["tight_ratio"] - 1.0) < 1e-9
    assert 0.9 < d["loglog_slope"] < 1.1          # first order in eps


def test_t17_encoding_theorems():
    d = _topics()["t17"]
    assert d["err_path_sum"] < 1e-12
    assert d["err_dynamic_path_sum"] < 1e-12
    assert d["err_jacobian"] < 1e-8


def test_t18_typed_ast():
    d = _topics()["t18"]
    assert d["max_iters_over_height"] <= 1.0 + 1e-12
    assert d["cast_mismatches"] == 0
    assert d["detection_rate"] == 1.0
    assert d["caught_by_dynamic_checks"] <= d["ill_typed"]


def test_t19_spectral():
    d = _topics()["t19"]
    assert abs(d["rho_gelfand_k30"] - d["rho_true"]) < 0.03
    assert abs(d["branch_growth"] - d["branch_pred"]) < 0.03
    assert d["jsr_lower"] <= d["jsr_upper"]


def test_t20_robust():
    d = _topics()["t20"]
    assert d["normal_ratio"] <= 1.0
    assert d["nonnormal_ratio"] > 10 * d["normal_ratio"]      # non-normality penalty
    assert abs(d["convergence_slope"] - 1.0) < 0.2            # r* is asymptotically exact
    for row in d["instability_table"]:
        assert row["rel_error"] < 0.05


def test_t21_pedigree():
    d = _topics()["t21"]
    assert d["TDT_vs_A"] < 1e-9
    assert d["T_iters"] <= d["individuals"]
    assert d["nnz_Ainv"] < d["nnz_A"]
    assert d["monoid_assoc_defect"] < 1e-12


def test_t22_species():
    d = _topics()["t22"]
    assert d["catalan"][:8] == [1, 1, 2, 5, 14, 42, 132, 429]
    assert d["plane_trees"][1:8] == [1, 1, 2, 5, 14, 42, 132]
    assert abs(d["rho_from_companion"].real - 0.25) < 1e-12
    assert d["C_relative_error"] < 0.01


def test_t23_branch_size():
    d = _topics()["t23"]
    assert d["sup_rel_dev_from_2n_over_k(k+1)"] < 0.25
    assert abs(d["mean_total_clades"] - d["expected_edges_2n-1"]) < 1e-9
    assert abs(d["tail_exponent"] + 2) < 0.15


def test_t24_limit_tree():
    d = _topics()["t24"]
    assert d["sackin_rel_error"] < 0.04
    surv = d["survival"]
    assert surv[2]["P_alive"] < surv[0]["P_alive"]
    assert abs(d["scaling_table"][-1]["exp(-2x/sigma2)"] -
               math.exp(-2 * d["scaling_table"][-1]["x"] / d["sigma2"])) < 1e-12


def test_t25_orbits():
    d = _topics()["t25"]
    assert d["ld_rate_error"] < 1e-12
    assert d["singularity_invariant_dev"] < 1e-12
    assert d["manifold_error"] < 1e-2
    assert d["lyapunov_error"] < 1e-3
    assert d["arborescences"] == [1, 2, 4, 8, 16]
    assert d["four_gamete_ok"] is True


# --------------------------------------------------------------------------- #
# three-track agreement: DSL programs vs python track
# --------------------------------------------------------------------------- #


@functools.lru_cache(maxsize=1)
def _dsl():
    return run_programs(quick=True)


def test_all_dsl_claims_hold():
    s = _dsl()
    assert s["totals"]["claims"] >= 55
    assert s["totals"]["claims_failed"] == 0
    assert s["totals"]["forall_failed"] == 0


def test_crosscheck_agrees():
    s = _dsl()
    bad = [r for r in s["crosscheck"] if not r["agree"]]
    assert not bad, bad
    assert s["totals"]["crosscheck_agreed"] == s["totals"]["crosscheck"] == 21


def test_every_program_uses_multiple_forms():
    s = _dsl()
    for p in s["programs"]:
        assert p["lines"] > 8
        assert len(p["claims"]) >= 4
