"""第三輪測試：六個新形式、14 個主題、三軌一致性、Python 3.15 語法。"""
from __future__ import annotations

import math
import os

import pytest

from dendro import compat
from dendro import dynsys as S
from dendro import dyngen as G
from dendro import num as N
from dendro import power as P
from dendro import topics_a as A
from dendro import topics_b as B
from dendro.core import parse
from dendro.interp import run


# --------------------------------------------------------------------------- #
# 六個新形式：解析
# --------------------------------------------------------------------------- #

def test_six_new_forms_parse():
    src = """
logic L := forall R/2 size 3 base refl { all x : R(x, x) }
temporal T := steps 10 from [1.0] by (\\s -> [0.5 * s[0]]) check always (\\s -> s[0] >= 0)
energy E cap=1e-6 { let x = 1 }
tile Ti n=64 block=8 model=matmul cache=32768 { }
evolve Ev pop=8 gens=3 seed=1 { fitness = \\t -> -size(t) }
hyper Hy order=2 nodes=4 edges=[[0, 1], [1, 2], [2, 3]] { }
"""
    tags = [st[0] for st in parse(src)]
    assert tags == ["logic", "temporal", "energy", "tile", "evolve", "hyper"]
    assert len(tags) == 6


def test_logic_is_second_order():
    # 全稱量化「關係」（二階物件）並窮舉求值：reflexive 族中每個關係都自反
    ns, _ = run("logic a := forall R/2 size 3 base refl { all x : R(x, x) }")
    assert ns["a"]["holds"] is True and ns["a"]["total"] == 64
    # 存在量化：all 族中存在「某點連到所有點」的關係
    ns, _ = run("logic b := exists R/2 size 3 base all { some x : all y : R(x, y) }")
    assert ns["b"]["holds"] is True and ns["b"]["witness"]["R"]
    # 反例會被回報
    ns, _ = run("logic c := forall R/2 size 3 base all { all x : all y : R(x, y) }")
    assert ns["c"]["holds"] is False and "countermodel" in ns["c"]


def test_logic_rejects_big_universe():
    with pytest.raises(Exception):
        run("logic big := forall R/2 size 6 base all { all x : R(x, x) }")


def test_temporal_operators_and_expansion_law():
    step = r"\s -> [0.5 * s[0]]"
    ns, _ = run(f"temporal a := steps 20 from [1.0] by ({step}) check always (\\s -> s[0] > 0)")
    assert ns["a"]["holds"] is True
    ns, _ = run(f"temporal b := steps 20 from [1.0] by ({step}) check eventually (\\s -> s[0] < 1e-5)")
    assert ns["b"]["holds"] is True and ns["b"]["first_true"] > 10
    ns, _ = run(f"temporal c := steps 5 from [1.0] by ({step}) check until (\\s -> s[0] > 0) then (\\s -> s[0] < 0.05)")
    assert ns["c"]["holds"] is True and ns["c"]["expansion_ok"] is True
    # 有界 always 對步數單調（步數少必然仍成立）
    ns, _ = run(f"temporal d := steps 3 from [1.0] by ({step}) check always (\\s -> s[0] > 0)")
    assert ns["d"]["holds"] is True


def test_energy_budget_and_landauer():
    ns, _ = run("energy e cap=1e-3 freq=2.5e9 volt=0.8 { let x = dot([1,2,3],[4,5,6]) }")
    e = ns["e"]
    assert e["ops"] > 0 and e["energy_j"] > 0
    assert e["cap_ok"] is True
    assert 0 < e["eta"] < 1            # 熱力學效率必在 (0,1)
    ns, _ = run("energy tiny cap=1e-30 { let x = dot([1,2,3],[4,5,6]) }")
    assert ns["tiny"]["cap_ok"] is False
    # 電壓越低，動態能量越小（E ∝ V²）
    lo = P.cmos_energy(1e6, 1e6, vdd=0.5)["e_dyn_j"]
    hi = P.cmos_energy(1e6, 1e6, vdd=1.0)["e_dyn_j"]
    assert lo < hi
    opt = P.dvfs_optimum()
    assert opt["e_at_v_lo"] > opt["e_star"] < opt["e_at_v_hi"]


def test_tile_models():
    mat = P.cache_model(512, 32, "matmul")
    assert mat["traffic_gain"] > 20          # Θ(n³) → Θ(n³/B)
    upd = P.cache_model(1024, 1, "update")
    assert upd["traffic_gain"] > 40          # Θ(n) → Θ(log n)
    assert P.best_block(64)["fits_cache"] is True
    ns, _ = run("tile t n=256 block=16 model=matmul cache=32768 { }")
    assert ns["t"]["traffic_gain"] > 1 and ns["t"]["best_block"] >= 1


def test_evolve_operators():
    ns, _ = run("evolve g pop=10 gens=6 seed=2 { fitness = \\t -> -abs(size(t) - 6) }")
    g = ns["g"]
    assert g["generations"] == 6 and g["population"] == 10
    assert g["best_fitness"] >= g["trajectory"][0] - 1e-12
    assert len(g["diversity_entropy"]) == 6
    # 同種子可重現
    ns2, _ = run("evolve g pop=10 gens=6 seed=2 { fitness = \\t -> -abs(size(t) - 6) }")
    assert ns2["g"]["best_fitness"] == pytest.approx(g["best_fitness"])


def test_hyper_form_spectrum_laws():
    ns, _ = run("hyper h order=3 nodes=6 edges=[[0,1,2],[1,2,3],[2,3,4],[3,4,5]] { }")
    h = ns["h"]
    assert h["zero_eigenvalues"] == h["components"] == 1     # 零特徵值數 = 連通分量數
    assert h["cheeger"]["consistent"] is True                 # λ₂/2 ≤ h ≤ √(2λ₂)
    assert h["spectrum"][0] > 0 and abs(h["spectrum"][-1]) < 1e-9   # 最小特徵值為 0
    assert h["is_hypertree"] is False                          # 3-均勻超邊不是 Berge 超樹


# --------------------------------------------------------------------------- #
# 14 個主題：定理的可檢驗推論
# --------------------------------------------------------------------------- #

def test_t08_orders_and_secant():
    r = A.t08_dynamic_jacobian()
    assert 1.5 < r["order_newton"] < 2.2                   # q-二次
    assert abs(r["order_chord"] - 1.0) < 0.05              # q-線性
    assert abs(r["ratio_chord"] - r["rho_theory"]) < 0.02  # 速率 = ρ(I − B₀⁻¹J*)
    assert r["secant_residual"] < 1e-12                    # Broyden 割線方程
    assert r["energy_saving_chord_vs_newton"] > 0.3


def test_t20_perron_frobenius():
    r = A.t20_coadaptation()
    assert r["abscissa_monotone"] is True
    assert r["perron_bound_holds"] is True
    assert r["rho_merged"] >= max(r["rho_modules"]) - 1e-12


def test_t21_size_law_exact():
    r = A.t21_crossover(trials=80)
    assert r["size_law_exact_fraction"] == 1.0             # 尺寸律必須 100% 成立
    assert 0.0 <= r["crossover_redundancy"] < 1.0          # 交叉確實有冗餘


def test_t22_root_invariance():
    r = A.t22_mutation(trials=200)
    assert r["root_gap"] < 0.05
    assert 0.7 < r["root_preserved_obs"] < 1.0


def test_t25_birth_death_and_shape():
    r = A.t25_phylogeny(reps=200)
    assert r["mean_species_z"] < 3.0                       # e^{(λ−μ)t} 在 MC 誤差內
    assert abs(r["survival_obs"] - r["survival_pred"]) < 0.1
    assert 0.7 < r["sackin_over_2nlogn"] < 1.1             # Sackin ~ 2n ln n


def test_t28_drift_laws():
    r = A.t28_drift(pop=8)
    assert r["martingale_error"] < 1e-12                   # E[p_t] = p_0
    assert r["var_max_error"] < 1e-12                      # 變異數閉式
    assert abs(r["fix_prob"] - 0.5) < 1e-9                 # 中性固定機率
    assert abs(r["gap"] - r["gap_pred"]) < 1e-3            # 譜隙 = 1/(2N)


def test_t31_unfolding_closed_form():
    r = A.t31_unfolding(levels=10)
    assert r["size_gap"] == 0                              # 2^{k+1} − 1 精確
    assert abs(r["rho"] - 2.0) < 1e-9                      # ρ([[1,1],[0,2]]) = 2
    assert r["growth_gap"] < 0.01


def test_t35_counter_identity():
    r = B.t35_incremental(1024)
    assert r["merges"] == r["merges_theory"] == 1023
    assert r["flips"] == r["flips_theory"] == 2047
    assert r["amortized_flips"] <= 2.0
    assert r["energy_gain"] > 20


def test_t39_ucb_regret():
    r = B.t39_mcts(budget=800)
    assert r["regret"] < r["regret_bound"]                  # Auer 上界
    assert r["log_slope"] <= r["slope_bound"]
    assert r["convergence"][-1]["correct"] is True


def test_t41_entropy_monotone():
    r = B.t41_diversity(gens=20, pop=16, reps=8)
    assert r["H0"] > r["H_final"]
    assert r["monotone_fraction"] > 0.8                     # E[H] 不增
    assert r["effective_types_end"] < r["pop"]


def test_t46_ruggedness():
    r = B.t46_landscape()
    assert r["rho1_monotone"] is True
    assert abs(r["rho1_k0"] - r["rho1_k0_exact"]) < 0.06    # 1 − 2/L
    assert r["walk_k0"] >= r["walk_kmax"]                   # 崎嶇景觀漫步更短


def test_t50_price_identity():
    r = B.t50_evolvability()
    assert r["price_residual"] < 1e-12                      # Price 恆等式
    assert 0.0 < r["mu_opt"] <= 1.0
    assert 0.3 < r["mu_opt_over_inv_sqrt_L"] < 2.0          # μ* ~ 1/√L


def test_t51_segment_tree_bound():
    r = B.t51_segment_tree()
    assert r["all_within_bound"] is True
    assert r["worst_case_nodes"] <= 2 * r["height_1024"]
    assert r["energy_gain"] > 20


def test_t68_hypergraph_laws():
    r = B.t68_hypergraph()
    assert r["zero_matches_components"] is True
    assert r["cheeger_ok"] is True
    assert r["weyl_ok"] is True                              # 譜位移 ≤ ‖ΔA‖
    assert r["hypertree_acyclic_ok"] is True
    assert r["bipartite_symmetry_error"] < 1e-9              # 二分圖鄰接譜 ±對稱


# --------------------------------------------------------------------------- #
# 三軌一致性 + 程式碼品質
# --------------------------------------------------------------------------- #

def test_three_track_agreement():
    from dendro.run_dsl3 import run_all
    rep = run_all(quick=True)
    s = rep["summary"]
    assert s["claims_failed"] == 0, [c for c in rep["claims"] if c["failed"]]
    assert s["forall_failed"] == 0
    assert s["crosscheck_passed"] == s["crosscheck_total"], [
        c for c in rep["crosscheck"] if not c["ok"]]


def test_every_round3_program_uses_multiple_forms():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.join(here, "dendro", "programs3")
    files = sorted(f for f in os.listdir(root) if f.endswith(".dendro"))
    assert len(files) == 14
    for f in files:
        with open(os.path.join(root, f), encoding="utf-8") as fh:
            src = fh.read()
        ns, env = run(src)
        kinds = {r.get("kind") for r in env["_result_log"] if r.get("kind")}
        assert len(kinds) >= 2, (f, kinds)
        assert any(k.startswith("out_") for k in ns), f


def test_new_forms_are_registered():
    from dendro.interp import FORM_TAGS
    for tag in ("logic", "temporal", "energy", "tile", "evolve", "hyper"):
        assert tag in FORM_TAGS


# --------------------------------------------------------------------------- #
# Python 3.15 語法（compat 層）
# --------------------------------------------------------------------------- #

def test_compat_sentinel_and_frozendict():
    assert bool(compat.MISSING) is True
    assert compat.MISSING is compat.MISSING
    fd = compat.frozen({"a": 1})
    assert fd["a"] == 1
    with pytest.raises(TypeError):
        fd["b"] = 2                                        # 不可變
    merged = fd | {"b": 2}
    assert merged["b"] == 2 and fd == {"a": 1}


def test_compat_flatten():
    assert compat.flatten([[1, 2], [3], []]) == [1, 2, 3]


def test_python_version_is_latest_stable():
    import sys
    assert sys.version_info >= (3, 13)
    if compat.HAS_315:
        from builtins import frozendict, sentinel      # noqa: F401  (3.15 內建)
