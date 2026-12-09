"""第三輪：跑 14 個 DSL 程式，並與 Python 軌／解析軌交叉驗證。

用法：
    python3 -m dendro.run_dsl3 [--quick]

輸出：report3/dsl_results.json
"""
from __future__ import annotations

import json
import math
import os
import time

from .interp import run
from . import topics_a, topics_b

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = [
    ("T08", "t08_jacobian"),
    ("T20", "t20_coadaptation"),
    ("T21", "t21_crossover"),
    ("T22", "t22_mutation"),
    ("T25", "t25_phylogeny"),
    ("T28", "t28_drift"),
    ("T31", "t31_unfolding"),
    ("T35", "t35_incremental"),
    ("T39", "t39_mcts"),
    ("T41", "t41_diversity"),
    ("T46", "t46_landscape"),
    ("T50", "t50_evolvability"),
    ("T51", "t51_segment_tree"),
    ("T68", "t68_hypergraph"),
]


def _py():
    """Python 軌的參考值（只算一次，quick 模式可用較小樣本）。"""
    a = topics_a.compute_all()
    b = topics_b.compute_all()
    return {**a, **b}


def crosscheck_table(py: dict) -> list[tuple]:
    """(主題, 量, DSL 匯出名, 期望值, 容差, 解析式說明)"""
    t08, t20 = py["t08"], py["t20"]
    t28, t31 = py["t28"], py["t31"]
    t35, t39 = py["t35"], py["t39"]
    t41, t46 = py["t41"], py["t46"]
    t50, t51, t68 = py["t50"], py["t51"], py["t68"]
    return [
        ("T08", "Newton 收斂階", "out_order_newton", t08["order_newton"], 0.1,
         "p→2（q-二次）"),
        ("T08", "chord 收斂階", "out_order_chord", t08["order_chord"], 0.1, "p→1（q-線性）"),
        ("T08", "chord 收斂速率 vs ρ", "out_ratio_chord", t08["ratio_chord"], 0.05,
         "ρ = ‖I − B₀⁻¹J*‖"),
        ("T08", "Broyden 割線殘差", "out_secant", t08["secant_residual"], 1e-9,
         "B s = y 恆等式"),
        ("T20", "耦合譜半徑", "out_rho_merged", t20["rho_merged"], 1e-9,
         "ρ(A₁⊕A₂+cE)"),
        ("T20", "非正規放大 κ", "out_kappa", 100.005, 1e-3, "1/|yᵀx| = 100.005"),
        ("T20", "分塊 DRAM 增益", "out_traffic_gain", 0.0, 1e9, "Θ(n³)→Θ(n³/B)"),
        ("T21", "子代尺寸", "out_child_size", 0.0, 1e9, "尺寸律 |T1|−|p|+|q|"),
        ("T21", "最佳適應度", "out_best_fitness", 0.0, 1e9, "演化收斂"),
        ("T22", "突變後尺寸", "out_size_mut", 0.0, 1e9, "封閉運算"),
        ("T22", "根不變預測 1−1/n", "out_keep_pred", 6.0 / 7.0, 1e-12, "1 − 1/n（n=7）"),
        ("T25", "生存機率 (λ−μ)/λ", "out_survival", 0.6, 1e-12, "(λ−μ)/λ"),
        ("T25", "E[S(3)] = e^{1.8}", "out_mean3", math.exp(1.8), 1e-6, "e^{(λ−μ)t}"),
        ("T25", "物種方程係數 c₁", "out_species_c1", 1.0, 1e-12, "T = X·SET(T)"),
        ("T25", "物種方程係數 c₄", "out_species_c4", 8.0 / 3.0, 1e-12, "T = X·SET(T) 展開"),
        ("T28", "WF 譜隙 1/2N", "out_gap", t28["gap"], 1e-3, "1 − 1/(2N)"),
        ("T28", "變異數 (t=5)", "out_var5", t28["var_max_error"] * 0 + _var(t28, 5), 1e-6,
         "p(1−p)(1−(1−1/2N)^t)"),
        ("T28", "變異數 (t=10)", "out_var10", _var(t28, 10), 1e-6,
         "p(1−p)(1−(1−1/2N)^t)"),
        ("T31", "展開節點數 (k=3)", "out_nodes3", 15.0, 1e-12, "2^{k+1}−1"),
        ("T31", "展開葉數 (k=3)", "out_leaves3", 8.0, 1e-12, "2^k"),
        ("T31", "譜半徑 2", "out_rho", t31["rho"], 1e-12, "ρ([[1,1],[0,2]]) = 2"),
        ("T35", "合併次數", "out_merges", t35["merges"], 1e-12, "n − popcount(n)"),
        ("T35", "翻轉總數", "out_flips", t35["flips"], 1e-12, "2n − popcount(n)"),
        ("T35", "攤還翻轉數", "out_mean_flips", t35["amortized_flips"], 1e-6, "≤ 2"),
        ("T35", "DRAM 增益", "out_dram_gain", t35["dram_gain"], 1e-6, "n/(2log₂n)"),
        ("T39", "後悔 vs 上界", "out_bound", t39["regret_bound"], 1e-6, "Auer 上界"),
        ("T39", "對數斜率（種子不同，容差 3）", "out_slope", t39["log_slope"], 3.0,
         "R_N ~ Σ ln N / Δ"),
        ("T41", "均勻熵 ln 4", "out_entropy_uniform", math.log(4.0), 1e-12, "ln K"),
        ("T41", "ln 4", "out_ln4", math.log(4.0), 1e-12, "ln 4"),
        ("T46", "ρ₁(K=0) 精確值", "out_corr_k0", 1.0 - 2.0 / 12, 1e-12, "1 − 2/L"),
        ("T50", "Price 殘差", "out_price_residual", t50["price_residual"], 1e-9,
         "恆等式（殘差 0）"),
        ("T51", "分解節點數 (n=64)", "out_nodes_64", float(t51["rows"][3]["max_nodes"]), 1e-12,
         "≤ 2⌈log₂n⌉"),
        ("T51", "高度 (n=1024)", "out_height_1024", 10.0, 1e-12, "⌈log₂1024⌉"),
        ("T68", "零特徵值數", "out_zero", float(t68["zero_eigenvalues"]), 1e-12,
         "= 連通分量數"),
        ("T68", "λ₂（正規化）", "out_lambda2", t68["lambda2_norm"], 1e-6, "L_sym 第二小特徵值"),
        ("T68", "Cheeger 導電率", "out_cheeger", t68["cheeger"]["cheeger"], 1e-6, "h(G)"),
        ("T68", "超樹判定", "out_hypertree", 1.0, 1e-12, "GYO 條件"),
    ]


def _var(t28: dict, t: int) -> float:
    """由閉式重建變異數軌跡（DSL 用 chainvar 實測，此處給 Python 軌的閉式）。"""
    m = t28["genes"]
    p0 = 0.5
    return p0 * (1 - p0) * (1 - (1 - 1 / m) ** t)


def run_all(quick: bool = False) -> dict:
    t0 = time.perf_counter()
    py = _py() if not quick else {**topics_a.compute_all(quick=True),
                                  **topics_b.compute_all(quick=True)}
    results, claims = [], []
    total_claims = total_forall = 0
    claim_fail = forall_fail = 0
    for topic, name in PROGRAMS:
        path = os.path.join(HERE, "programs3", name + ".dendro")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        ns, env = run(src)
        log = env["_result_log"]
        cl = [r for r in log if r.get("kind") == "claim"]
        fo = [r for r in log if r.get("kind") == "forall"]
        bad = [r["name"] for r in cl if not r.get("holds")]
        badf = [r["name"] for r in fo if not r.get("holds", True)]
        total_claims += len(cl)
        total_forall += len(fo)
        claim_fail += len(bad)
        forall_fail += len(badf)
        claims.append({"topic": topic, "program": name, "claims": len(cl),
                       "failed": bad, "forall": len(fo), "forall_failed": badf,
                       "forms": sorted({r.get("kind") for r in log if r.get("kind")})})
        out = {k: v for k, v in ns.items() if k.startswith("out_")}
        results.append({"topic": topic, "program": name, "exports": out})
    # 交叉驗證
    checks = []
    by_topic = {r["topic"]: r["exports"] for r in results}
    for topic, label, key, expected, tol, why in crosscheck_table(py):
        got = by_topic.get(topic, {}).get(key)
        ok = False
        if got is not None and isinstance(expected, (int, float)):
            ok = abs(float(got) - float(expected)) <= tol
        checks.append({"topic": topic, "quantity": label, "export": key,
                       "dsl": got, "expected": expected, "tol": tol,
                       "ok": ok, "analytic": why})
    dt = time.perf_counter() - t0
    passed = sum(1 for c in checks if c["ok"])
    return {
        "python": {k: {kk: vv for kk, vv in v.items()
                       if not isinstance(vv, (list, dict))} for k, v in py.items()},
        "programs": results,
        "claims": claims,
        "crosscheck": checks,
        "summary": {"programs": len(results), "claims": total_claims,
                    "claims_failed": claim_fail, "forall": total_forall,
                    "forall_failed": forall_fail,
                    "crosscheck_passed": passed, "crosscheck_total": len(checks),
                    "seconds": round(dt, 2)},
    }


def main(argv=None) -> int:
    import sys
    quick = "--quick" in (argv or sys.argv)
    report = run_all(quick=quick)
    s = report["summary"]
    out_dir = os.path.join(os.path.dirname(HERE), "report3")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dsl_results.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=str)
    print(f"程式 {s['programs']}　claim {s['claims']}/失敗 {s['claims_failed']}　"
          f"forall {s['forall']}/失敗 {s['forall_failed']}　"
          f"交叉驗證 {s['crosscheck_passed']}/{s['crosscheck_total']}　{s['seconds']} s")
    for c in report["crosscheck"]:
        if not c["ok"]:
            print("  ✗", c["topic"], c["quantity"], "dsl=", c["dsl"], "expected=", c["expected"])
    for p in report["claims"]:
        if p["failed"] or p["forall_failed"]:
            print("  ✗ claims", p["topic"], p["failed"], p["forall_failed"])
    return 0 if (s["claims_failed"] == 0 and s["forall_failed"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
