"""第四輪：跑 16 個 DSL 程式（15 個新形式），三軌交叉驗證。

用法：
    python3 -m dendro.run_dsl4 [--quick]

三軌：
  A（Python 軌）  dendro.topics4 直接計算
  B（DSL 軌）     經 core.parse + interp 的形式處理器
  C（解析／獨立軌） 閉式解、定理值，或以**不同演算法**重算（如 Durand–Kerner 求根）

輸出：report4/dsl_results.json
"""
from __future__ import annotations

import json
import math
import os
import time

from . import num as N
from . import topics4 as T4
from .interp import run
from .xcheck import compare, resolve, as_num

HERE = os.path.dirname(os.path.abspath(__file__))

PROGRAMS = [
    ("T1", "t01_orbitgen", "O"),
    ("T2", "t02_cegar", "C"),
    ("T3", "t03_depend", "D"),
    ("T3b", "t03_sequent", "S1"),
    ("T4", "t04_tensor", "T"),
    ("T5", "t05_prism", "P"),
    ("T6", "t06_spectral", "H"),
    ("T7", "t07_milstein", "M"),
    ("T8", "t08_teich", "X"),
    ("T9", "t09_mirror", "K"),
    ("T10", "t10_floer", "F"),
    ("T11", "t11_cstar", "A"),
    ("T12", "t12_dendroid", "D"),
    ("H4", "h04_pipeline", "P"),
    ("H5", "h05_dvfs", "V"),
    ("H6", "h06_sparsity", "S"),
]

FORM_OF_TOPIC = {"T1": "orbitgen", "T2": "cegar", "T3": "depend", "T3b": "depend",
                 "T4": "tensor", "T5": "prism", "T6": "spectral", "T7": "milstein",
                 "T8": "teich", "T9": "mirror", "T10": "floer", "T11": "cstar",
                 "T12": "dendroid", "H4": "pipeline", "H5": "dvfs", "H6": "sparsity"}


def _eig_via_roots():
    """第三軌：以不同演算法（Durand–Kerner 求根）重算 T4 轉移矩陣的特徵值。"""
    roots = N.poly_roots(N.charpoly(T4.T04_T))
    return sorted((abs(z) for z in roots), reverse=True)


def track_c():
    """第三軌的期望值（閉式／定理／獨立演算法）。"""
    w = _eig_via_roots()
    return {
        "lam2": w[1],
        "lam3": w[2],
    }


def crosscheck_table(c: dict) -> list[tuple]:
    """(主題, 量, 形式變數, 鍵路徑, 期望值, 容差, 依據)"""
    return [
        ("T1", "譜半徑 = (1.2+√0.12)/2", "O", "spectral_radius",
         (1.2 + math.sqrt(0.04 + 0.08)) / 2, 1e-9, "2×2 特徵方程閉式"),
        ("T1", "實測收斂率 = ρ(A)", "O", "rate_measured",
         (1.2 + math.sqrt(0.04 + 0.08)) / 2, 1e-6, "定理 1.1（收斂率=譜半徑）"),
        ("T1", "速率殘差", "O", "rate_residual", 0.0, 1e-9, "恆等式"),
        ("T2", "CEGAR 迭代次數 ≤ n+1", "C", "iterations", 5.0, 0.0, "定理 2.1"),
        ("T2", "抽象證明安全", "C", "abstract_safe", 1.0, 0.0, "反例引導精化"),
        ("T2", "具體不可達", "C", "concrete_reachable", 0.0, 0.0, "守衛封鎖入邊"),
        ("T2", "bad 的初始塊大小 2ⁿ", "C", "block_sizes[0]", 16.0, 0.0, "定理 2.2"),
        ("T2", "bad 的最終塊大小", "C", "block_sizes[4]", 1.0, 0.0, "單點塊"),
        ("T3", "歸約步數譜斜率", "D", "spectrum_slope", 3.0, 1e-9, "定理 3.2"),
        ("T3", "主體歸約保持型別", "D", "subject_reduction_ok", 1.0, 0.0, "定理 3.1"),
        ("T4", "截斷誤差 = |λ₂|", "T", "trunc_err[0]", c["lam2"], 1e-12, "定理 4.1"),
        ("T4", "截斷誤差 = |λ₃|", "T", "trunc_err[1]", c["lam3"], 1e-12, "定理 4.1"),
        ("T4", "一步到達 RG 固定點", "T", "one_step_fixed_point_gap", 0.0, 1e-12,
         "定理 4.2"),
        ("T5", "Fil¹ 維度 = 2^{n−1}", "P", "filtration_dims[1]", 8.0, 0.0, "定理 5.1"),
        ("T5", "Fil³ 維度 = 2^{n−3}", "P", "filtration_dims[3]", 2.0, 0.0, "定理 5.1"),
        ("T5", "F∘V = V∘F = p", "P", "FV_eq_VF_eq_p", 1.0, 0.0, "Witt 恆等式"),
        ("T6", "水平測地線指數 1/2", "H", "geo_exponent", 0.5, 1e-9,
         "定理 6.1：L = √(2πz)"),
        ("T6", "擴散指數 = −Q/2", "H", "diffusion_exponent", -2.0, 0.15, "定理 6.2"),
        ("T6", "齊次維數 Q ≈ 4", "H", "Q_measured", 4.0, 0.2, "定理 6.2"),
        ("T7", "Euler 強收斂階 0.5", "M", "euler_order", 0.5, 0.06, "定理 7.1"),
        ("T7", "Milstein 強收斂階 1", "M", "milstein_order", 1.0, 0.06, "定理 7.1"),
        ("T8", "log|q| = −2π Im τ", "X", "log_residual", 0.0, 1e-12, "定理 8.1"),
        ("T8", "Teichmüller 提升數 p−1", "X", "n_lifts", 2.0, 0.0, "定理 8.2"),
        ("T9", "推導出的 PF 算子殘差", "K", "ode_residual_max", 0.0, 1e-24,
         "Gauss–Manin 算子"),
        ("T9", "λ(q) 的 q 係數", "K", "lambda_series[1]", 16.0, 0.0, "θ₂⁴/θ₃⁴"),
        ("T9", "λ(q) 的 q² 係數", "K", "lambda_series[2]", -128.0, 0.0, "θ₂⁴/θ₃⁴"),
        ("T9", "λ(q) 的 q⁴ 係數", "K", "lambda_series[4]", -3072.0, 0.0, "θ₂⁴/θ₃⁴"),
        ("T9", "FM² = −I（(−1)^*）", "K", "fm_is_minus_I", 1.0, 0.0, "HMS 的代數核"),
        ("T10", "HF₀ = 1", "F", "hf_ranks[0]", 1.0, 0.0, "HF ≅ H_*(S¹)"),
        ("T10", "條帶面積 = Δ作用量", "F", "area_residual_max", 0.0, 1e-2,
         "定理 10.2"),
        ("T11", "K₀ 自由秩 = 區塊數", "A", "k0_rank", 2.0, 0.0, "定理 11.1"),
        ("T11", "相對 K₀ 的攪撓 ℤ/2", "A", "snf_invariants[0]", 2.0, 0.0, "定理 11.2"),
        ("T12", "Fuss–Catalan 數 (k=2,n=3)", "D", "catalan[3]", 5.0, 0.0,
         "1/((k−1)n+1)C(kn,n)"),
        ("T12", "嫁接結合律失敗數", "D", "graft_failures", 0.0, 0.0, "定理 12.1"),
        ("H4", "週期 = n+k−1", "P", "cycles_simulated", 44.0, 0.0, "定理 H4.1"),
        ("H4", "加速比 nk/(n+k−1)", "P", "speedup_at_n", 40 * 5 / (40 + 5 - 1), 1e-9,
         "定理 H4.1"),
        ("H5", "V* ≈ 3V_th/(3−α)", "V", "v_opt_grid", 3 * 0.3 / (3 - 1.3), 0.01,
         "歐拉條件（漏電主導）"),
        ("H6", "運算量 = density·ops", "S", "ops_sparse", 512 ** 3 * 0.25, 0.0,
         "結構化稀疏"),
        ("H6", "roofline 增益 = rate·d/bw 上限", "S", "speedup_roofline",
         (512 ** 3 / (2e9 * 1024)) / (3 * 512 * 512 * 8 / 200e9), 1e-3, "定理 H6.1"),
        ("H6", "能量比 < 1", "S", "energy_ratio", 0.4135, 1e-3, "定理 H6.2"),
    ]



def run_all(quick: bool = False) -> dict:
    t0 = time.perf_counter()
    py = T4.compute_all()          # Python 軌必須與 DSL 程式同參數
    c = track_c()
    results, claims = [], []
    total_claims = claim_fail = 0
    for topic, name, formvar in PROGRAMS:
        path = os.path.join(HERE, "programs4", name + ".dendro")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        ns, env = run(src)
        log = env["_result_log"]
        cl = [r for r in log if r.get("kind") == "claim"]
        bad = [r["name"] for r in cl if not r.get("holds")]
        total_claims += len(cl)
        claim_fail += len(bad)
        forms = sorted({r.get("kind") for r in log if r.get("kind") not in
                        ("claim", "forall", "expr", "bind", "let")})
        claims.append({"topic": topic, "program": name, "claims": len(cl),
                       "failed": bad, "forms": forms})
        results.append({"topic": topic, "program": name,
                        "result": ns.get(formvar),
                        "keys": sorted(k for k in ns if not k.startswith("_"))})
    by_topic = {r["topic"]: r["result"] for r in results}
    py_by_topic = {topic: py[FORM_OF_TOPIC[topic]] for topic in by_topic
                   if FORM_OF_TOPIC.get(topic) in py}
    checks = compare(crosscheck_table(c), by_topic, py_by_topic, rel_tol=1e-9)
    dt = time.perf_counter() - t0
    passed = sum(1 for x in checks if x["three_track_ok"])
    return {
        "python": {k: {kk: vv for kk, vv in v.items()
                       if not isinstance(vv, (list, dict))} for k, v in py.items()},
        "track_c": c,
        "programs": results,
        "claims": claims,
        "crosscheck": checks,
        "summary": {"programs": len(results), "claims": total_claims,
                    "claims_failed": claim_fail,
                    "three_track_passed": passed, "three_track_total": len(checks),
                    "seconds": round(dt, 2)},
    }


def main(argv=None) -> int:
    import sys
    quick = "--quick" in (argv or sys.argv)
    report = run_all(quick=quick)
    s = report["summary"]
    out_dir = os.path.join(os.path.dirname(HERE), "report4")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dsl_results.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=str)
    print(f"程式 {s['programs']}　claim {s['claims']}/失敗 {s['claims_failed']}　"
          f"三軌驗證 {s['three_track_passed']}/{s['three_track_total']}　{s['seconds']} s")
    for x in report["crosscheck"]:
        if not x["three_track_ok"]:
            print("  ✗", x["topic"], x["quantity"], "dsl=", x["dsl"],
                  "py=", x["python"], "expected=", x["expected"])
    for p in report["claims"]:
        if p["failed"]:
            print("  ✗ claims", p["topic"], p["failed"])
    return 0 if (s["claims_failed"] == 0 and
                 s["three_track_passed"] == s["three_track_total"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
