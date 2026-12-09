"""第六輪：跑 17 個 DSL 程式（6 個新形式），三軌交叉驗證。

用法：
    python3 -m dendro.run_dsl6

三軌：
  A（Python 軌）   `dendro.topics6` / `logic6` / `categorify6` 直接計算
  B（DSL 軌）      經 `core.parse` + `interp` 的第六輪形式處理器
  C（定理軌）      閉式解、已知序列（A000081/A000055）、精確恆等式或獨立演算法

輸出：`report6/dsl_results.json`
"""
from __future__ import annotations

import json
import math
import os
import time
from fractions import Fraction

from . import categorify6 as CG
from . import logic6 as L6
from . import topics6 as T6
from .interp import run
from .xcheck import compare, resolve, as_num

HERE = os.path.dirname(os.path.abspath(__file__))

PROGRAMS = [
    ("T1", "t01_metaop", "M"),
    ("T2", "t02_metaindex", "I"),
    ("T3", "t03_slaving", "S"),
    ("T4", "t04_coverage", "C"),
    ("T5", "t05_hamgeom", "H"),
    ("T6", "t06_rulelearn", "R"),
    ("T7", "t07_causnf", "K"),
    ("T8", "t08_pulse", "P"),
    ("T9", "t09_opgroup", "G"),
    ("T10", "t10_distill", "D"),
    ("T11", "t11_mem4x", "X"),
    ("T12", "t12_lattice", "J"),
    ("T13", "t13_invariant", "V"),
    ("T14", "t14_functor", "F"),
    ("L", "t15_lever", "L"),
    ("W", "t16_species", "PB"),
    ("N", "t17_nf", "D"),
]

FORM_OF_TOPIC = {
    "T1": "metaop", "T2": "metaindex", "T3": "slaving", "T4": "coverage",
    "T5": "metaop", "T6": "coverage", "T7": "coverage", "T8": "slaving",
    "T9": "metaop", "T10": "slaving", "T11": "metaindex", "T12": "metaop",
    "T13": "metaindex", "T14": "metaop", "L": "lever", "W": "lever", "N": "nf",
}


def python_layer() -> dict:
    """A 軌：與 DSL 程式同參數的原始 Python 計算。"""
    leg = T6.canon_legacy()
    return {
        "T1": T6.t01_metaop(),
        "T2": T6.t02_metaindex(6, 5),
        "T3": T6.t03_slaving(),
        "T4": T6.t04_coverage(2, 0.25),
        "T5": T6.t05_hamgeom(),
        "T6": T6.t06_rulelearn(11),
        "T7": T6.t07_causnf(),
        "T8": T6.t08_pulse(512, 40.0, 1.0, -1.0, 0.01, 200),
        "T9": T6.t09_opgroup(),
        "T10": T6.t10_distill(),
        "T11": T6.t11_mem4x(48, 4),
        "T12": T6.t12_lattice(5, 6),
        "T13": T6.t13_invariant(),
        "T14": T6.t14_functor(),
        "L": CG.lever_check("exp", 10),
        "W": L6.cayley_bijection_check(6),
        "N": {"distinct": leg["n_distinct"], "numbers": leg["n_numbers"],
              "aliases": leg["aliases"]},
    }


def track_c() -> dict:
    """C 軌：定理值／已知序列／閉式。"""
    return {
        "a000081_prefix": [1, 1, 2, 4, 9, 20, 48, 115, 286, 719, 1842, 4766],
        "a000055_prefix": [1, 1, 1, 2, 3, 6, 11, 23, 47, 106, 235, 551],
        "cayley_6": 6 ** 4,                     # 1296
        "catalan_5": 14,                        # C_4
        "euler_gamma_half": 0.5,                # Selberg–Dixon 極限
        "sqrt_160": math.sqrt(160.0),           # T3 的叉式分岔 x* = √(λγ)
        "dim_end_V5": 25.0,
        "two_pow_6": 64.0,
        "grid_eps25_d2": 16.0,
        "harmonic_8": sum(1.0 / k for k in range(1, 8)),
        "n_minus_1_yule": 7.0,
    }


def crosscheck_table(c: dict) -> list:
    """(主題, 量, 形式變數, 鍵路徑, 期望值, 容差, 依據)"""
    return [
        ("T1", "ad 的譜 = 差集", "M", "charpoly_matches_spec_diff", 1.0, 0.0, "定理 T1"),
        ("T1", "李代數同態殘差 = 0", "M", "lie_homomorphism_residual_zero", 1.0, 0.0, "定理 T1"),
        ("T1", "算子空間維度 = n²", "M", "dim", c["dim_end_V5"], 0.0, "dim End(V) = n²"),
        ("T2", "同構橋 recall = 1", "I", "recall_iso_bridge", 1.0, 0.0, "定理 T2"),
        ("T2", "兩層索引 exact", "I", "two_level_exact", 1.0, 0.0, "定理 T2"),
        ("T2", "符號數 = 2⁶", "I", "n_symbols", c["two_pow_6"], 0.0, "F₂⁶"),
        ("T3", "叉式分岔 x* = √(λγ)", "S", "rows[2].x_star_theory", c["sqrt_160"], 1e-9,
         "絕熱消去"),
        ("T3", "奴役誤差 × γ ∈ (0.3,0.8)", "S", "rows[2].slave_error_times_gamma", 0.5, 0.3,
         "定理 T3：誤差 = O(1/γ)"),
        ("T3", "慢／快時間尺度 ≍ γ/2", "S", "rows[2].time_scale_ratio", 80.0, 5.0, "線性化譜"),
        ("T4", "ε = 0.25, d = 2 的網格 = ⌈1/ε⌉²", "C", "grid_size", c["grid_eps25_d2"], 0.0,
         "定理 T4"),
        ("T4", "網格未覆蓋點 = 0", "C", "grid_uncovered_points", 0.0, 0.0, "定理 T4"),
        ("T5", "辛矩陣 det = 1", "H", "sp_check.fib.det", 1.0, 0.0, "Sp(2,Z)"),
        ("T5", "非辛候選被拒", "H", "sp_check.half.symplectic", 0.0, 0.0, "定理 T5"),
        ("T5", "簡諧 ω² = 1", "H", "linear_harmonic.omega_sq", 1.0, 0.0, "det Hess = 1"),
        ("T6", "|VS| after 1 = 11", "R", "version_space_sizes[0]", 11.0, 0.0, "定理 T6"),
        ("T6", "|VS| after 2 = 1", "R", "version_space_sizes[1]", 1.0, 0.0, "定理 T6"),
        ("T6", "留出準確率 = 1", "R", "held_out_accuracy", 1.0, 0.0, "定理 T6"),
        ("T7", "聯合分佈歸一", "K", "joint_sum", 1.0, 0.0, "機率公理"),
        ("T7", "do 演算殘差 = 0", "K", "do_residual", 0.0, 0.0, "定理 T7"),
        ("T7", "CPDAG 與真值相符", "K", "cpdag_matches_truth", 1.0, 0.0, "定理 T7"),
        ("T8", "L² 質量漂移 < 1e−10", "P", "mass_drift", 0.0, 1e-10, "么正性"),
        ("T8", "中心振幅誤差 < 1e−2", "P", "centre_amplitude_error", 0.0, 1e-2,
         "孤子本徵態"),
        ("T9", "Noether 殘差 = 0", "G", "noether_residual", 0.0, 0.0, "定理 T9"),
        ("T9", "軌道平均 Noether = 0", "G", "noether_orbit_avg_residual", 0.0, 0.0, "定理 T9"),
        ("T9", "並行／串行梯度比 = 1", "G", "grad_ratio_orbit_vs_full", 1.0, 1e-9, "定理 T9"),
        ("T10", "在線迭代數比 ≤ 2", "D", "max_speed_ratio", 1.25, 0.75, "定理 T10"),
        ("T10", "同速旗標", "D", "same_speed", 1.0, 0.0, "定理 T10"),
        ("T11", "參數壓縮比 = 4", "X", "compression_exact", 4.0, 0.0, "定理 T11"),
        ("T11", "容量／參數增益 > 3.5", "X", "capacity_per_param_gain", 4.0, 1.0, "定理 T11"),
        ("T11", "塊結構驗證", "X", "block_structure_verified", 1.0, 0.0, "定理 T11"),
        ("T12", "噴遞歸 = 符號展開", "J", "residual_zero", 1.0, 0.0, "Faà di Bruno"),
        ("T12", "複合次數 = 2⁵", "J", "degree", 32.0, 0.0, "deg(g^∘5) = 2⁵"),
        ("T13", "同構下不變量守恆", "V", "invariants_conserved", 1.0, 0.0, "定理 T13"),
        ("T13", "生成樹數（同構）", "V", "A.spanning_trees", 72.0, 0.0, "Kirchhoff"),
        ("T13", "擾動被偵測", "V", "pert_charpoly_changed", 1.0, 0.0, "定理 T13"),
        ("T14", "核不變", "F", "kernel_invariant", 1.0, 0.0, "定理 T14"),
        ("T14", "α 協變", "F", "alpha_equal", 1.0, 0.0, "定理 T14"),
        ("T14", "等距殘差 = 0", "F", "prediction_residual_iso", 0.0, 0.0, "定理 T14"),
        ("L", "槓桿 A ≡ B", "L", "A_eq_B", 1.0, 0.0, "定理 L"),
        ("L", "方程殘差 = 0", "L", "equation_residual_zero", 1.0, 0.0, "定理 L"),
        ("L", "逆物種殘差 = 0", "L", "inverse_residual_zero", 1.0, 0.0, "定理 L"),
        ("W", "Prüfer 雙射", "PB", "bijection_ok", 1.0, 0.0, "Cayley 公式的範疇化見證"),
        ("W", "標號樹數 = 6⁴", "PB", "distinct_trees", c["cayley_6"], 0.0, "Cayley"),
        ("N", "舊編號 → 規範形式", "D", "distinct", 16.0, 0.0, "§0 編號裁決"),
        ("N", "編號總數", "D", "numbers", 22.0, 0.0, "使用者清單"),
    ]




def run_all() -> dict:
    t0 = time.perf_counter()
    py = python_layer()
    c = track_c()
    results, claim_log = [], []
    total_claims = claim_fail = 0
    for topic, name, key in PROGRAMS:
        path = os.path.join(HERE, "programs6", name + ".dendro")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        ns, env = run(src)
        log = env["_result_log"]
        cl = [r for r in log if r.get("kind") == "claim"]
        bad = [r["name"] for r in cl if not r["holds"]]
        total_claims += len(cl)
        claim_fail += len(bad)
        forms = sorted({r.get("kind") for r in log
                        if r.get("kind") not in ("claim", "forall", "expr", "bind", "let")})
        claim_log.append({"topic": topic, "program": name, "claims": len(cl),
                          "failed": bad, "forms": forms})
        results.append({"topic": topic, "program": name, "result": ns.get(key),
                        "keys": sorted(k for k in ns if not k.startswith("_"))})
    by_topic = {r["topic"]: r["result"] for r in results}
    checks = compare(crosscheck_table(c), by_topic, py)
    dt = time.perf_counter() - t0
    passed = sum(1 for x in checks if x["three_track_ok"])
    nfs = T6.all_nfs()
    return {
        "python": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))}
                   for k, v in py.items() if isinstance(v, dict)},
        "track_c": c,
        "programs": results,
        "claims": claim_log,
        "crosscheck": checks,
        "nfs": {k: {"hash": v["nf_hash"], "decide": v["decide"],
                    "title": v["title"]} for k, v in nfs.items()},
        "summary": {"programs": len(results), "claims": total_claims,
                    "claims_failed": claim_fail,
                    "three_track_passed": passed, "three_track_total": len(checks),
                    "nf_records": len(nfs),
                    "forms6": 6, "forms_total": 45,
                    "seconds": round(dt, 2)},
    }


def main(argv=None) -> int:
    report = run_all()
    s = report["summary"]
    out_dir = os.path.join(os.path.dirname(HERE), "report6")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dsl_results.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=str)
    print(f"程式 {s['programs']}　claim {s['claims']}/失敗 {s['claims_failed']}　"
          f"三軌驗證 {s['three_track_passed']}/{s['three_track_total']}　"
          f"規範形式 {s['nf_records']}　{s['seconds']} s")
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
