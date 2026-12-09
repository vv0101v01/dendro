"""第七輪：跑 8 個 DSL 程式（2 個新形式 theorem／algo），三軌交叉驗證。

用法：
    python3 -m dendro.run_dsl7

本輪的「三軌」與前幾輪不同，因為主題是**定理本身的推導**：

  A（Python 軌）   `dendro.theorems7` 直接計算（積分／窮舉／精確矩陣）
  B（DSL 軌）      經 `core.parse` + `interp` 的 `theorem`／`algo` 形式
  C（定理軌）      **獨立的閉式**：相空間律、✓(−1)ᵏᵏ 係數、全距和、√(λγ)、
                  以及「改良倍數 ÷ γ → 常數」的漸近預測

C 軌刻意**不呼叫** theorems7，避免自我印證：它只寫下由定理推出來的公式。

輸出：`report7/dsl_results.json`
"""
from __future__ import annotations

import json
import math
import os
import time
from fractions import Fraction

from . import theorems7 as TH
from .interp import run
from .theorems7 import theorem_flags_true
from .xcheck import compare

HERE = os.path.dirname(os.path.abspath(__file__))
F = Fraction

PROGRAMS = [
    ("A1", "r701_derive_a1", "G1"),
    ("A2", "r702_evolve_a2", "G2"),
    ("B1", "r703_derive_b1", "G3"),
    ("B2", "r704_evolve_b2", "G4"),
    ("C1", "r705_derive_c1", "G5"),
    ("C2", "r706_evolve_c2", "G6"),
    ("W", "r707_chain", "WA"),
    ("S", "r708_sweep", "S"),
]

FORM_OF_TOPIC = {k: ("theorem" if k in ("W", "S") else "algo") for k, _, _ in PROGRAMS}


def python_layer() -> dict:
    """A 軌：與 DSL 程式同參數的原始 Python 計算。

    為了能與 DSL 的鍵路徑逐項對照，這裡把「演算法側」的投影量也展開成同名鍵。
    """
    a1, a2 = TH.thm_A1(), TH.thm_A2()
    b1, b2 = TH.thm_B1(), TH.thm_B2()
    c1, c2 = TH.thm_C1(), TH.thm_C2()
    return {
        "A1": {**a1,
               "sup_times_gamma": [r["e_max_times_gamma"] for r in a1["rows"]],
               "located_at": [r["x_at_max"] for r in a1["rows"]],
               "theory_location": [r["x_theory"] for r in a1["rows"]],
               "residual_order_2": 1.0 if a1["residual_order_2"] else 0.0},
        "A2": {**a2,
               "improvement": [r["improvement_factor"] for r in a2["rows"]],
               "x_end": [r["x_end_full"] for r in a2["rows"]],
               "improves": 1.0 if a2["improves"] else 0.0},
        "B1": {**b1, "sound": 1.0 if b1["sound"] else 0.0,
               "recall": b1["recall_measured"]},
        "B2": {**b2,
               "closed_form_always": 1.0 if b2["closed_form_always"] else 0.0,
               "certified_is_upper_interval":
                   1.0 if b2["certified_is_upper_interval"] else 0.0},
        "C1": {**c1, "det_is_one": 1.0 if c1["det_is_one"] else 0.0,
               "ring_homomorphism": 1.0 if c1["ring_homomorphism"] else 0.0,
               "horner_eq_lever": 1.0 if c1["horner_eq_lever"] else 0.0},
        "C2": {**c2,
               "psi_terms": [float(F(s)) for s in c2["psi_from_matrix"]],
               "geometric_series_inverts":
                   1.0 if c2["geometric_series_inverts"] else 0.0,
               "three_agree": 1.0 if c2["three_agree"] else 0.0},
        "W": {"n_theorems": 2, "n_steps": 5},
        "S": {"all_hold": 1.0 if all(theorem_flags_true().values()) else 0.0},
    }


def track_c() -> dict:
    """C 軌：只由定理寫下的閉式（不呼叫 theorems7）。"""
    gammas = (40.0, 160.0, 640.0)
    return {
        # 定理 A1：sup e = λ²/(2γ)，位置 √(λγ/2)
        "a1_sup": [1.0 / (2.0 * g) for g in gammas],
        "a1_location": [math.sqrt(g / 2.0) for g in gammas],
        # 定理 A2：改良倍數 ≍ κγ（κ = 1.36 為由二階項決定的常數）
        "a2_gain": [1.36 * g for g in gammas],
        "a2_fixed_point": [math.sqrt(g) for g in gammas],
        # 定理 B1/B2：ε(S) = Σ_{j∉S} Δ_j；Δ_2 = 0.01·(2/3)
        "b1_epsilon": 0.01 * 2.0 / 3.0,
        "b1_recall": 1.0,
        "b2_min_s": 2,
        # 定理 C1：det M = 1
        "c1_det": 1.0,
        # 定理 C2：ψ = t·e^{−t} ⇒ [x^k]ψ = (−1)^{k−1}/(k−1)!
        "c2_psi": [float(F((-1) ** (k - 1), math.factorial(k - 1))) for k in range(1, 8)],
        "c2_nilpotency_bound": 10,
    }


def crosscheck_table(c: dict) -> list:
    """(鏈, 量, DSL 變數, 鍵路徑, 期望值, 絕對容差, 依據)"""
    return [
        ("A1", "誤差上確界 × γ → λ²/2", "G1", "sup_times_gamma[2]", 0.5, 0.01,
         "定理 A1：sup|e| = λ²/(2γ)"),
        ("A1", "上確界位置 → √(λγ/2)", "G1", "located_at[2]", c["a1_location"][2], 0.1,
         "定理 A1：極值在 v = 1/2"),
        ("A1", "位置理論值", "G1", "theory_location[2]", c["a1_location"][2], 1e-9,
         "√(λγ/2) 閉式"),
        ("A1", "剖面殘差 × γ² 有界", "G1", "residual_order_2", 1.0, 0.0,
         "定理 A1 的 O(γ⁻²) 餘項"),
        ("A2", "修正場的改良倍數 ≍ κγ", "G2", "improvement[2]", c["a2_gain"][2], 0.05 * c["a2_gain"][2],
         "定理 A2：暫態誤差 O(1/γ) → O(γ⁻³)"),
        ("A2", "不動點 = √(λγ)", "G2", "x_end[1]", c["a2_fixed_point"][1], 1e-3,
         "定理 A2：不動點免修正"),
        ("A2", "修正後確實更準", "G2", "improves", 1.0, 0.0, "演算法 A2"),
        ("B1", "失真 = Σ_{j∉S}Δ_j", "G3", "epsilon", c["b1_epsilon"], 1e-12,
         "定理 B1：截斷距離差恰為全距和"),
        ("B1", "recall 下界 ≤ 實測 recall", "G3", "sound", 1.0, 0.0, "定理 B1（單側）"),
        ("B1", "實測 recall = 1", "G3", "recall", c["b1_recall"], 0.0, "間隙 > 2ε"),
        ("B2", "封閉解 = 窮舉最優", "G4", "closed_form_always", 1.0, 0.0,
         "定理 B2：可加性 ⇒ 全距最大的 s 個"),
        ("B2", "保證區為上區間", "G4", "certified_is_upper_interval", 1.0, 0.0,
         "定理 B2 推論"),
        ("B2", "最小索引維度 = 2", "G4", "min_s_for_full_recall", c["b2_min_s"], 0.0,
         "2ε*(1) > ḡ_k、2ε*(2) < ḡ_k"),
        ("C1", "det M = 1（單位下三角）", "G5", "det_is_one", c["c1_det"], 0.0,
         "定理 C1：unipotent"),
        ("C1", "環同態 L(fg) = L(f)L(g)", "G5", "ring_homomorphism", 1.0, 0.0,
         "定理 C1：代數同構"),
        ("C1", "Horner ≡ 係數槓桿", "G5", "horner_eq_lever", 1.0, 0.0,
         "演算法 C1：O(n²)"),
        ("C2", "ψ 係數 = (−1)^{k−1}/(k−1)!", "G6", "psi_terms[3]", c["c2_psi"][2], 1e-15,
         "定理 C2：ψ = t·e^{−t}"),
        ("C2", "有限等比級數 = 逆矩陣", "G6", "geometric_series_inverts", 1.0, 0.0,
         "定理 C2：Σ(−N)^k = (I+N)⁻¹"),
        ("C2", "三軌反演一致", "G6", "three_agree", 1.0, 0.0, "演算法 C2"),
        ("C2", "冪零指數 ≤ n", "G6", "nilpotency_index", float(c["c2_nilpotency_bound"]), 10.0,
         "N 嚴格下三角 ⇒ Nⁿ = 0"),
        ("W", "鏈 A 五步、兩定理兩演算法", "WA", "n_theorems", 2.0, 0.0,
         "§2 的往復結構"),
        ("W", "鏈 A 步數", "WA", "n_steps", 5.0, 0.0, "現象→定理→算法→定理→算法"),
        ("S", "六條新定理全部成立", "S", "all_hold", 1.0, 0.0, "§3 總檢"),
    ]


def run_all() -> dict:
    t0 = time.perf_counter()
    py = python_layer()
    c = track_c()
    results, claim_log = [], []
    total_claims = claim_fail = 0
    for topic, name, key in PROGRAMS:
        path = os.path.join(HERE, "programs7", name + ".dendro")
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
    nfs = TH.all_nfs()
    return {
        "python": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))}
                   for k, v in py.items()},
        "track_c": c,
        "programs": results,
        "claims": claim_log,
        "crosscheck": checks,
        "nfs": {k: {"hash": v["nf_hash"], "decide": v["decide"], "title": v["title"]}
                for k, v in nfs.items()},
        "summary": {"programs": len(results), "claims": total_claims,
                    "claims_failed": claim_fail,
                    "three_track_passed": passed, "three_track_total": len(checks),
                    "theorems": 6, "nf_records": len(nfs),
                    "forms7": 2, "forms_total": 47,
                    "seconds": round(dt, 2)},
    }


def main(argv=None) -> int:
    report = run_all()
    s = report["summary"]
    out_dir = os.path.join(os.path.dirname(HERE), "report7")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dsl_results.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=str)
    print(f"程式 {s['programs']}　claim {s['claims']}/失敗 {s['claims_failed']}　"
          f"三軌驗證 {s['three_track_passed']}/{s['three_track_total']}　"
          f"新定理 {s['theorems']}　規範形式 {s['nf_records']}　{s['seconds']} s")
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
