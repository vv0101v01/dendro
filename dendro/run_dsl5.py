"""第五輪：跑 14 個 DSL 程式（6 個新形式），三軌交叉驗證。

用法：
    python3 -m dendro.run_dsl5

三軌：
  A（Python 軌）  dendro.topics5 / logic5 直接計算
  B（DSL 軌）     經 core.parse + interp 的第五輪形式處理器
  C（解析／定理軌） 閉式解、定理值或獨立演算法（例如用 π² 檢查解耦分支）

輸出：report5/dsl_results.json
"""
from __future__ import annotations

import json
import math
import os
import time
from fractions import Fraction

from . import topics5 as T5
from .interp import run
from .xcheck import compare, resolve, as_num

HERE = os.path.dirname(os.path.abspath(__file__))

PROGRAMS = [
    ("T1", "t01_evotree", "EV"),
    ("T2", "t02_mergetree", "JT"),
    ("T3", "t03_dynspec_hyper", "HY"),
    ("T4", "t04_dynspec_graph", "QG"),
    ("T5", "t05_dynspec_molecular", "MO"),
    ("T6", "t06_dynspec_tensor", "TS"),
    ("T7", "t07_mergetree_frag", "FR"),
    ("T8", "t08_dynspec_cluster", "CL"),
    ("T9", "t09_dynspec_dynamic", "DS"),
    ("T10", "t10_cospec", "CS"),
    ("T11", "t11_evotree_genes", "GF"),
    ("T12", "t12_evotree_family", "FM"),
    ("H7", "h07_hwpower", "HP"),
    ("H8", "h08_treespec_logic", "A"),
]

FORM_OF_TOPIC = {"T1": "evotree", "T2": "mergetree", "T3": "dynspec", "T4": "dynspec",
                 "T5": "dynspec", "T6": "dynspec", "T7": "mergetree", "T8": "dynspec",
                 "T9": "dynspec", "T10": "cospec", "T11": "evotree", "T12": "evotree",
                 "H7": "hwpower", "H8": "treespec"}


def python_layer() -> dict:
    """Python 軌：每個主題的原始計算（與 DSL 程式同參數）。"""
    from . import logic5 as L5
    return {
        "T1": T5.t01_evolution(steps=400, dt=0.01),
        "T2": T5.t02_jointree(),
        "T3": T5.t03_hyper(),
        "T4": T5.t04_quantum_graph((1.0, 2.0, 1.5), 20.0),
        "T5": T5.t05_molecular(n=6),
        "T6": T5.t06_tensor(cut=1),
        "T7": T5.t07_fragtree(),
        "T8": T5.t08_spectral_cluster(n_clique=5),
        "T9": T5.t09_dynamic_spectrum(n=7),
        "T10": T5.t10_cospectral(nmax=10, graft=1),
        "T11": T5.t11_genefactors(),
        "T12": T5.t12_family_generations(gens=12),
        "H7": T5.h7_powertree(),
        "H8": L5.subtree_quant(L5.path_tree(6), "forall", "rho", "le", 2.0, minsize=2),
    }


def track_c() -> dict:
    """第三軌：解析值／定理值／獨立演算法。"""
    c_msg = 8 * 0.9 + 25.0
    return {
        "felsenstein": float(Fraction(77, 500)),
        "pi_sq": math.pi ** 2,
        "c_msg": c_msg,
        "arity_star": 1.0 + math.sqrt(1.0 + c_msg / 3.0),
        "trees_on_8": 23.0,          # A000055
        "trees_on_10": 106.0,
        "generic_111": 6.0,          # (1,1,1) 星：一般分支 = π/2 的奇數倍（< 20）
        "assignments": 720.0,        # 6! 個父節點指派
        "two_pow_8": 256.0,
    }


def crosscheck_table(c: dict) -> list[tuple]:
    """(主題, 量, 形式變數, 鍵路徑, 期望值, 容差, 依據)"""
    return [
        ("T1", "Price 恆等式殘差", "EV", "price_residual", 0.0, 1e-12, "定理 1.1"),
        ("T1", "Fisher 比值 → 1", "EV", "fisher_ratio", 1.0, 0.05, "定理 1.2"),
        ("T1", "剪枝 = 全枚舉", "EV", "pruning_residual", 0.0, 0.0, "定理 1.3"),
        ("T1", "Felsenstein 似然 77/500", "EV", "brute_force_val", c["felsenstein"], 1e-12,
         "2 狀態對稱模型的精確分數"),
        ("T2", "Lance–Williams 殘差", "JT", "lw_residual", 0.0, 0.0, "定理 2.1"),
        ("T2", "合併次數 = n−1", "JT", "n_merges", 5.0, 0.0, "樹有 n−1 條內部分支"),
        ("T3", "零特徵值 = 分量數（超樹）", "HY", "cases[0].nullity", 1.0, 0.0, "定理 3.1"),
        ("T3", "零特徵值 = 分量數（兩塊）", "HY", "cases[1].nullity", 2.0, 0.0, "定理 3.1"),
        ("T3", "λ_max(四邊形) = 2", "HY", "cases[2].lambda_max", 2.0, 1e-9, "定理 3.2"),
        ("T3", "λ_max(三角形) = 1.5", "HY", "cases[3].lambda_max", 1.5, 1e-9,
         "三角形正規化 Laplacian 譜"),
        ("T3", "窮舉 4 節點圖的失配數", "HY", "graph_enum.mismatches", 0.0, 0.0, "定理 3.2"),
        ("T4", "第 4 個特徵值 k² = π²（解耦分支）", "QG", "first_energies[3]", c["pi_sq"],
         1e-3, "定理 4.2：k = π 屬解耦分支"),
        ("T4", "有限差分最大相對誤差 < 1%", "QG", "fd_max_rel_err", 0.0, 0.01, "定理 4.3"),
        ("T5", "路徑 P_n 譜 = 2cos(kπ/(n+1))", "MO", "closed_form_gap", 0.0, 1e-12,
         "定理 5.1"),
        ("T5", "遞迴譜分解 = 特徵多項式", "MO", "poly_agree", 1.0, 0.0, "定理 5.2"),
        ("T5", "加鍵後 Laplacian 單調", "MO", "interlacing_after_edge", 1.0, 0.0, "定理 5.3"),
        ("T6", "截斷誤差 = Σσ² (殘差)", "TS", "error_residual", 0.0, 1e-9, "定理 6.1"),
        ("T6", "CP 秩 2 ⇒ 第三奇異值 0", "TS", "sigma[2]", 0.0, 1e-6, "定理 6.3"),
        ("T6", "秩-1 張量所有 TT 秩 = 1", "TS", "rank_one_is_rank_one", 1.0, 0.0, "定理 6.2"),
        ("T7", "DP = 全枚舉", "FR", "score_residual", 0.0, 0.0, "定理 7.1"),
        ("T7", "父節點指派數 = 6!", "FR", "n_assignments", c["assignments"], 0.0, "組合計數"),
        ("T7", "質量平衡", "FR", "mass_balance_ok", 1.0, 0.0, "定理 7.2"),
        ("T8", "Cheeger 不等式", "CL", "cheeger_holds", 1.0, 0.0, "定理 8.1"),
        ("T8", "兩塊大小相等", "CL", "block_sizes[0]", 5.0, 0.0, "5+5 團結構"),
        ("T9", "Cauchy 交錯", "DS", "interlacing_holds", 1.0, 0.0, "定理 9.1"),
        ("T9", "交錯違反量 = 0", "DS", "interlacing_violation", 0.0, 1e-9, "定理 9.1"),
        ("T9", "Laplacian 加邊單調", "DS", "laplacian_monotone", 1.0, 0.0, "定理 9.2"),
        ("T10", "首個共譜對在 n = 8", "CS", "n", 8.0, 0.0, "定理 10.1"),
        ("T10", "8 節點樹總數 = 23", "CS", "counts[6].trees", c["trees_on_8"], 0.0,
         "A000055"),
        ("T10", "共譜 ⇒ 閉走道數相同", "CS", "walks_equal", 1.0, 0.0, "譜的動差"),
        ("T11", "近交係數 F = 1/16", "GF", "F_inbred_8", 0.0625, 0.0, "定理 11.2"),
        ("T11", "親緣遞迴 = 路徑公式", "GF", "path_recursion_residual", 0.0, 0.0, "定理 11.1"),
        ("T11", "育種者方程 R = h²S", "GF", "breeder_residual", 0.0, 1e-12, "定理 11.4"),
        ("T12", "血統比例 = 2^{−g}", "FM", "ancestry_exact_halving", 1.0, 0.0, "定理 12.1"),
        ("T12", "log₂ 斜率 = −1", "FM", "log2_slope", -1.0, 1e-9, "定理 12.2"),
        ("T12", "衰減率 = 1/2", "FM", "decay_rate", 0.5, 0.0, "定理 12.3"),
        ("T12", "第 8 代祖先數 = 2⁸", "FM", "ancestor_counts_unrelated[8]", c["two_pow_8"],
         0.0, "定理 12.4"),
        ("H7", "a* = 1 + sqrt(1 + c_msg/c_x)", "HP", "closed_form_arity", c["arity_star"],
         1e-12, "定理 H7.1"),
        ("H7", "黃金分割 = 閉式", "HP", "golden_residual", 0.0, 1e-6, "定理 H7.1"),
        ("H7", "整數最佳 |a − a*| < 0.5", "HP", "integer_offset", 0.0, 0.5, "定理 H7.2"),
        ("H8", "子樹 ∀ρ≤2 成立", "E", "holds", 1.0, 0.0, "高階樹譜邏輯（子樹量化）"),
    ]




def run_all() -> dict:
    t0 = time.perf_counter()
    py = python_layer()
    c = track_c()
    results, claim_log = [], []
    total_claims = claim_fail = 0
    for topic, name, key in PROGRAMS:
        path = os.path.join(HERE, "programs5", name + ".dendro")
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
    # 兩個衍生量（列表長度／別名鍵）先攤平，再交給共用的三軌比對
    for layer in (by_topic, py):
        for node in layer.values():
            if isinstance(node, dict):
                if "brute_force" in node:
                    node["brute_force_val"] = node["brute_force"]
                if isinstance(node.get("merges"), list):
                    node["n_merges"] = len(node["merges"])
    checks = compare(crosscheck_table(c), by_topic, py)
    dt = time.perf_counter() - t0
    passed = sum(1 for x in checks if x["three_track_ok"])
    return {
        "python": {k: {kk: vv for kk, vv in v.items()
                       if not isinstance(vv, (list, dict))}
                   for k, v in py.items()},
        "track_c": c,
        "programs": results,
        "claims": claim_log,
        "crosscheck": checks,
        "summary": {"programs": len(results), "claims": total_claims,
                    "claims_failed": claim_fail,
                    "three_track_passed": passed, "three_track_total": len(checks),
                    "seconds": round(dt, 2)},
    }


def main(argv=None) -> int:
    report = run_all()
    s = report["summary"]
    out_dir = os.path.join(os.path.dirname(HERE), "report5")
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
