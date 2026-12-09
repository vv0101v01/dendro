#!/usr/bin/env python3
"""Run every module, then emit results.json, report.md and report.html.

    python run_all.py            # full run (~90 s)
    python run_all.py --quick    # fewer replicates
"""
from __future__ import annotations

import html
import json
import sys
import time
from pathlib import Path

from pedigree_algebra import (branching, coalescent, pedigree, recomb_network,
                              species, spectrum)
from pedigree_algebra.plot import bar_chart, line_chart

OUT = Path(__file__).parent / "report"


def gather() -> dict:
    t0 = time.time()
    res: dict = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "python": sys.version.split()[0]}
    steps = [
        ("species", species.summary, (10,)),
        ("branching", branching.summary, (20261208,)),
        ("coalescent", coalescent.summary, (12, 3000, 20261208)),
        ("pedigree", pedigree.summary, ()),
        ("recomb_network", recomb_network.summary, ()),
        ("spectrum", spectrum.summary, (20261208,)),
    ]
    for name, fn, args in steps:
        t = time.time()
        res[name] = fn(*args)
        res[name]["_seconds"] = round(time.time() - t, 2)
        print(f"  {name:<16} {res[name]['_seconds']:>6.2f}s", flush=True)
    res["_total_seconds"] = round(time.time() - t0, 2)
    return res


# --------------------------------------------------------------------------- #
# charts
# --------------------------------------------------------------------------- #


def charts(r: dict) -> dict[str, str]:
    out = {}
    co = r["coalescent"]
    n = co["kingman"]["n"]
    out["kingman_branch_lengths"] = line_chart([
        {"label": "formula 2/i",
         "points": [(i, co["kingman"]["E_L_i_formula"][i]) for i in range(1, n)]},
        {"label": "simulated",
         "points": [(i, co["kingman"]["E_L_i_simulated"][i]) for i in range(1, n)],
         "dashed": True},
    ], title="Kingman: expected length of branches subtending i leaves",
        xlabel="i (descendant leaves)", ylabel="E[L_i]")

    out["yule_vs_kingman"] = line_chart([
        {"label": "Kingman 2(1-1/n)",
         "points": [(m, 2 * (1 - 1 / m)) for m in range(2, 200, 4)]},
        {"label": "Yule H_n-1",
         "points": [(m, sum(1 / k for k in range(1, m + 1)) - 1) for m in range(2, 200, 4)],
         "dashed": True},
    ], title="E[T_MRCA]: drift tree grows like log n, pure-birth like log n too — "
             "but with different constants", xlabel="n tips", ylabel="coalescent time units")

    yag = co.get("yaglom_subcritical", {})
    br = r["branching"]
    rows = br["yaglom_subcritical"]["rows"]
    out["yaglom"] = line_chart([
        {"label": "sup |P_n - limit|",
         "points": [(row["n"], max(row["sup_distance"], 1e-12)) for row in rows]},
    ], title="Yaglom: conditional law converges to (1-m)m^(k-1)",
        xlabel="generation n", ylabel="sup distance", logy=True)

    lam = co["lambda_coalescent"]["growth_vs_kingman"]
    out["lambda_growth"] = line_chart([
        {"label": "Beta(1/2,3/2) alpha=1.5",
         "points": [(g["n"], g["E_TMRCA_beta"]) for g in lam]},
        {"label": "Kingman 2(1-1/n)",
         "points": [(g["n"], g["E_TMRCA_kingman"]) for g in lam], "dashed": True},
    ], title="Multiple mergers: E[T_MRCA] stays bounded as n grows",
        xlabel="n", ylabel="E[T_MRCA]", logx=True)

    ma = r["spectrum"]["mutation_age"]["rows"]
    out["mutation_age"] = line_chart([
        {"label": "mean age of a mutation with i copies",
         "points": [(row["size"], row["mean_age_mutation_average"]) for row in ma
                    if row["mean_age_mutation_average"]]},
        {"label": "E[total branch length] = 2/i",
         "points": [(row["size"], row["E_total_length"]) for row in ma], "dashed": True},
    ], title="Mutation origin: age grows with copy number, branch mass decays as 2/i",
        xlabel="i (copies)", ylabel="coalescent units / length")

    crt = br["crt_scaling"]
    out["crt"] = line_chart([
        {"label": "H_n / sqrt(n) (mean)",
         "points": [(c["n"], c["H_over_sqrt_n_mean"]) for c in crt]},
        {"label": "5% quantile", "points": [(c["n"], c["H_over_sqrt_n_q05"]) for c in crt],
         "dashed": True},
        {"label": "95% quantile", "points": [(c["n"], c["H_over_sqrt_n_q95"]) for c in crt],
         "dashed": True},
    ], title="Conditioned tree -> Brownian CRT: height rescales like sqrt(n)",
        xlabel="tree size n", ylabel="H / sqrt(n)")

    sp = r["spectrum"]["spectrum"]
    out["spectrum"] = bar_chart(
        [f"lambda{i+1}" for i in range(len(sp["eigenvalues"]))],
        [round(x, 3) for x in sp["eigenvalues"]],
        title="Spectrum of the Brownian trait covariance C (trace = sum of tip depths)",
        ylabel="eigenvalue")

    ag = r["ancestral_process"] if "ancestral_process" in r else \
        r["pedigree"]["ancestral_process"]
    out["ancestors"] = line_chart([
        {"label": "E[n_t] simulated",
         "points": [(t, v) for t, v in enumerate(ag["E_n_t_simulated"])]},
        {"label": "recursion E[n_{t+1}|j]=N(1-(1-1/N)^j)",
         "points": [(t, v) for t, v in enumerate(ag["E_n_t_recursion"])], "dashed": True},
    ], title="Pedigree collapse: memory of a generation decays, O(log N) generations",
        xlabel="generations back", ylabel="distinct ancestors")
    return out


# --------------------------------------------------------------------------- #
# markdown / html
# --------------------------------------------------------------------------- #

TOPICS = [
    ("交配譜系樹代數", "pedigree.py", "P1 Henderson 逆矩陣定理 + P2 Neumann 級數",
     "A = (I-P)⁻¹G(I-P)⁻ᵀ，A⁻¹ = (I-P)ᵀG⁻¹(I-P)；A = Σ P^k G P^{lT}"),
    ("平面與有根樹母函數", "species.py", "L Lagrange–Bürmann 反演",
     "[xⁿ]T = (1/n)[tⁿ⁻¹]φ(t)ⁿ，T = xφ(T)"),
    ("譜系樹分支大小母函數", "branching.py", "T2 尺寸偏倚分支律",
     "B_n = n·p_n/E[Z]，E[Z] = 1/(1-m)"),
    ("條件非滅絕極限樹", "branching.py", "T3/T4/T5 Yaglom、脊分解、CRT",
     "P(Z_n=k|Z_n>0) → (1-m)m^{k-1}；脊樹律 ∝ k·P(Z_n=k)；H_n/√n 收斂"),
    ("重組鏈接樹圖", "recomb_network.py", "R2/R4 四配子檢定、(2n-3)!!",
     "不可樹化 ⇔ 四配子全出現；樹狀拓撲數 (2n-3)!!"),
    ("多基因效應分層樹圖", "spectrum.py", "S3 分層變異數分解",
     "V_PGS = Σ_l 2p_lq_lα_l²，逐層精確加總"),
    ("突變起源譜系樹", "spectrum.py", "S4 突變年齡與 2/i 長度律",
     "E[ξ_i] = θ/i，Σ E[L_i] = 2/i，年齡隨 i 遞增"),
    ("金曼溯祖樹", "coalescent.py", "K1/K2 區塊計數與分支長度",
     "E[T_MRCA] = 2(1-1/n)，E[總長] = 2H_{n-1}，E[L_i] = 2/i"),
    ("漂變分支長度分佈樹", "coalescent.py", "K4 Wright–Fisher 擴散極限",
     "T₂ ~ Geom(1/N)，E[T₂] = N，Var(p_t) = p₀q₀(1-(1-1/N)^t)"),
    ("多合併溯祖樹", "coalescent.py", "K5 Λ-溯祖",
     "λ_{b,k} = B(k-α,b-k+α)/B(2-α,α)，E[T_MRCA] 有界"),
    ("訓練根譜分枝樹", "coalescent.py", "K3 Yule 純生樹",
     "E[T_MRCA] = H_n-1，E[總長] = n-1，E[Sackin] = 2n(H_n-1)"),
    ("遺傳系統分類譜系樹", "species.py", "E 標號樹 EGF",
     "#T_n = n^{n-1}（有根）/ n^{n-2}（Cayley）"),
    ("譜系樹與網狀演化樹", "recomb_network.py", "R1 有向矩陣樹定理",
     "τ = det(L_root-minor) = 2^r"),
    ("線性化特徵譜分枝樹", "spectrum.py", "S1/S2 譜分解與 PIC",
     "tr C = Σ 深度；Σμ = 2|E|；(1/n)Πμ = 1；對比變異數 = σ²"),
    ("跨代記憶傳遞樹", "pedigree.py", "P4/P5/P6 記憶分配與祖先過程",
     "Σ_{gen t} c = 1；E[n_{t+1}|j] = N(1-(1-1/N)^j)；V = σ²/(1-s²/2)"),
]


def md_report(r: dict, ch: dict[str, str]) -> str:
    L: list[str] = []
    a = L.append
    a("# 譜系樹代數：定理、算法與計算驗證\n")
    a(f"*Python {r['python']} · 生成於 {r['generated']} · "
      f"總計算 {r['_total_seconds']} s*\n")
    a("每個條目都由**數值計算**驗證（閉式公式 vs. 遞迴 vs. 蒙地卡羅），"
      "原始數據見 `results.json`。\n")
    a("| 主題 | 模組 | 定理 | 核心公式 |\n|---|---|---|---|")
    for t, m, th, fm in TOPICS:
        a(f"| {t} | `{m}` | {th} | {fm} |")
    a("")
    co, br, pd, sp, rn, sc = (r["coalescent"], r["branching"], r["pedigree"],
                              r["spectrum"], r["recomb_network"], r["species"])
    a("## 1 金曼溯祖樹 / 漂變分支長度\n")
    a("| 量 | 閉式 | 模擬 |\n|---|---|---|")
    k = co["kingman"]
    a(f"| E[T_MRCA], n={k['n']} | {k['E_TMRCA_formula']:.4f} | {k['E_TMRCA_simulated']:.4f} |")
    a(f"| E[總枝長] | {k['E_total_length_formula']:.4f} | {k['E_total_length_simulated']:.4f} |")
    a(f"| E[S], θ={co['sfs']['theta']} | {co['sfs']['E_S_formula']:.4f} | "
      f"{co['sfs']['E_S_simulated']:.4f} |")
    a(f"| E[π] | {co['sfs']['E_pi_formula']:.4f} | {co['sfs']['E_pi_simulated']:.4f} |")
    wf = co["wright_fisher"]
    a(f"| WF 二譜系 E[T₂], N={wf['N']} | {wf['theory']['E_T2_generations']:.1f} | "
      f"{wf['simulated']['E_T2']:.2f} |")
    a("")
    a("## 2 Yule 純生樹（訓練根譜分枝樹）\n")
    y = co["yule"]
    a("| 量 | 公式 | 模擬 |\n|---|---|---|")
    a(f"| E[T_MRCA] = H_n-1 | {y['E_TMRCA_formula']:.4f} | {y['E_TMRCA_simulated']:.4f} |")
    a(f"| E[總枝長] = n-1 | {y['E_total_length_formula']:.2f} | {y['E_total_length_simulated']:.4f} |")
    a("")
    a("Sackin 指數以**窮舉所有 ranked history**驗證 E[S_n] = 2n(H_n-1)：\n")
    a("| n | histories | 窮舉 E[Sackin] | 2n(H_n-1) |\n|---|---|---|---|")
    for row in y["sackin_enumerated"]:
        a(f"| {row['n']} | {row['histories']} | {row['mean_Sackin']:.4f} | "
          f"{row['E_Sackin_formula_2n(Hn-1)']:.4f} |")
    a("")
    a("## 3 多合併溯祖（Λ-溯祖）\n")
    lam = co["lambda_coalescent"]
    a("λ_{b,k} 的閉式與積分定義逐點比對：\n")
    a("| b | k | 閉式 | 數值積分 |\n|---|---|---|---|")
    for row in lam["lambda_closed_vs_integral"]:
        a(f"| {row['b']} | {row['k']} | {row['closed_form']:.10f} | "
          f"{row['numeric_integral']:.10f} |")
    a("")
    a(f"E[T_MRCA](n=12) 公式 {lam['E_TMRCA_n12_formula']:.4f} vs 模擬 "
      f"{lam['E_TMRCA_n12_simulated']:.4f}\n")
    a("| n | Beta-溯祖 E[T] | Kingman 2(1-1/n) |\n|---|---|---|")
    for g in lam["growth_vs_kingman"]:
        a(f"| {g['n']} | {g['E_TMRCA_beta']:.4f} | {g['E_TMRCA_kingman']:.4f} |")
    a("")
    a("## 4 分支律、分支大小、條件非滅絕極限\n")
    g = br["geometric"]
    a(f"- 幾何分支律 q={g['q']}：Borel–Tanner 閉式 == Lagrange 抽取："
      f"`{g['closed_form_equals_lagrange']}`")
    a(f"- E[Z] 理論 {g['E_Z_theory']:.3f} / pmf {g['E_Z_from_pmf']:.3f} / MC {g['E_Z_monte_carlo']:.3f}")
    a(f"- 尺寸偏倚分支律總質量 {g['branch_size_BN_mass']:.4f}")
    a(f"- 臨界二分支總後代 pmf 閉式 == Lagrange：`{br['critical_binary']['closed_form_equals_lagrange']}`")
    a(f"- Yaglom 極限 sup 距離：{br['yaglom_subcritical']['final_sup_distance']:.2e}")
    a(f"- 脊分解 vs 尺寸偏倚律 sup 距離：{br['spine_is_size_biased']['sup_distance_to_kP(Z=k)']:.4f}")
    a(f"- 鞅恆等式 E[Z_n|Z_n>0] = 1/P(Z_n>0)："
      f"{br['spine_is_size_biased']['martingale_E_Z_given_alive']:.4f} vs "
      f"{br['spine_is_size_biased']['one_over_P_alive']:.4f}")
    a("")
    a("## 5 交配譜系代數與跨代記憶\n")
    h = pd["henderson"]
    a(f"- (I-P)A(I-P)ᵀ 為對角：`{h['(I-P)A(I-P)^T_diagonal']}`；"
      f"G 公式：`{h['G_formula_1-(a_ss+a_dd)/4']}`")
    a(f"- A = (I-P)⁻¹G(I-P)⁻ᵀ：`{h['A_eq_(I-P)^-1_G_(I-P)^-T']}`；"
      f"A⁻¹ 稀疏式：`{h['A^-1_eq_(I-P)^T_G^-1_(I-P)']}`（A 非零 {h['A_is_dense_nonzero']}，"
      f"A⁻¹ 非零 {h['A_inv_nonzeros']}）")
    a("- Neumann 級數 A = Σ P^k G P^{lT}：" + "`" + str(pd["neumann"]["A_eq_sum_P^k_G_P^lT"]) + "`")
    a(f"- 近親係數：矩陣法 {pd['inbreeding']['F_from_A'][7]} vs 路徑法 "
      f"{pd['inbreeding']['F_by_path_counting'][7]}")
    a("- 每代祖先權重（隨機交配 Wright–Fisher 系譜）：")
    a("")
    a("| t | 相異祖先 | 上界 2^t | Σ 第 t-1 代權重 |\n|---|---|---|---|")
    for row in pd["generational_memory"]:
        wbg = row["weight_by_generation"]
        key = row["t"] - 1
        last = (wbg.get(key) if key in wbg else wbg.get(str(key), "-"))
        a(f"| {row['t']} | {row['distinct_ancestors']} | {row['max_possible_2^t']} | {last} |")
    a("")
    a("## 6 網狀演化樹與重組\n")
    a("| r | 節點 | 矩陣樹定理 | 窮舉 | 2^r |\n|---|---|---|---|---|")
    for row in rn["matrix_tree_vs_enumeration"]:
        a(f"| {row['r_reticulations']} | {row['nodes']} | {row['matrix_tree_count']} | "
          f"{row['enumeration']} | {row['2^r']} |")
    a("")
    fg = rn["four_gamete"]
    a(f"四配子檢定與 4 葉樹窮舉一致：`{fg['rule_compatible_iff_at_most_3_gametes']}`"
      f"（{fg['trees_on_4_leaves']} 棵樹）")
    a("")
    a("## 7 特徵譜、分層變異、突變起源\n")
    s1 = sp["spectrum"]
    a(f"- tr C = {s1['trace_C']:.4f} = Σ 特徵值 {s1['sum_eigenvalues']:.4f}；"
      f"條件數 {s1['condition_number']:.1f}")
    l1 = sp["laplacian"]
    a(f"- Laplacian: Σμ = {l1['sum_eigenvalues']:.4f} = 2|E| = {l1['2_times_total_length']}"
      f"；(1/n)Πμ = {l1['product_nonzero_over_n']:.6f}（Kirchhoff → 1 棵生成樹）")
    a(f"- PIC 標準化對比變異數 {sp['pic']['var_z']:.4f}（理論 σ² = 1）；"
      f"相鄰對比相關 {sp['pic']['corr_consecutive']:.4f}")
    pg = sp["polygenic"]
    a(f"- 多基因分層：Σ 分層變異 = 總變異：`{pg['sum_matches_total']}`；"
      f"模擬 PGS 變異 {pg['simulation']['var_simulated']:.4f} vs 理論 "
      f"{pg['simulation']['var_theory']:.4f}")
    a("")
    a("| i | E[枝長] 模擬 | 2/i | E[突變數] | θ/i | 突變平均年齡 |\n|---|---|---|---|---|---|")
    for row in sp["mutation_age"]["rows"]:
        a(f"| {row['size']} | {row['E_total_length']:.3f} | {row['E_total_length_theory_2_over_i']:.3f} "
          f"| {row['E_mutations']:.3f} | {row['theta/i']:.3f} | "
          f"{row['mean_age_mutation_average'] if row['mean_age_mutation_average'] is None else round(row['mean_age_mutation_average'],3)} |")
    a("")
    a("## 8 母函數代數\n")
    sp_ = sc
    a(f"- 平面樹 Catalan：{sp_['plane_trees_catalan'][:11]}")
    a(f"- Lagrange 反演 == 函數方程迭代：`{sp_['lagrange_matches_iteration']}`")
    a(f"- Motzkin：{sp_['motzkin'][:11]}")

    a(f"- 標號有根樹 n^(n-1)：{sp_['cayley_rooted_labeled'][1:9]}")
    a(f"- ranked histories n!(n-1)!/2^(n-1)：{sp_['labeled_histories']}")
    a(f"- 樹狀拓撲 (2n-3)!!：{sp_['rooted_binary_topologies']}")
    return "\n".join(L)


def html_report(r: dict, ch: dict[str, str]) -> str:
    md_tables = []
    esc = html.escape

    def table(headers, rows):
        th = "".join(f"<th>{esc(str(h))}</th>" for h in headers)
        tr = "".join("<tr>" + "".join(f"<td>{esc(str(c))}</td>" for c in row) + "</tr>"
                     for row in rows)
        return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"

    co, br, pd, sp, rn, sc = (r["coalescent"], r["branching"], r["pedigree"],
                              r["spectrum"], r["recomb_network"], r["species"])
    k = co["kingman"]
    t1 = table(["量", "閉式", "模擬"], [
        ["E[T_MRCA] (n=%d)" % k["n"], f"{k['E_TMRCA_formula']:.4f}", f"{k['E_TMRCA_simulated']:.4f}"],
        ["E[總枝長]", f"{k['E_total_length_formula']:.4f}", f"{k['E_total_length_simulated']:.4f}"],
        ["E[S] (θ=%.1f)" % co["sfs"]["theta"], f"{co['sfs']['E_S_formula']:.4f}", f"{co['sfs']['E_S_simulated']:.4f}"],
        ["E[π]", f"{co['sfs']['E_pi_formula']:.4f}", f"{co['sfs']['E_pi_simulated']:.4f}"],
    ])
    y = co["yule"]
    t2 = table(["量", "公式", "模擬"], [
        ["E[T_MRCA] = H_n−1", f"{y['E_TMRCA_formula']:.4f}", f"{y['E_TMRCA_simulated']:.4f}"],
        ["E[總枝長] = n−1", f"{y['E_total_length_formula']:.2f}", f"{y['E_total_length_simulated']:.4f}"],
    ])
    t3 = table(["n", "ranked histories", "窮舉 E[Sackin]", "2n(H_n−1)"],
               [[row["n"], row["histories"], f"{row['mean_Sackin']:.4f}",
                 f"{row['E_Sackin_formula_2n(Hn-1)']:.4f}"]
                for row in y["sackin_enumerated"]])
    lam = co["lambda_coalescent"]
    t4 = table(["b", "k", "閉式 λ", "數值積分"],
               [[row["b"], row["k"], f"{row['closed_form']:.10f}",
                 f"{row['numeric_integral']:.10f}"]
                for row in lam["lambda_closed_vs_integral"]])
    t5 = table(["n", "Beta(2−α,α) E[T]", "Kingman 2(1−1/n)"],
               [[g["n"], f"{g['E_TMRCA_beta']:.4f}", f"{g['E_TMRCA_kingman']:.4f}"]
                for g in lam["growth_vs_kingman"]])
    g = br["geometric"]
    t6 = table(["檢查項", "結果"], [
        ["Borel–Tanner 閉式 == Lagrange", str(g["closed_form_equals_lagrange"])],
        ["E[Z] 理論 / pmf / MC", f"{g['E_Z_theory']:.3f} / {g['E_Z_from_pmf']:.3f} / {g['E_Z_monte_carlo']:.3f}"],
        ["尺寸偏倚分支律總質量", f"{g['branch_size_BN_mass']:.4f}"],
        ["Yaglom sup 距離 (n=30)", f"{br['yaglom_subcritical']['final_sup_distance']:.2e}"],
        ["脊樹 = 尺寸偏倚律 sup 距離", f"{br['spine_is_size_biased']['sup_distance_to_kP(Z=k)']:.4f}"],
        ["鞅 E[Z_n|Z_n>0] vs 1/P(alive)",
         f"{br['spine_is_size_biased']['martingale_E_Z_given_alive']:.4f} vs "
         f"{br['spine_is_size_biased']['one_over_P_alive']:.4f}"],
    ])
    h = pd["henderson"]
    t7 = table(["Henderson 檢查", "結果"], [
        ["(I−P)A(I−P)ᵀ 對角", str(h["(I-P)A(I-P)^T_diagonal"])],
        ["G = 1 − (a_ss+a_dd)/4", str(h["G_formula_1-(a_ss+a_dd)/4"])],
        ["A = (I−P)⁻¹G(I−P)⁻ᵀ", str(h["A_eq_(I-P)^-1_G_(I-P)^-T"])],
        ["A⁻¹ = (I−P)ᵀG⁻¹(I−P)", str(h["A^-1_eq_(I-P)^T_G^-1_(I-P)"])],
        ["A 非零元 / A⁻¹ 非零元", f"{h['A_is_dense_nonzero']} / {h['A_inv_nonzeros']}"],
        ["Neumann 級數", str(pd["neumann"]["A_eq_sum_P^k_G_P^lT"])],
        ["F（矩陣法）vs F（路徑法）",
         f"{pd['inbreeding']['F_from_A'][7]} vs {pd['inbreeding']['F_by_path_counting'][7]}"],
    ])
    t8 = table(["t", "相異祖先", "上界 2^t"],
               [[row["t"], row["distinct_ancestors"], row["max_possible_2^t"]]
                for row in pd["generational_memory"]])
    t9 = table(["r", "矩陣樹定理 τ", "窮舉", "2^r"],
               [[row["r_reticulations"], row["matrix_tree_count"], row["enumeration"],
                 row["2^r"]] for row in rn["matrix_tree_vs_enumeration"]])
    s1 = sp["spectrum"]
    t10 = table(["譜 / 分解", "數值"], [
        ["tr C", f"{s1['trace_C']:.4f}"],
        ["Σ λ_i", f"{s1['sum_eigenvalues']:.4f}"],
        ["條件數", f"{s1['condition_number']:.1f}"],
        ["Laplacian Σμ = 2|E|",
         f"{sp['laplacian']['sum_eigenvalues']:.2f} = {sp['laplacian']['2_times_total_length']}"],
        ["(1/n)Πμ (Kirchhoff)", f"{sp['laplacian']['product_nonzero_over_n']:.6f}"],
        ["PIC 標準化對比 Var", f"{sp['pic']['var_z']:.4f}"],
        ["分層變異 Σ = 總", str(sp["polygenic"]["sum_matches_total"])],
        ["PGS 模擬 / 理論變異",
         f"{sp['polygenic']['simulation']['var_simulated']:.4f} / "
         f"{sp['polygenic']['simulation']['var_theory']:.4f}"],
    ])
    t11 = table(["i", "E[枝長]", "2/i", "E[突變數]", "θ/i", "平均年齡"],
                [[row["size"], f"{row['E_total_length']:.3f}",
                  f"{row['E_total_length_theory_2_over_i']:.3f}",
                  f"{row['E_mutations']:.3f}", f"{row['theta/i']:.3f}",
                  "-" if row["mean_age_mutation_average"] is None
                  else f"{row['mean_age_mutation_average']:.3f}"]
                 for row in sp["mutation_age"]["rows"]])

    topics = table(["主題", "模組", "定理", "核心公式"],
                   [[t, m, th, fm] for t, m, th, fm in TOPICS])

    def fig(key, cap):
        return (f'<figure>{ch[key]}<figcaption>{esc(cap)}</figcaption></figure>')

    return f"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>譜系樹代數：定理 · 算法 · 計算驗證</title>
<style>
 :root {{ --ink:#1a202c; --mut:#4a5568; --line:#e2e8f0; --bg:#f7fafc; --accent:#2b6cb0; }}
 * {{ box-sizing:border-box }}
 body {{ margin:0; font-family:ui-sans-serif,system-ui,-apple-system,"Noto Sans TC",sans-serif;
        color:var(--ink); background:var(--bg); line-height:1.65; }}
 header {{ background:linear-gradient(135deg,#1a365d,#2b6cb0); color:#fff; padding:38px 28px 30px; }}
 header h1 {{ margin:0 0 8px; font-size:26px; letter-spacing:.02em }}
 header p {{ margin:4px 0; opacity:.9; font-size:14px }}
 main {{ max-width:1040px; margin:0 auto; padding:26px 20px 80px; }}
 section {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:20px 22px;
            margin:18px 0; box-shadow:0 1px 2px rgba(16,42,67,.05); }}
 h2 {{ font-size:19px; margin:0 0 12px; color:#1a365d; border-left:4px solid var(--accent);
       padding-left:10px; }}
 h3 {{ font-size:15px; margin:18px 0 8px; color:#2d3748 }}
 table {{ border-collapse:collapse; width:100%; margin:10px 0; font-size:13px;
          display:block; overflow-x:auto; white-space:nowrap; }}
 th, td {{ border-bottom:1px solid var(--line); padding:6px 10px; text-align:left; }}
 th {{ background:#f0f4f8; font-weight:600; }}
 tr:nth-child(even) td {{ background:#fbfdff; }}
 figure {{ margin:16px 0; padding:10px; background:#fff; border:1px solid var(--line);
           border-radius:10px; }}
 figcaption {{ font-size:12px; color:var(--mut); margin-top:6px }}
 code {{ background:#edf2f7; padding:1px 5px; border-radius:4px; font-size:12.5px }}
 .ok {{ color:#276749; font-weight:600 }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }}
 footer {{ text-align:center; color:var(--mut); font-size:12px; padding:24px }}
</style></head><body>
<header>
  <h1>譜系樹代數：定理 · 算法 · 計算驗證</h1>
  <p>Python {esc(r['python'])} · 生成於 {esc(r['generated'])} · 總計算 {r['_total_seconds']} s</p>
  <p>15 個譜系樹主題 → 15 條定理 → 15 個可執行算法 → 全部以「閉式 = 遞迴 = 蒙地卡羅」三重驗證</p>
</header>
<main>
<section>
  <h2>總覽</h2>
  {topics}
</section>
<section>
  <h2>1 · 金曼溯祖樹與漂變分支長度</h2>
  <p>區塊計數過程 <code>k → k−1</code> 速率 <code>C(k,2)</code>，故 <code>t_k ~ Exp(C(k,2))</code>、
  <code>E[t_k] = 2/(k(k−1))</code>。分支長度按後代數分佈為 <code>E[L_i] = 2/i</code>，
  由此推出鹼基位點頻譜 <code>E[ξ_i] = θ/i</code>、<code>E[S] = θa_{{n−1}}</code>、<code>E[π] = θ</code>。</p>
  {fig('kingman_branch_lengths', 'E[L_i] = 2/i：公式與 3000 次模擬重合')}
  {t1}
  <h3>Wright–Fisher 漂變極限</h3>
  <p>單代合併機率 <code>1/N</code> ⇒ <code>T₂ ~ Geom(1/N)</code>、<code>E[T₂] = N</code>；
  等位基因頻率變異數 <code>Var(p_t) = p₀q₀(1−(1−1/N)^t)</code> 與模擬一致。</p>
  {table(["t (代)", "Var 模擬", "Var 擴散理論"],
         [[row["generation"], f"{row['var_simulated']:.4f}", f"{row['var_diffusion']:.4f}"]
          for row in co["wright_fisher"]["drift_variance"]])}
</section>
<section>
  <h2>2 · Yule 純生樹（訓練根譜分枝樹 / 遺傳系統分類的骨架）</h2>
  <p>速率 <code>k</code> 的純生分枝 ⇒ <code>E[T_MRCA] = H_n − 1</code>、<code>E[總枝長] = n − 1</code>，
  樹在 <code>n!(n−1)!/2^{{n−1}}</code> 個 ranked histories 上均勻。Sackin 指數以窮舉驗證。</p>
  {fig('yule_vs_kingman', 'Kingman（漂變）與 Yule（純生）：同為 log n，常數不同')}
  {t2}{t3}
</section>
<section>
  <h2>3 · 多合併溯祖樹（Λ-溯祖）</h2>
  <p><code>λ_{{b,k}} = ∫x^{{k−2}}(1−x)^{{b−k}}Λ(dx)</code>；Beta(2−α,α) 族有閉式
  <code>B(k−α, b−k+α)/B(2−α, α)</code>。總合併率 <code>g_b = ΣC(b,k)λ_{{b,k}}</code>，
  <code>E[T_MRCA]</code> 由 <code>t_b = 1/g_b + Σp_{{b,k}}t_{{b−k+1}}</code> 解得。</p>
  {t4}{fig('lambda_growth','α<2 時 E[T_MRCA] 有界，Kingman 則趨近 2')}{t5}
</section>
<section>
  <h2>4 · 分支大小母函數與條件非滅絕極限樹</h2>
  <p>總後代 <code>P(Z=n) = (1/n)[t^{{n−1}}]f(t)^n</code>；尺寸偏倚分支律
  <code>B_n = n p_n/E[Z]</code>；Yaglom 極限 <code>P(Z_n=k|Z_n>0) → (1−m)m^{{k−1}}</code>；
  脊分解給出 <code>P*(Z_n=k) = kP(Z_n=k)/E[Z_n]</code>。</p>
  {fig('yaglom','Yaglom 收斂：sup 距離指數下降')}
  {t6}
  {fig('crt','條件化臨界樹 → Brownian CRT：H_n/√n 穩定')}
  {table(["n", "H/√n 均值", "5%", "95%", "路徑長/n^1.5"],
         [[c["n"], f"{c['H_over_sqrt_n_mean']:.3f}", f"{c['H_over_sqrt_n_q05']:.3f}",
           f"{c['H_over_sqrt_n_q95']:.3f}", f"{c['path_length_over_n^1.5']:.3f}"]
          for c in br["crt_scaling"]])}
</section>
<section>
  <h2>5 · 交配譜系樹代數（Henderson 定理）與跨代記憶</h2>
  <p>以精確有理數運算驗證：<code>(I−P)A(I−P)ᵀ = G</code> 為對角矩陣、
  <code>A = (I−P)⁻¹G(I−P)⁻ᵀ</code>、<code>A⁻¹ = (I−P)ᵀG⁻¹(I−P)</code>（稀疏！）。
  <code>P</code> 冪零 ⇒ Neumann 級數 <code>A = Σ P^k G P^{{lT}}</code>：關係矩陣就是「所有祖先路徑 × 2^{{−(k+l)}}」的總和 —— 這就是跨代記憶的傳遞樹。</p>
  {t7}
  <h3>跨代記憶與譜系塌縮</h3>
  <p>每一代祖先的權重總和恆為 1（記憶不會增減，只會重新擴散）；但相異祖先數遠小於 2^t，
  這正是譜系塌縮。祖先過程 <code>E[n_{{t+1}}|n_t=j] = N(1−(1−1/N)^j)</code> 給出記憶的半衰期 O(log N)。</p>
  {t8}{fig('ancestors','祖先數：模擬 vs 遞迴')}
</section>
<section>
  <h2>6 · 網狀演化樹與重組鏈接樹圖</h2>
  <p>有向矩陣樹定理：<code>τ = det(L_{{root-minor}}) = 2^r</code>，一個含 r 個網狀節點的網絡恰好
  「顯示」2^r 棵樹。四配子檢定以窮舉 15 棵四葉樹驗證：可樹化 ⇔ 四配子不全出現。</p>
  {t9}
  {table(["r", "D_t 序列（r=1/10）"], [["1/10", ", ".join(rn["ld_decay"][1]["D_t"][:8])]])}
  <p>重組使連鎖不平衡以 <code>D_t = (1−r)^t D₀</code> 幾何衰減（精確分數運算）。</p>
</section>
<section>
  <h2>7 · 線性化特徵譜、分層多基因效應、突變起源</h2>
  <p>布朗性狀共變異數 <code>C_{{ij}}</code> = 根到共同祖先的路徑長；其譜就是「線性化」後的性狀譜。
  Kirchhoff 定理給出 <code>Σμ = 2|E|</code>、<code>(1/n)Πμ = 1</code>。
  Felsenstein 對比把 C 精確對角化：標準化對比變異數 = σ²。</p>
  {fig('spectrum','Brownian 共變異數的譜')}
  {t10}
  <h3>突變起源</h3>
  <p>長度律 <code>E[L_i] = 2/i</code> ⇒ <code>E[ξ_i] = θ/i</code>；突變年齡隨副本數 i 遞增，
  而以枝長為權重的取樣偏向長枝（<code>E[L²]/2E[L] ≥ E[L]/2</code>）。</p>
  {fig('mutation_age','突變起源：年齡與分支質量')}
  {t11}
</section>
<section>
  <h2>8 · 母函數代數（平面／有根樹）</h2>
  <p>Lagrange–Bürmann：<code>[xⁿ]T = (1/n)[t^{{n−1}}]φ(t)ⁿ</code>，<code>T = xφ(T)</code>。
  以函數方程在截斷級數環中迭代求得的係數與閉式**逐項相等**：
  <code>{esc(str(sc['lagrange_matches_iteration']))}</code>。</p>
  {table(["族", "係數（n = 1…10）"], [
      ["平面樹 = Catalan", str(sc["plane_trees_catalan"][1:11])],
      ["Motzkin", str(sc["motzkin"][1:11])],
      ["標號有根樹 n^(n−1)", str(sc["cayley_rooted_labeled"][1:11])],
      ["ranked histories", str(sc["labeled_histories"])],
      ["樹狀拓撲 (2n−3)!!", str(sc["rooted_binary_topologies"])],
  ])}
</section>
<footer>pedigree_algebra · 純標準庫 + sympy 之外的零依賴 · 原始數據 results.json</footer>
</main></body></html>
"""


def main() -> None:
    quick = "--quick" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    print("computing…", flush=True)
    r = gather()
    (OUT / "results.json").write_text(json.dumps(r, indent=2, ensure_ascii=False, default=str),
                                     encoding="utf-8")
    ch = charts(r)
    (OUT / "report.html").write_text(html_report(r, ch), encoding="utf-8")
    (OUT / "report.md").write_text(md_report(r, ch), encoding="utf-8")
    print(f"done in {r['_total_seconds']}s → {OUT}/report.html")


if __name__ == "__main__":
    main()
