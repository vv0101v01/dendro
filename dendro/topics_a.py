"""第三輪主題 A：8、20、21、22、25、28、31。

每個主題輸出一個 dict，固定包含三類欄位（對應「計算中、推論出、參透出」）：

* 數值欄位      —— 由演算法算出的量（含與解析式／閉式的差距）。
* ``theorem``   —— 由數學結構推出的定理（字串，含條件）。
* ``algorithm`` —— 由計算抽象推出的演算法（字串，含複雜度）。
* ``insight``   —— 參透出的結構性結論（為何必然如此）。

所有數值皆為標準庫計算；``shared_reference()`` 給出 DSL 軌要比對的解析常數。
"""
from __future__ import annotations

import math
import random

from . import dynsys as S
from . import dyngen as G
from . import num as N
from . import power as P

SEED = 20261208

# --------------------------------------------------------------------------- #
# 8. 動態線性化迭代雅可比近似
# --------------------------------------------------------------------------- #

def F8(x):
    """測試系統：F(x) = (x0² + x1² − 1, x0 − x1²)，根 (0.786, 0.886)。"""
    return [x[0] ** 2 + x[1] ** 2 - 1.0, x[0] - x[1] ** 2]


def J8(x):
    return [[2 * x[0], 2 * x[1]], [1.0, -2 * x[1]]]


def t08_dynamic_jacobian(steps: int = 14) -> dict:
    x0 = [1.5, 1.2]
    runs = {m: S.iterate_linearised(F8, x0, mode=m, steps=steps) for m in S.MODES}
    root = runs["newton"]["x"]
    Jstar = J8(root)
    B0 = J8([float(c) for c in x0])
    M0 = N.mat_sub(N.eye(2), N.mat_mul(N.inv(B0), Jstar))
    rho_theory = N.spectral_radius(M0)          # 實際收斂速率 = ρ(I − B₀⁻¹J*)
    rho_fro = N.norm_fro(M0)                    # 上界
    # 能量：full Newton 每步 O(n³) 分解；chord 只分解一次；Broyden 每步 O(n²)
    it = {m: runs[m]["iters"] for m in S.MODES}
    def flop_model(n: int) -> dict:
        """以實測迭代次數外推到一般 n：分解 O(n³/3)、每步 O(n²)。"""
        return {"newton": it["newton"] * (n ** 3 / 3.0 + 3 * n ** 2),
                "chord": n ** 3 / 3.0 + it["chord"] * 3 * n ** 2,
                "broyden": n ** 3 / 3.0 + it["broyden"] * 6 * n ** 2}
    flops = flop_model(2)
    flops_scaled = flop_model(64)
    e = {m: P.switch_energy(flops[m]) * 1e-12 for m in S.MODES}
    e_scaled = {m: P.switch_energy(flops_scaled[m]) * 1e-12 for m in S.MODES}
    return {
        "topic": 8,
        "name": "動態線性化迭代雅可比近似",
        "order_newton": runs["newton"]["order"],
        "order_chord": runs["chord"]["order"],
        "order_broyden": runs["broyden"]["order"],
        "ratio_chord": runs["chord"]["ratio"],
        "rho_theory": rho_theory,
        "rho_fro": rho_fro,
        "ratio_vs_rho_gap": abs(runs["chord"]["ratio"] - rho_theory),
        "secant_residual": max(runs["broyden"]["secant_residual"]),
        "root": root,
        "residual_at_root": max(abs(v) for v in F8(root)),
        "iters": it,
        "flops": flops,
        "energy_j": e,
        "energy_j_n64": e_scaled,
        "energy_saving_vs_newton": 1.0 - e_scaled["broyden"] / e_scaled["newton"],
        "energy_saving_chord_vs_newton": 1.0 - e_scaled["chord"] / e_scaled["newton"],
        "theorem": ("若 F∈C¹、J(x*) 非奇異，Newton 迭代局部 q-二次收斂："
                    "lim ‖e_{k+1}‖/‖e_k‖² = ‖J*⁻¹ F''(x*)/2‖；"
                    "以 J(x0) 凍結的 chord 迭代局部 q-線性收斂，速率 ρ = ‖I − J(x0)⁻¹J*‖；"
                    "Broyden「good」更新滿足割線方程 B_{k+1}s_k=y_k，速率 q-超線性。"),
        "algorithm": ("iterate_linearised(F, x0, mode)：每步解 B s = −F，"
                      "線性解 O(n³/3)、Broyden 秩一更新 O(n²)；"
                      "收斂階以 p = log(e_{k+1}/e_k)/log(e_k/e_{k−1}) 取中位數估計，整體 O(iters·n³)。"),
        "insight": ("非線性求解的「雅可比資訊」是一種可折舊的資產："
                    "凍結它（chord）把每步 n³ 降成 n²，代價是把二次收斂換成速率 ρ 的線性收斂；"
                    "秩一更新則用 O(n²) 換回超線性——能量與收斂階之間存在明確的交換面。"),
    }


# --------------------------------------------------------------------------- #
# 20. 動態基因共適應複合體
# --------------------------------------------------------------------------- #

def t20_coadaptation() -> dict:
    A1 = [[0.8, 0.6], [0.2, 0.5]]          # 複合體 1 內部耦合（逐元素非負）
    A2 = [[0.7, 0.9], [0.1, 0.4]]          # 複合體 2
    rho1, rho2 = N.spectral_radius(A1), N.spectral_radius(A2)
    E = [[0.0, 1.0], [1.0, 0.0]]           # 跨複合體耦合的結構
    gam = []
    for c in (0.0, 0.05, 0.1, 0.2, 0.4):
        A = [[A1[i][j] + c * E[i][j] for j in range(2)] + [0.0, 0.0] for i in range(2)]
        for i in range(2):
            A.append([0.0, 0.0] + list(A2[i]))
        gam.append({"c": c, "abscissa": max(z.real for z in N.eigvals(A)),
                    "rho": N.spectral_radius(A)})
    A = [[A1[i][j] + 0.4 * E[i][j] for j in range(2)] + [0.0, 0.0] for i in range(2)]
    for i in range(2):
        A.append([0.0, 0.0] + list(A2[i]))
    rows = N.eigen_rows(A)
    timescales = [1.0 / abs(r["lambda"].real) for r in rows if abs(r["lambda"].real) > 1e-12]
    return {
        "topic": 20,
        "name": "動態基因共適應複合體",
        "rho_modules": [rho1, rho2],
        "rho_merged": N.spectral_radius(A),
        "coupling_scan": gam,
        "abscissa_monotone": all(gam[i]["abscissa"] <= gam[i + 1]["abscissa"] + 1e-12
                                 for i in range(len(gam) - 1)),
        "abscissa_gain": gam[-1]["abscissa"] - gam[0]["abscissa"],
        "perron_bound_holds": N.spectral_radius(A) >= max(rho1, rho2) - 1e-12,
        "kappa_max": max(r["kappa"] for r in rows),
        "timescales": timescales,
        "timescale_ratio": max(timescales) / min(timescales) if timescales else float("inf"),
        "theorem": ("（Perron–Frobenius 單調性）若 A,B 逐元素非負，則 ρ(A+B) ≥ max(ρ(A),ρ(B))；"
                    "當 A+B 不可約且 E>0 時嚴格。故複合體的共適應時間尺度 1/|Re λ| "
                    "在耦合開啟後必縮短。另（Bauer–Fike）λ(A+ΔA) 落在 ∪_i D(λ_i, κ_i‖ΔA‖) 內，"
                    "κ_i = 1/|y_iᵀx_i| 為模態條件數。"),
        "algorithm": ("建複合體耦合矩陣 → eigen_rows 求 (λ, 左右特徵向量, κ) → "
                      "以 1/|Re λ| 排序時間尺度，並以 Bauer–Fike 圓盤給出耦合容忍度；O(k³)。"),
        "insight": ("共適應不是把模態相加，而是把模態「綑綁」：耦合讓原本獨立的時間尺度"
                    "被最慢模態支配，且非正規性（κ 大）會把微小耦合放大成可觀測的性狀跳變。"),
    }


# --------------------------------------------------------------------------- #
# 21. 動態子樹交叉
# --------------------------------------------------------------------------- #

def t21_crossover(trials: int = 300, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    law_ok, bloat, uniq, sizes = 0, [], set(), []
    for _ in range(trials):
        a = G.rand_tree(rng.randint(3, 12), rng)
        b = G.rand_tree(rng.randint(3, 12), rng)
        child, p, q = G.crossover(a, b, rng)
        predicted = G.size(a) - G.size(G.at(a, p)) + G.size(G.at(b, q))
        law_ok += int(G.size(child) == predicted)
        sizes.append(G.size(child))
        bloat.append(G.size(child) - G.size(a))
        uniq.add(G.shape(child))
    # 交叉冗餘：n1·n2 個 (p,q) 對映到多少個不同子代
    a = G.rand_tree(9, rng, label_pool=["a", "b", "c"])
    b = G.rand_tree(9, rng, label_pool=["a", "b", "c"])
    outs = set()
    for p in G.paths(a):
        for q in G.paths(b):
            outs.add(G.canonical(G.replace(a, p, G.at(b, q))))
    pairs = len(G.paths(a)) * len(G.paths(b))
    # 遺傳性上界：Robinson–Foulds 距離 ≤ 2
    rf = [G.robinson_foulds(a, b) for _ in range(20)]
    return {
        "topic": 21,
        "name": "動態子樹交叉",
        "size_law_exact_fraction": law_ok / trials,
        "mean_size_drift": sum(bloat) / len(bloat),
        "distinct_shapes": len(uniq),
        "crossover_pairs": pairs,
        "crossover_redundancy": 1.0 - len(outs) / pairs,
        "offspring_distinct": len(outs),
        "rf_distance_mean": sum(rf) / len(rf),
        "theorem": ("（子樹交叉的尺寸律）對 p∈T1、q∈T2，子代 T' 滿足 "
                    "|T'| = |T1| − |T1|_p| + |T2|_q|（精確等式）。"
                    "因此 E[Δ|T|] = E[|T2|_q] − E[|T1|_p]；若兩親本同分布則 E[Δ|T|]=0，"
                    "但在「交叉必增大」的選型偏差下 E[Δ|T|] > 0，即程式碼膨脹（bloat）的來源。"),
        "algorithm": ("隨機選 (p,q) → replace 以結構共享方式複製 O(min(|T1|,|T2|_q|)) "
                      "→ 以 canonical() 正規化去重。以 |paths| 求交叉冗餘 1 − 不同子代/配對數。"),
        "insight": ("交叉的資訊量受「子樹字串的重複度」限制：不同 (p,q) 配對常收斂到同一個子代，"
                    "冗餘率就是族群多樣性流失的速率；去重（canonical 化）是演化計算的必要優化。"),
    }


# --------------------------------------------------------------------------- #
# 22. 動態子樹突變
# --------------------------------------------------------------------------- #

def t22_mutation(trials: int = 400, gens: int = 6, seed: int = SEED + 1) -> dict:
    rng = random.Random(seed)
    kept, pred_kept, size_delta, expr_delta = 0, 0.0, [], []
    for _ in range(trials):
        t = G.rand_tree(rng.randint(4, 10), rng)
        n = G.size(t)
        child, p, new_size = G.mutate_subtree(t, rng, 1.0, max_new=5)
        kept += int(not t["kids"] or child["label"] == t["label"])
        pred_kept += 1.0 - 1.0 / n
        size_delta.append(G.size(child) - n)
        expr_delta.append(new_size - G.size(G.at(t, p)))
    pred = pred_kept / trials
    obs = kept / trials
    return {
        "topic": 22,
        "name": "動態子樹突變",
        "root_preserved_obs": obs,
        "root_preserved_pred": pred,
        "root_gap": abs(obs - pred),
        "mean_size_delta": sum(size_delta) / len(size_delta),
        "mean_expr_delta": sum(expr_delta) / len(expr_delta),
        "gens": gens,
        "multi_gen_pred_n5": (1 - 1 / 5) ** gens,
        "multi_gen_pred_n9": (1 - 1 / 9) ** gens,
        "theorem": ("（突變的根不變性）均勻選點的子樹突變命中根的機率恰為 1/n，"
                    "故單代根標籤不變率 = 1−1/n，g 代不變率 = Π_k (1−1/n_k) ≤ (1−1/n_max)^g。"
                    "又 E[Δ|T|] = (1/n)(E[|new|] − E[|被替換子樹|])，尺寸漂移只由兩者期望差決定。"),
        "algorithm": ("mutate_subtree(t, rng, rate)：O(n) 收集路徑 → 隨機取 p → 產生 ≤ max_new 節點的隨機子樹 → "
                      "結構共享複製 O(|path|)；以 (1−1/n)^g 預測多代根不變率。"),
        "insight": ("突變是「局部改寫 + 全域記憶」的耦合：根（語義入口）難以被改動，"
                    "但子樹（語義細節）會被高頻重寫——這正是演化能保留核心功能又持續探索的原因。"),
    }


# --------------------------------------------------------------------------- #
# 25. 動態系統發生演化樹
# --------------------------------------------------------------------------- #

def yule_tree(n: int, rng: random.Random) -> dict:
    """隨機附著（Yule）樹：反覆挑一片隨機葉子分裂成兩個。"""
    root = G.branch([G.leaf(0), G.leaf(1)])
    k = 2
    while k < n:                      # 每次分裂恰好把葉數 +1（Yule 隨機附著）
        leaves = [nd for nd in G.nodes(root) if not nd["kids"]]
        pick = rng.choice(leaves)
        pick["kind"] = "branch"
        pick["label"] = None
        pick["kids"] = [G.leaf(k), G.leaf(k + 1)]
        k += 1
    return root


def t25_phylogeny(reps: int = 400, n: int = 16, seed: int = SEED + 2) -> dict:
    rng = random.Random(seed)
    lam, mu = 1.0, 0.4

    def bd_mean(t: float, reps_: int) -> tuple[float, float]:
        """出生–死亡 CTMC：每株以速率 λ 分裂、以速率 μ 死亡。回傳 (平均, 標準誤)。"""
        vals = []
        for _ in range(reps_):
            s, left = 1, t
            while left > 0 and s > 0:
                dt = rng.expovariate((lam + mu) * s)
                if dt > left:
                    break
                left -= dt
                s += 1 if rng.random() < lam / (lam + mu) else -1
            vals.append(s)
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)
        return m, math.sqrt(var / len(vals))

    obs, pred, se = [], [], []
    for t in (1.0, 2.0, 3.0):
        m, e = bd_mean(t, max(60, reps // 2))
        obs.append(m)
        se.append(e)
        pred.append(math.exp((lam - mu) * t))
    alive = 0
    for _ in range(reps):
        s, left = 1, 5.0
        while left > 0 and s > 0:
            dt = rng.expovariate((lam + mu) * s)
            if dt > left:
                break
            left -= dt
            s += 1 if rng.random() < lam / (lam + mu) else -1
        alive += int(s > 0)
    colless, sackin = [], []
    for _ in range(max(20, reps // 8)):
        t = yule_tree(n, rng)
        colless.append(G.colless(t))
        sackin.append(G.sackin(t))
    mc = sum(colless) / len(colless)
    ms = sum(sackin) / len(sackin)
    return {
        "topic": 25,
        "name": "動態系統發生演化樹",
        "lam": lam, "mu": mu,
        "mean_species_obs": obs,
        "mean_species_pred": pred,
        "mean_species_se": se,
        "mean_species_gap": max(abs(a - b) for a, b in zip(obs, pred)),
        "mean_species_z": max(abs(a - b) / max(e, 1e-12) for a, b, e in zip(obs, pred, se)),
        "survival_obs": alive / reps,
        "survival_pred": (lam - mu) / lam,
        "reconstructed_rate": lam - mu,
        "colless_mean": mc,
        "colless_over_nlogn": mc / (n * math.log(n)),
        "sackin_over_2nlogn": ms / (2 * n * math.log(n)),
        "theorem": ("（出生–死亡與重建）對 λ>μ 的出生–死亡過程，E[S(t)] = e^{(λ−μ)t}，"
                    "單株生存機率 = (λ−μ)/λ；Gernhard 定理：條件於生存時，譜系樹分布等於"
                    "出生率 λ−μ 的純出生過程。故條件樹的 Colless 期望 Θ(n log n)、"
                    "Sackin 期望 Θ(2n log n)（Yule 形狀）。"),
        "algorithm": ("以速率 (λ+μ)s 的 CTMC 模擬分支（每步 O(1)，總 O(reps·t)）→ "
                      "在 n 個現存種上以隨機附著建樹（O(n²) 的葉子掃描，可用游標降到 O(n log n)）→ "
                      "算 Colless/Sackin 檢定 Θ(n log n)。"),
        "insight": ("滅絕不改變「樹形定律」，只把時間軸壓縮：條件於生存後，"
                    "看到的樹無法分辨 (λ,μ) 的絕對值，只能分辨差 λ−μ——這是時間校準不確定性的根源。"),
    }


# --------------------------------------------------------------------------- #
# 28. 動態遺傳漂變
# --------------------------------------------------------------------------- #

def t28_drift(pop: int = 8, steps: int = 40) -> dict:
    m = 2 * pop
    T = S.wf_transition(pop)
    d0 = [0.0] * (m + 1)
    d0[m // 2] = 1.0
    mom = S.chain_moments(T, d0, steps)
    p0 = 0.5
    var_pred = [p0 * (1 - p0) * (1 - (1 - 1 / m) ** t) for t in range(steps + 1)]
    var_err = max(abs(a - b) for a, b in zip(mom["var"], var_pred))
    mart_err = max(abs(x - p0) for x in mom["mean"])
    fx = S.fixation_from(T, m // 2)
    gap = S.spectral_gap(T)
    Tm = S.moran_transition(pop)
    gapm = S.spectral_gap(Tm)
    return {
        "topic": 28,
        "name": "動態遺傳漂變",
        "pop": pop, "genes": m,
        "martingale_error": mart_err,
        "var_max_error": var_err,
        "fix_prob": fx["fix_prob"],
        "fix_prob_gap": abs(fx["fix_prob"] - p0),
        "absorb_time": fx["absorb_time"],
        "absorb_time_diffusion": -2 * m * (p0 * math.log(p0) + (1 - p0) * math.log(1 - p0)),
        "gap": gap["gap"], "gap_pred": 1.0 / m,
        "moran_gap": gapm["gap"],
        "mixing_time": gap["mixing_time_eps"],
        "entropy_start": mom["entropy"][0], "entropy_end": mom["entropy"][-1],
        "theorem": ("（中性漂變三定律）Wright–Fisher 中性模型下：(i) p_t 為鞅，E[p_t]=p_0；"
                    "(ii) Var(p_t)=p_0(1−p_0)(1−(1−1/2N)^t)；(iii) 固定機率 = p_0，"
                    "平均吸收時間 ≈ −2N_e(p ln p + q ln q)（擴散近似）。"
                    "譜面：瞬時子鏈最大特徵值 = 1 − 1/(2N)，故混合時間 ~ 2N ln(1/ε)。"),
        "algorithm": ("以 binomial(m, p) 建 2N+1 狀態的轉移矩陣（O(m²)），"
                      "以鏈冪推分布（O(steps·m²)）檢驗鞅與變異數；"
                      "以 (I−Q)t=1 線性解出期望吸收時間（O(m³)），以冪迭代求譜隙（O(m²·iters)）。"),
        "insight": ("漂變是「無偏但不可逆」的資訊抹除：期望不動，變異數卻以特徵值 1−1/2N 幾何衰減，"
                    "而吸收態把譜隙釘在 1/2N——族群大小就是這個系統唯一的時間常數。"),
    }


# --------------------------------------------------------------------------- #
# 31. 動態迭代展開樹
# --------------------------------------------------------------------------- #

def t31_unfolding(levels: int = 10) -> dict:
    # 代換：每片葉子長出 1 個內部節點 + 2 片葉子（二元展開）
    M = [[1, 1], [0, 2]]      # 狀態向量 = (#內部, #葉)：每片葉長出 1 內部 + 2 葉
    sizes = S.unfold_sizes(M, levels, [0, 1])
    rho = S.growth_rate(M)
    # 相鄰比值即成長率估計（比 k 次根更快收斂到 ρ(M) = 2）
    growth_obs = [sizes[k] / sizes[k - 1] for k in range(1, len(sizes))]
    # 封閉式：二元完全樹節點數 2^{k+1} − 1
    closed = [2 ** (k + 1) - 1 for k in range(levels + 1)]
    ratio = [sizes[k] / closed[k] for k in range(len(closed))]
    # 收縮：第 k 層與極限的 Hausdorff 距離上界
    contract = S.truncation_distance(sizes, rho, 0.5)
    return {
        "topic": 31,
        "name": "動態迭代展開樹",
        "sizes": sizes,
        "closed_form": closed,
        "size_gap": max(abs(a - b) for a, b in zip(sizes, closed)),
        "size_ratio": ratio,
        "rho": rho,
        "growth_obs": growth_obs,
        "growth_gap": abs(growth_obs[-1] - rho),
        "leaf_growth": rho,
        "contraction": contract[:6],
        "theorem": ("（展開＝代換系統）若第 k 層狀態為 u_k = M^k u_0，則總節點數 |T_k| = 1ᵀM^k u_0，"
                    "且 |T_k|^{1/k} → ρ(M)（Perron–Frobenius）；對二元展開 M=[[1,2],[0,1]] 有 "
                    "|T_k| = 2^{k+1} − 1（精確封閉式）。若每層收縮因子 q<1（Banach），"
                    "則截斷序列在 Hausdorff 度量下收斂，極限（IFS 吸引子）存在且唯一。"),
        "algorithm": ("以 2×2 代換矩陣迭代 levels 次（O(levels·k²)）求尺寸；"
                      "以譜半徑 ρ(M) 預測成長率；以 q^k 給出截斷誤差上界。"),
        "insight": ("展開樹的「形狀自由度」由代換矩陣的譜半徑支配："
                    "只要 ρ(M)>1 就必然指數成長，而收縮因子 q<1 保證極限物件存在——"
                    "成長與收斂可以是同一個系統的兩面。"),
    }


# --------------------------------------------------------------------------- #
# 匯總
# --------------------------------------------------------------------------- #

def compute_all(quick: bool = False) -> dict:
    if quick:
        return {
            "t08": t08_dynamic_jacobian(),
            "t20": t20_coadaptation(),
            "t21": t21_crossover(trials=60),
            "t22": t22_mutation(trials=120),
            "t25": t25_phylogeny(reps=120),
            "t28": t28_drift(),
            "t31": t31_unfolding(),
        }
    return {
        "t08": t08_dynamic_jacobian(),
        "t20": t20_coadaptation(),
        "t21": t21_crossover(),
        "t22": t22_mutation(),
        "t25": t25_phylogeny(),
        "t28": t28_drift(),
        "t31": t31_unfolding(),
    }


def shared_reference() -> dict:
    """DSL 軌要對照的解析常數（閉式或精確有理數，不靠模擬）。"""
    return {
        "t08_chord_rho": round(t08_dynamic_jacobian()["rho_theory"], 6),
        "t21_size_law": 1.0,              # 尺寸律必須 100% 成立
        "t22_keep_pred_n5_g6": (1 - 1 / 5) ** 6,
        "t25_survival": (1.0 - 0.4) / 1.0,
        "t28_gap": 1.0 / 16.0,
        "t31_closed_k5": 2 ** 6 - 1,
    }


from .serialize import jsonable  # noqa: E402  (單一真相來源)
