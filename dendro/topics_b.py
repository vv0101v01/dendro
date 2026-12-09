"""第三輪主題 B：35、39、41、46、50、51、68（動態資料結構、搜尋、族群、景觀、可演化性、超圖）。

欄位慣例與 `topics_a` 相同：數值 + ``theorem`` / ``algorithm`` / ``insight``。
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
# 35. 動態增量式樹更新
# --------------------------------------------------------------------------- #

def t35_incremental(n: int = 1024) -> dict:
    obs = G.count_binary_increments(n)
    flips_theory = 2 * n - bin(n).count("1")          # 位元翻轉總數的封閉式
    merges_theory = n - bin(n).count("1")             # 實際合併（進位）次數
    h = S.seg_tree_height(n)
    e_full_pj = P.switch_energy(n, n * 8)             # 全部重建：n 次運算 + n 次 8 bytes 存取
    e_incr_pj = P.switch_energy(4 * h, 4 * h * 8)     # 增量：O(log n) 運算
    return {
        "topic": 35,
        "name": "動態增量式樹更新",
        "n": n,
        "flips": obs["flips"], "flips_theory": flips_theory,
        "merges": obs["merges"], "merges_theory": merges_theory,
        "gap": abs(obs["flips"] - flips_theory),
        "amortized_flips": obs["mean_flips"],
        "amortized_bound": 2.0,
        "max_flips": obs["max_flips"],
        "height": h,
        "energy_full_pj": e_full_pj,
        "energy_incr_pj": e_incr_pj,
        "energy_gain": e_full_pj / e_incr_pj,
        "energy_gain_asymptotic": n / (4.0 * h),
        "dram_gain": P.cache_model(n, 1, "update")["traffic_gain"],
        "theorem": ("（二進位計數器的攤還分析）從 0 數到 n−1，位元翻轉總數 = 2n − popcount(n)，"
                    "其中「合併」（進位）次數 = n − popcount(n)；以 Φ = #1-位元 為潛能函數，"
                    "單次 increment 攤還翻轉數 ≤ 2 = O(1)。推論：任何靜態么半群查詢結構皆可增量維護，"
                    "單點更新 O(log n)、區間查詢 O(log n)，總能量由 Θ(n) 降為 Θ(log n)，"
                    "功效比 ≈ n/(4⌈log₂n⌉)。"),
        "algorithm": ("二進位計數器／雙項式堆式增量：每次 update 沿高度 ⌈log₂n⌉ 的路徑重算父節點，"
                      "以結構共享保留未受影響的子樹（O(log n) 個新節點）；"
                      "n 次更新總成本 O(n log n)，但實測合併次數僅 n − popcount(n)。"),
        "insight": ("增量的威力來自「進位是攤還的」：最壞一次要翻 log n 位，平均卻只有 2 位——"
                    "功效能的節省不是靠更快的單步，而是靠不做重複的工作。"),
    }


# --------------------------------------------------------------------------- #
# 39. 動態蒙地卡羅迭代樹
# --------------------------------------------------------------------------- #

def t39_mcts(budget: int = 2000, seed: int = SEED + 3) -> dict:
    means = [0.9, 0.8, 0.7, 0.6]
    run = S.bandit_run(means, budget, seed=seed)
    tree = {"value": 0.0, "kids": [{"value": 0.9}, {"value": 0.4}, {"value": 0.65}]}
    errs = []
    for b in (50, 200, 800, 3200):
        r = S.mcts_value(tree, b, seed=seed)
        errs.append({"budget": b, "correct": r["correct"], "error": r["error"]})
    deltas = [0.9 - m for m in means if 0.9 - m > 1e-12]
    bound_const = 8.0 * sum(1.0 / d for d in deltas)
    return {
        "topic": 39,
        "name": "動態蒙地卡羅迭代樹",
        "regret": run["regret"],
        "regret_bound": run["bound"],
        "regret_within_bound": run["regret"] <= run["bound"],
        "log_slope": run["log_slope"],
        "slope_bound": bound_const,
        "pulls": run["pulls"],
        "convergence": errs,
        "final_error": errs[-1]["error"],
        "monotone_error": all(errs[i]["error"] >= errs[i + 1]["error"] - 1e-9
                              for i in range(len(errs) - 1)),
        "theorem": ("（UCB1 後悔界）對 K 支手臂、次優差距 Δ_i，UCB1 的期望後悔 "
                    "R_N ≤ 8 Σ_{i:Δ_i>0} ln N / Δ_i + (1 + π²/3) Σ_i Δ_i。"
                    "樹搜尋只是把「UCB1 應用在每個節點的動作集合」：根節點的選擇等價於一個非平穩"
                    "bandit 問題，故當 N→∞ 時 Q_root → 真實 minimax 值。"),
        "algorithm": ("UCB1：每次選 argmax_i Q_i + c√(ln N / n_i)；樹上以 UCT 遞迴應用到葉，"
                      "再回傳報酬並更新祖先（每步 O(深度)）。整體 O(N·d)。"),
        "insight": ("探索與利用的取捨被一個 log 因子定價：後悔只以 ln N 成長，"
                    "所以把預算加倍只買到固定的精度提升——這是取樣式搜尋的「匯率」。"),
    }


# --------------------------------------------------------------------------- #
# 41. 動態族群多樣性熵
# --------------------------------------------------------------------------- #

def t41_diversity(gens: int = 30, pop: int = 24, reps: int = 24, seed: int = SEED + 4) -> dict:
    runs = [G.neutral_drift(pop, gens, mu=0.0, seed=seed + r) for r in range(reps)]
    meanH = [sum(r["entropy"][t] for r in runs) / reps for t in range(gens + 1)]
    meanEff = [math.exp(h) for h in meanH]
    deltas = [meanH[t + 1] - meanH[t] for t in range(gens)]
    # 與 Wright–Fisher 異型接合度衰減率 1−1/pop 比較：以有效型別數的對數斜率估計
    xs = [t for t in range(gens + 1) if meanH[t] > 1e-9]
    ys = [meanEff[t] for t in xs]
    slope = N.lin_slope(xs, [math.log(y) for y in ys]) if len(xs) > 3 else 0.0
    return {
        "topic": 41,
        "name": "動態族群多樣性熵",
        "pop": pop, "gens": gens, "reps": reps,
        "H0": meanH[0], "H_final": meanH[-1],
        "H_max_theory": math.log(pop),
        "trajectory": [round(h, 6) for h in meanH],
        "deltaH_mean": sum(deltas) / len(deltas),
        "monotone_fraction": sum(1 for d in deltas if d <= 1e-9) / len(deltas),
        "effective_types_end": meanEff[-1],
        "log_eff_slope": slope,
        "wf_rate_theory": -math.log(1.0 - 1.0 / pop),
        "unique_fraction_end": sum(r["unique"][-1] for r in runs) / reps,
        "theorem": ("（多樣性熵的單調性）中性演化下，子代分布是親代分布的隨機線性平滑"
                    "（Wright–Fisher 抽樣核為 doubly stochastic）；由 Jensen 不等式 "
                    "E[H(p_{t+1})] ≤ H(p_t)，故期望多樣性熵與有效型別數 e^H 隨時間不增，"
                    "有限族群最終吸收於單一基因型（H→0），且異型接合度以速率 1−1/N 幾何衰減。"),
        "algorithm": ("neutral_drift：每代由上一代均勻抽樣 N 個親本（中性 Wright–Fisher），"
                      "以 canonical 去重統計基因型頻率（O(N)）→ H = −Σ p ln p；"
                      "對 reps 個獨立族群取平均以估計 E[H] 軌跡（誤差 O(1/√(reps·N))）。"),
        "insight": ("多樣性是「可逆資訊」的度量：抽樣持續折疊分布，"
                    "熵的單調下降就是演化計算過早收斂的數學徵兆；"
                    "有效型別數 e^H 的對數斜率則直接給出族群大小 1−1/N 這個唯一時間常數。"),
    }


# --------------------------------------------------------------------------- #
# 46. 動態適應度景觀
# --------------------------------------------------------------------------- #

def t46_landscape(L: int = 12, seed: int = SEED + 5) -> dict:
    rows = {}
    for k in (0, 1, 2, 5, L - 1):
        st = G.landscape_stats(L, k, seed=seed, samples=300)
        w = G.adaptive_walk(L, k, seed=seed)
        rows[f"k{k}"] = {"rho1": st["lag1_correlation"],
                         "corr_len": st["correlation_length"],
                         "optima": st["local_optima_fraction"],
                         "walk": w["steps"]}
    rhos = [rows[f"k{k}"]["rho1"] for k in (0, 1, 2, 5, L - 1)]
    return {
        "topic": 46,
        "name": "動態適應度景觀",
        "L": L,
        "landscapes": rows,
        "rho1_by_k": rhos,
        "rho1_monotone": all(rhos[i] >= rhos[i + 1] - 1e-9 for i in range(len(rhos) - 1)),
        "rho1_k0": rhos[0],
        "rho1_k0_exact": 1.0 - 2.0 / L,
        "rho1_k0_weinberger": 1.0 - 1.0 / L,
        "corr_len_k0": rows["k0"]["corr_len"],
        "corr_len_kmax": rows[f"k{L - 1}"]["corr_len"],
        "walk_k0": rows["k0"]["walk"],
        "walk_kmax": rows[f"k{L - 1}"]["walk"],
        "optima_k0": rows["k0"]["optima"],
        "optima_kmax": rows[f"k{L - 1}"]["optima"],
        "theorem": ("（NK 景觀的崎嶇度定律）每位點適應度由 K+1 個位元決定，"
                    "相鄰基因組的適應度相關 ρ₁(K) 隨 K 單調下降，標準估計 ρ₁ ≈ 1 − (K+1)/L，"
                    "相關長度 ℓ = −1/ln ρ₁。本模型在 K=0 有**精確值** ρ₁ = 1 − 2/L"
                    "（因為對 L 個位點取平均多消耗一個 1/L 因子，比 Weinberger 的 1−1/L 少一階）。"
                    "K=0 時景觀單峰，自適應漫步 Θ(L) 步；K=L−1 時完全崎嶇，漫步 O(1) 步即停在局部最優。"),
        "algorithm": ("nk_fitness(L,K) 以隨機表建立景觀（O(L·2^{K+1})）→ 隨機漫步抽樣估計 ρ₁ → "
                      "ℓ = −1/ln ρ₁；貪婪自適應漫步（每步嘗試單一位元翻轉，O(L) 次評估）。"),
        "insight": ("崎嶇度是可搜尋性的倒數：相關長度 ℓ 同時決定漫步能走多遠與局部最優的密度，"
                    "K 就是搜尋問題本身的難度旋鈕；而「平均」這個看似無害的操作會偷偷把相關性再降一階。"),
    }


# --------------------------------------------------------------------------- #
# 50. 動態可演化性
# --------------------------------------------------------------------------- #

def t50_evolvability(seed: int = SEED + 6, sweeps=(0.05, 0.1, 0.2, 0.4, 0.8)) -> dict:
    # 1) Price 方程的恆等性檢查（任意資料都應殘差 ~0）
    rng = random.Random(seed)
    pr = S.price_equation([rng.uniform(0.5, 1.5) for _ in range(40)],
                          [rng.random() for _ in range(40)],
                          [rng.random() for _ in range(40)])
    # 2) 突變率掃描：evolvability = 每代適應度增益
    L = 12
    curve = []
    for mu in sweeps:
        gains = []
        for s in range(6):
            f, _ = G.nk_fitness(L, 3, seed=seed + s)
            g = [rng.randrange(2) for _ in range(L)]
            fv = f(g)
            hist = []
            for _ in range(25):
                g2 = list(g)
                for i in range(L):
                    if rng.random() < mu:
                        g2[i] ^= 1
                f2 = f(g2)
                if f2 >= fv:
                    g, fv = g2, f2
                hist.append(fv)
            gains.append((hist[-1] - hist[0]) / (len(hist) - 1))
        curve.append({"mu": mu, "evolvability": sum(gains) / len(gains)})
    best = max(curve, key=lambda c: c["evolvability"])
    return {
        "topic": 50,
        "name": "動態可演化性",
        "price_residual": pr["residual"],
        "price_selection": pr["selection"],
        "price_transmission": pr["transmission"],
        "mutation_curve": curve,
        "mu_opt": best["mu"],
        "evolvability_opt": best["evolvability"],
        "inv_sqrt_scaling": 1.0 / math.sqrt(L),
        "mu_opt_over_inv_sqrt_L": best["mu"] / (1.0 / math.sqrt(L)),
        "theorem": ("（Price 方程）對任何帶性狀 z 與適應度 w 的族群，"
                    "Δz̄ = Cov(w,z)/w̄ + E[w Δz]/w̄（恆等式，無近似）。"
                    "（可演化性的最佳突變率）在區塊式景觀上，增益速率對 μ 呈單峰："
                    "μ→0 時探索停滯，μ 過大時打破已適應的組合（誤差閾值），"
                    "最佳點 μ* ~ c/√L 隨基因組長度 L 以 −1/2 次方縮放。"),
        "algorithm": ("對每個 μ 跑 25 代 (1+1) 式爬山（接受較優者）→ 以 (Δfitness/代) 定義可演化性 → "
                      "取曲線極值；Price 方程直接以恆等式計算，殘差應為機器精度。"),
        "insight": ("可演化性不是「突變越多越好」，而是必須與景觀的相關長度匹配："
                    "μ* ~ 1/√L 正是「每代改動一個相關塊」的守恆律。"),
    }


# --------------------------------------------------------------------------- #
# 51. 動態線段樹
# --------------------------------------------------------------------------- #

def t51_segment_tree() -> dict:
    rows = []
    for n in (8, 16, 32, 64):
        st = S.max_seg_query_nodes(n)
        rows.append(st)
    worst = max(r["max_nodes"] for r in rows)
    ok = all(r["max_nodes"] <= r["bound"] for r in rows)
    h = S.seg_tree_height(1024)
    e_full = P.switch_energy(1024, 1024 * 8) * 1e-12
    e_seg = P.switch_energy(4 * h, 4 * h * 8) * 1e-12
    cm = P.cache_model(1024, 1, "update")
    return {
        "topic": 51,
        "name": "動態線段樹",
        "rows": rows,
        "all_within_bound": ok,
        "worst_case_nodes": worst,
        "height_1024": h,
        "energy_full_j": e_full,
        "energy_segtree_j": e_seg,
        "energy_gain": e_full / e_seg,
        "dram_gain": cm["traffic_gain"],
        "theorem": ("（線段樹分解定理）任一區間 [l,r) 在高度 ⌈log₂n⌉ 的線段樹上可分解為"
                    "至多 2⌈log₂n⌉ 個標準節點；單點更新只影響從葉到根的一條路徑（⌈log₂n⌉ 個節點）。"
                    "故 n 次查詢＋n 次更新的總成本 Θ(n log n)，相對每次重算的 Θ(n²) 節省 Θ(n/log n)。"),
        "algorithm": ("build 線段樹（2·2^⌈log₂n⌉ 陣列）→ 更新沿路徑 O(log n) → "
                      "查詢以遞迴分解 O(log n)；以窮舉所有區間驗證最壞分解節點數。"),
        "insight": ("線段樹把「區間」變成「樹上的少數節點」：查詢複雜度的對數來自"
                    "二分結構的組合計數，而不是任何神奇的資料擺放——同樣的想法可搬到任何么半群。"),
    }


# --------------------------------------------------------------------------- #
# 68. 動態高階超圖／超樹拉普拉斯譜
# --------------------------------------------------------------------------- #

def t68_hypergraph() -> dict:
    edges = [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]]
    n = 6
    L = G.clique_laplacian(n, edges)
    Ln = G.normalized_laplacian(n, edges)
    spec = G.spectrum(L)
    chee = G.cheeger_bounds(n, edges)
    comps = G.components(n, edges)
    zero = sum(1 for v in spec if abs(v) < 1e-9)
    # 動態：新增一條超邊（rank 3）後的譜位移 vs Weyl/ Bauer–Fike 界
    edges2 = edges + [[0, 2, 4]]
    L2 = G.clique_laplacian(n, edges2)
    dA = N.norm_fro(N.mat_sub(L2, L))
    shift = abs(G.spectrum(L2)[0] - spec[0])
    # 超樹判定（Berge 樹：GYO 條件）
    hyptree = G.is_hypertree(5, [[0, 1], [1, 2], [2, 3], [3, 4]])
    cyc = G.is_hypertree(3, [[0, 1, 2], [0, 1], [1, 2]])
    # 星展開的二分圖譜對稱性
    A_bip = G.bipartite_adjacency(4, [[0, 1], [1, 2], [2, 3]])
    ss = G.spectrum(A_bip)
    sym = max(abs(ss[i] + ss[len(ss) - 1 - i]) for i in range(len(ss)))
    Lst = G.star_laplacian(4, [[0, 1], [1, 2], [2, 3]])
    zero_star = sum(1 for v in G.spectrum(Lst) if abs(v) < 1e-9)
    return {
        "topic": 68,
        "name": "動態高階超圖／超樹拉普拉斯譜",
        "n": n,
        "edges": edges,
        "spectrum": [round(v, 6) for v in spec],
        "lambda2_clique": spec[-2],
        "lambda2_norm": G.spectrum(Ln)[-2],
        "zero_eigenvalues": zero,
        "components": comps,
        "zero_matches_components": zero == comps,
        "cheeger": chee,
        "cheeger_ok": chee["consistent"],
        "perturb_shift": shift,
        "perturb_bound": dA,
        "weyl_ok": shift <= dA + 1e-9,
        "is_hypertree": hyptree,
        "hypertree_acyclic_ok": hyptree and not cyc,
        "bipartite_symmetry_error": sym,
        "star_zero_eigenvalues": zero_star,
        "star_bipartite_connected": zero_star == 1,
        "theorem": ("（超圖拉普拉斯譜三律）以團展開 L = D − H W Hᵀ：(i) L 的零特徵值重數等於"
                    "超圖的連通分量數；(ii) 對正規化 L_sym，λ₂/2 ≤ h(G) ≤ √(2λ₂)（Cheeger）；"
                    "(iii) 動態加入超邊 ΔA 時，特徵值位移受 ‖ΔA‖ 控制（Weyl 不等式："
                    "|λ_k(L+ΔA) − λ_k(L)| ≤ ‖ΔA‖）。超樹（GYO：連通且 Σ(|e|−1)=|V|−1）則 λ₂>0。"
                    "(iv) 星展開二分圖的鄰接譜對稱於 0，且其拉普拉斯零特徵值重數等於連通分量數。"),
        "algorithm": ("建關聯矩陣 H（O(nnz)）→ L = D − HWHᵀ（O(Σ|e|²)）→ Jacobi 旋轉求譜（O(n³)）→ "
                      "以 Weyl 界檢查動態增邊的譜位移；以聯集-尋找檢查 GYO 超樹條件 O(Σ|e|)。"),
        "insight": ("超邊是「高階的邊」：它一次連接多個節點，故其拉普拉斯譜同時編碼了"
                    "團結構（clique）與二分結構（star）——動態加入超邊只造成受控的譜位移，"
                    "因此高階結構的譜可以穩定地被增量維護。"),
    }


# --------------------------------------------------------------------------- #
# 匯總
# --------------------------------------------------------------------------- #

def compute_all(quick: bool = False) -> dict:
    if quick:
        return {
            "t35": t35_incremental(),
            "t39": t39_mcts(),
            "t41": t41_diversity(reps=6),
            "t46": t46_landscape(),
            "t50": t50_evolvability(sweeps=(0.05, 0.2, 0.8)),
            "t51": t51_segment_tree(),
            "t68": t68_hypergraph(),
        }
    return {
        "t35": t35_incremental(),
        "t39": t39_mcts(),
        "t41": t41_diversity(),
        "t46": t46_landscape(),
        "t50": t50_evolvability(),
        "t51": t51_segment_tree(),
        "t68": t68_hypergraph(),
    }


def shared_reference() -> dict:
    """DSL 軌要對照的解析常數。"""
    return {
        "t35_merges_1024": 1024 - bin(1024).count("1"),
        "t35_amortized_bound": 2.0,
        "t39_slope_bound": 8.0 * (1 / 0.3 + 1 / 0.2 + 1 / 0.1),
        "t41_entropy_max_pop24": math.log(24.0),
        "t46_corr_k0": 1.0 - 1 / 11.0,
        "t51_bound_64": 2 * S.seg_tree_height(64),
        "t68_zero_1": 1,
        "t68_cheeger_lower_ratio": 0.5,
    }


from .serialize import jsonable  # noqa: E402  (單一真相來源)
