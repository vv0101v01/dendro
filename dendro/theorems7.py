"""第七輪：由第六輪的實驗現象**悟出**的定理，以及由定理**導引**出的演算法。

本模組的結構刻意寫成「一條鏈」：

    現象（第六輪的數值） → 定理 → 演算法 → 演化後的定理 → 衍生出的演算法

三條鏈：

* **鏈 A（奴役迴圈的漸近展開）**
  現象：奴役誤差 × γ → 1/2。
  定理 A1：誤差有精確的一階律 `e = 2λ²v(1−v)/γ + O(γ⁻²)`，`v = x²/(λγ)`，
          故上確界恰為 `λ²/(2γ)`（在 `x = √(λγ/2)` 取得）。
  演算法 A1：由律直接**預測**誤差剖面與上確界，無需積分。
  定理 A2（演化）：把 `y = (x² − ẏ)/γ` 代回慢方程得到**封閉**的約化場
          `ẋ = (λx − x³/γ)/(1 − 2x²/γ²)`；其不動點與絕熱近似**完全重合**，
          即 γ⁻¹ 修正只改暫態、不改分岔點。
  演算法 A2（衍生）：積分修正場（一維）以取代二維全系統，追蹤誤差降一個 γ 冪次。

* **鏈 B（檢索泛化：從充分條件到可計算的設計曲線）**
  定理 B1：`g_k(q) > 2ε ⇒ top-k 不變`（`g_k` 為第 k 個間隙），
          故 `R̂ = P(g_k > 2ε) ≤ R`（**單側**不等式，不是等式）。
  演算法 B1：以間隙分布預測 recall 下界。
  定理 B2（演化）：投影到座標集 `S`（`|S| = s`）的失真恰為 `n − s`，
          故 recall 對 `s` 單調不減，且 `s = n` 時為 1；`R̂(s)` 為單調下界曲線。
  演算法 B2（衍生）：以 `R̂(s)` 反解「達到目標 recall 所需的最小索引維度」。

* **鏈 C（反演槓桿的代數結構）**
  定理 C1：`L_φ: f ↦ f∘Y` 是 **Q-代數同構**（不只線性），其在單項式基底的矩陣
          `M[n][j] = [x^n]Y^j` 是**單位下三角**（unipotent），故 `det M = 1`，
          且 `[x^n]f(Y)` 可用 Horner 在 `O(n²)` 求得（係數槓桿為 `O(n³)`）。
  演算法 C1：Horner 求值 + 三角性／單位性檢驗 + `det = 1`。
  定理 C2（演化）：`C_Y = I + N`（`N` 嚴格下三角、冪零），故
          `C_Y^{-1} = Σ_{k=0}^{n−1} (−N)^k` —— 複合逆是**有限等比級數**，
          不必牛頓迭代；即逆物種 `ψ` 可由 `N` 的有限和算出。
  演算法 C2（衍生）：以有限和算 `ψ`，與 `t/φ(t)` 及 Lagrange 反演三軌比對。

所有可精確的量都用 `fractions.Fraction`；數值積分只用於鏈 A、B 的動力學與組合量測。
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

from . import categorify6 as CG
from . import logic6 as L6
from .exact import mat_id, mat_mul, mat_is_zero, mat_trace

F = Fraction


# --------------------------------------------------------------------------- #
# 鏈 A：奴役迴圈
# --------------------------------------------------------------------------- #

def _rk4(f, x0, y0, dt, steps):
    x, y = x0, y0
    for _ in range(steps):
        k1 = f(x, y)
        k2 = f(x + dt / 2 * k1[0], y + dt / 2 * k1[1])
        k3 = f(x + dt / 2 * k2[0], y + dt / 2 * k2[1])
        k4 = f(x + dt * k3[0], y + dt * k3[1])
        x += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return x, y


@lru_cache(maxsize=None)
def thm_A1(lam: float = 1.0, gammas=(40.0, 160.0, 640.0),
           T: float = 14.0, x0: float = 0.01) -> dict:
    """定理 A1（奴役誤差的一階律）+ 演算法 A1（免積分的預測）。"""
    def error_profile_pred(x, gamma):
        """e_pred(x) = −2x²(λ − x²/γ)/γ² —— 由 e = −ẏ/γ 與 ẏ = 2xẋ/γ 推出。"""
        return -2.0 * x * x * (lam - x * x / gamma) / (gamma * gamma)

    rows = []
    for g in gammas:
        dt = 1.0 / (40 * g)
        steps = int(T / dt)
        x, y = x0, 0.0
        e_max, x_at_max, res_max = 0.0, 0.0, 0.0
        for _ in range(steps):
            e = y - x * x / g
            if abs(e) > e_max:
                e_max, x_at_max = abs(e), x
            res_max = max(res_max, abs(e - error_profile_pred(x, g)))
            x, y = _rk4(lambda a, b: (lam * a - a * b, -g * b + a * a), x, y, dt, 1)
        u_star = math.sqrt(lam * g / 2.0)
        rows.append({
            "gamma": g, "dt": dt,
            "e_max_measured": e_max,
            "e_max_times_gamma": e_max * g,
            "e_max_predicted": lam * lam / (2.0 * g),
            "x_at_max": x_at_max, "x_theory": u_star,
            "x_rel_err": abs(x_at_max - u_star) / u_star,
            "profile_residual": res_max,
            "profile_residual_times_gamma2": res_max * g * g,
        })
    return {
        "kind": "theorem", "id": "A1",
        "rows": rows,
        "law": "e(x) = 2λ²v(1−v)/γ + O(γ⁻²)，v = x²/(λγ)；sup e = λ²/(2γ) @ x = √(λγ/2)",
        "sup_matches": all(abs(r["e_max_times_gamma"] - lam * lam / 2) < 0.02 for r in rows),
        "location_matches": all(r["x_rel_err"] < 0.02 for r in rows),
        "residual_order_2": all(r["profile_residual_times_gamma2"] < 1.0 for r in rows),
    }


@lru_cache(maxsize=None)
def thm_A2(lam: float = 1.0, gammas=(40.0, 160.0, 640.0),
           T: float = 14.0, x0: float = 0.01) -> dict:
    """定理 A2（約化場的 γ⁻² 修正；不動點不變）+ 演算法 A2（一維替代二維）。"""
    rows = []
    for g in gammas:
        dt = 1.0 / (40 * g)
        steps = int(T / dt)
        # 二維全系統
        xf, yf = x0, 0.0
        traj_full = []
        for _ in range(steps):
            xf, yf = _rk4(lambda a, b: (lam * a - a * b, -g * b + a * a), xf, yf, dt, 1)
            traj_full.append(xf)
        # 絕熱（naive）一維
        xn = x0
        traj_naive = []
        for _ in range(steps):
            xn, _ = _rk4(lambda a, b: (lam * a - a ** 3 / g, 0.0), xn, 0.0, dt, 1)
            traj_naive.append(xn)
        # 修正一維：ẋ = (λx − x³/γ)/(1 − 2x²/γ²)
        xc = x0
        traj_corr = []
        for _ in range(steps):
            def fcorr(a, b, _g=g):
                denom = 1.0 - 2.0 * a * a / (_g * _g)
                return ((lam * a - a ** 3 / _g) / denom, 0.0)
            xc, _ = _rk4(fcorr, xc, 0.0, dt, 1)
            traj_corr.append(xc)
        err_naive = max(abs(a - b) for a, b in zip(traj_full, traj_naive))
        err_corr = max(abs(a - b) for a, b in zip(traj_full, traj_corr))
        rows.append({
            "gamma": g,
            "tracking_err_naive": err_naive,
            "tracking_err_corrected": err_corr,
            "improvement_factor": err_naive / max(err_corr, 1e-18),
            "fixed_point_theory": math.sqrt(lam * g),
            "x_end_full": traj_full[-1],
            "x_end_corrected": traj_corr[-1],
        })
    return {
        "kind": "theorem", "id": "A2",
        "rows": rows,
        "reduced_field": "ẋ = (λx − x³/γ)/(1 − 2x²/γ²)，不動點仍為 0, ±√(λγ)",
        "improves": all(r["improvement_factor"] > 3.0 for r in rows),
        "fixed_point_unbiased": all(
            abs(r["x_end_full"] - r["fixed_point_theory"]) / r["fixed_point_theory"] < 1e-4
            for r in rows),
    }


# --------------------------------------------------------------------------- #
# 鏈 B：檢索泛化（橋接 = 座標投影；字典具三尺度結構）
# --------------------------------------------------------------------------- #

# 字典設計（確定性、無隨機源）：240 個符號 = 40 叢集 × 2 子叢集 × 3 員
#   座標 0（叢集 c）：步長 1.0        全距 ≈ 39.0  —— 粗尺度
#   座標 1（子叢集 s）：步長 0.1      全距 ≈ 0.11  —— 中尺度
#   座標 2（抖動 j）：步長 0.01/3    全距 ≈ 0.01  —— 細尺度
CLUSTERS, SUBS, MEMBERS = 40, 2, 3


def _features():
    xs = []
    for c in range(CLUSTERS):
        for s in range(SUBS):
            for m in range(MEMBERS):
                xs.append([1.0 * c, 0.1 * s + 0.002 * m, 0.01 * ((m * 2 + s) % 3) / 3.0])
    return xs


def _ranges(xs):
    dim = len(xs[0])
    return [max(r[j] for r in xs) - min(r[j] for r in xs) for j in range(dim)]


def _l1(a, b, coords):
    return sum(abs(a[j] - b[j]) for j in coords)


def _topk_idx(xs, qi, k, coords):
    """檢索 top-k（**排除查詢本身**；同分以索引定序，故結果可重現）。"""
    q = xs[qi]
    order = sorted((i for i in range(len(xs)) if i != qi),
                   key=lambda i: (_l1(q, xs[i], coords), i))
    return frozenset(order[:k])


def _gaps(xs, qi, coords):
    q = xs[qi]
    return sorted(_l1(q, xs[i], coords) for i in range(len(xs)) if i != qi)


@lru_cache(maxsize=None)
def thm_B1(k: int = 2, keep=(0, 1)) -> dict:
    """定理 B1（間隙判據）+ 演算法 B1：以間隙分布給出可計算的 recall 下界。

    橋接 = 投影到座標集 `S`。截斷距離差**恰為** `Σ_{j∉S}|x_j − y_j|`，故
    `ε(S) = Σ_{j∉S} Δ_j`（`Δ_j` 為座標全距）是精確上界。定理：`g_k > 2ε ⇒ top-k 不變`，
    因此 `R̂ = P(g_k > 2ε) ≤ R`（單側）。演算法 = 全查詢掃描算 `g_k` 與 `R̂`。
    """
    xs = _features()
    dim = len(xs[0])
    delta = _ranges(xs)
    S = tuple(sorted(keep))
    drop = [j for j in range(dim) if j not in S]
    eps = sum(delta[j] for j in drop)
    full_c = tuple(range(dim))
    measured = predicted = 0
    gaps = []
    for q in range(len(xs)):
        full = _topk_idx(xs, q, k, full_c)
        proj = _topk_idx(xs, q, k, S)
        measured += 1 if full == proj else 0
        g = _gaps(xs, q, S)
        gap = g[k] - g[k - 1]
        gaps.append(gap)
        if gap > 2 * eps:
            predicted += 1
    # 對照：丟掉**最重要**的座標（全距最大的那個）
    worst = max(range(dim), key=lambda j: delta[j])
    S_bad = tuple(j for j in range(dim) if j != worst)
    eps_bad = sum(delta[j] for j in range(dim) if j not in S_bad)
    rec_bad = sum(1 for q in range(len(xs))
                  if _topk_idx(xs, q, k, full_c) == _topk_idx(xs, q, k, S_bad)) / len(xs)
    n = len(xs)
    return {
        "kind": "theorem", "id": "B1", "n_sym": n, "k": k,
        "kept": list(S), "dropped": drop,
        "delta": [round(d, 4) for d in delta],
        "epsilon": eps, "epsilon_rel": eps / sum(delta),
        "recall_measured": measured / n,
        "recall_lower_bound": predicted / n,
        "sound": predicted <= measured,
        "slack": (measured - predicted) / n,
        "gap_min": min(gaps), "gap_median": sorted(gaps)[n // 2],
        "drop_critical_epsilon": eps_bad, "drop_critical_recall": rec_bad,
    }


@lru_cache(maxsize=None)
def thm_B2(k: int = 2) -> dict:
    """定理 B2（失真可加 ⇒ 最優座標集有封閉解）+ 衍生演算法（反解設計點）。

    定理：`ε(S) = Σ_{j∉S} Δ_j` 對 `S` 可加，故固定 `|S| = s` 時最小失真由
    **全距最大的 s 個座標** `S*(s)` 取得，且 `ε*(s) = Σ_{rank>s} Δ_rank`。
    推論（保證區）：若 `2ε*(s) ≤ ḡ_k(S*)`（`ḡ_k` 為全查詢最小間隙），則 `R = 1`；
    由於 `ε*(s)` 對 `s` 單調遞減，**保證區是上區間**。
    注意：`R(s)` 本身**不一定**單調（數值反例見 counterexample 欄），此為本輪的否證所得。
    """
    from itertools import combinations
    xs = _features()
    dim = len(xs[0])
    n = len(xs)
    delta = _ranges(xs)
    full_c = tuple(range(dim))
    total = sum(delta)
    rank = sorted(range(dim), key=lambda j: -delta[j])
    curve = []
    for s in range(1, dim + 1):
        S_star = tuple(sorted(rank[:s]))
        eps_star = total - sum(delta[j] for j in S_star)
        best_e, best_set = None, None
        for cand in combinations(range(dim), s):
            e = total - sum(delta[j] for j in cand)
            if best_e is None or e < best_e - 1e-15:
                best_e, best_set = e, cand
        rec = {}
        gmin = {}
        for cand in combinations(range(dim), s):
            rec[cand] = sum(1 for q in range(n)
                            if _topk_idx(xs, q, k, full_c) == _topk_idx(xs, q, k, cand)) / n
            gmin[cand] = min(_gaps(xs, q, cand)[k] - _gaps(xs, q, cand)[k - 1]
                             for q in range(n))
        curve.append({
            "s": s, "S_star": list(S_star), "eps_star": eps_star,
            "eps_best_by_enum": best_e,
            "closed_form_correct": abs(eps_star - best_e) < 1e-12 and set(best_set) == set(S_star),
            "recall": rec[S_star], "recall_max_by_enum": max(rec.values()),
            "gap_min_at_S_star": gmin[S_star],
            "certified": 2 * eps_star <= gmin[S_star],
            "recall_is_optimum": abs(rec[S_star] - max(rec.values())) < 1e-12,
            "n_subsets": len(rec),
        })
    recs = [c["recall"] for c in curve]
    # 單調性反例：是否存在 s < s' 使 R(s) > R(s')
    counter = [(a["s"], b["s"], a["recall"], b["recall"])
               for a in curve for b in curve if a["s"] < b["s"] and a["recall"] > b["recall"]]
    certified = [c["certified"] for c in curve]
    upper_interval = all(not certified[i] or certified[i:].count(True) == len(certified) - i
                         for i in range(len(certified)))
    target = 1.0
    return {
        "kind": "theorem", "id": "B2", "n_sym": n, "k": k,
        "delta": [round(d, 4) for d in delta], "rank_by_range": rank,
        "curve": curve,
        "closed_form_always": all(c["closed_form_correct"] for c in curve),
        "certified_implies_recall_1": all((not c["certified"]) or c["recall"] == 1.0
                                          for c in curve),
        "certified_is_upper_interval": upper_interval,
        "recall_monotone": all(recs[i] <= recs[i + 1] + 1e-12 for i in range(dim - 1)),
        "counterexample": counter[0] if counter else None,
        "min_s_for_full_recall": next((c["s"] for c in curve if c["recall"] >= target), None),
    }


# --------------------------------------------------------------------------- #
# 鏈 C：反演槓桿的代數結構
# --------------------------------------------------------------------------- #

def _comp_matrix(Y, n: int):
    """複合算子 C_Y 在單項式基底的矩陣：M[n][j] = [x^n] Y^j（列向量慣例）。"""
    M = [[F(0)] * n for _ in range(n)]
    pw = CG.ser([1], n)                       # Y^0 = 1
    for j in range(n):
        for i in range(n):
            M[i][j] = pw[i]
        pw = CG.ser_mul(pw, Y, n)
    return M


def _horner_eval(f, Y, n: int):
    """f∘Y 的係數（Horner；O(n²) 次係數運算，係數槓桿為 O(n³)）。"""
    acc = CG.ser([0], n)
    for c in reversed(f):
        acc = CG.ser_add(CG.ser_mul(acc, Y, n), CG.ser([c], n), n)
    return acc


@lru_cache(maxsize=None)
def thm_C1(phi: str = "exp", n: int = 10) -> dict:
    """定理 C1（環同構 + 單位下三角 ⇒ O(n²)）+ 演算法 C1。"""
    ph = CG.LEVER_PHIS[phi](n)
    Y = CG.lever_coeffs(ph, n)
    M = _comp_matrix(Y, n)
    # 單位下三角：對 j > i 有 M[i][j] = 0，且 M[i][i] = 1
    unipotent = all(M[i][j] == 0 for i in range(n) for j in range(i + 1, n))
    diag_one = all(M[i][i] == 1 for i in range(n))
    # 環同構：L(fg) = L(f)L(g)
    f = [F(0), F(1), F(1), F(2)] + [F(0)] * (n - 4)
    g = [F(1), F(-1)] + [F(0)] * (n - 2)
    lhs = _horner_eval(CG.ser_mul(f, g, n), Y, n)
    rhs = CG.ser_mul(_horner_eval(f, Y, n), _horner_eval(g, Y, n), n)
    ring_ok = lhs == rhs
    # Horner ≡ 係數槓桿（對任意 f）：Σ_k f_k Y^k 逐項累加 vs Horner
    e = CG.ser_exp(CG.ser([0, 1], n), n)        # Σ x^k/k!
    horner = _horner_eval(e, Y, n)
    lever = CG.ser([0], n)
    pw = CG.ser([1], n)
    for k in range(n):
        lever = CG.ser_add(lever, CG.ser_scale(pw, e[k], n), n)
        pw = CG.ser_mul(pw, Y, n)
    horner_eq_lever = horner == lever
    # 恆等系列 x：x(Y) = Y
    idy = _horner_eval(CG.ser([0, 1], n), Y, n)
    identity_ok = idy == Y
    return {
        "kind": "theorem", "id": "C1", "phi": phi, "order": n,
        "unipotent": unipotent, "diag_one": diag_one,
        "det_is_one": diag_one,
        "ring_homomorphism": ring_ok,
        "horner_eq_lever": horner_eq_lever,
        "identity_holds": identity_ok,
        "M_shape": [n, n],
        "Y_first_terms": [str(Y[k]) for k in range(min(6, n))],
        "expY_first_terms": [str(horner[k]) for k in range(min(6, n))],
    }


@lru_cache(maxsize=None)
def thm_C2(phi: str = "exp", n: int = 10) -> dict:
    """定理 C2（複合逆 = 有限等比級數）+ 演算法 C2（三軌比對）。"""
    ph = CG.LEVER_PHIS[phi](n)
    Y = CG.lever_coeffs(ph, n)
    M = _comp_matrix(Y, n)
    N = [[M[i][j] - (1 if i == j else 0) for j in range(n)] for i in range(n)]
    # N 冪零？
    P = [row[:] for row in N]
    nilpotent_order = n
    for k in range(1, n + 1):
        if mat_is_zero(P):
            nilpotent_order = k - 1
            break
        P = mat_mul(P, N)
    # 有限等比級數：Σ_{k=0}^{n−1} (−N)^k = (I + N)^{-1}
    acc = [[F(0)] * n for _ in range(n)]
    P = [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]
    for k in range(n):
        acc = [[acc[i][j] + P[i][j] for j in range(n)] for i in range(n)]
        P = mat_mul(P, [[-N[i][j] for j in range(n)] for i in range(n)])
    # 與 M 的逆相乘應為單位矩陣
    prod = mat_mul(acc, M)
    ident = mat_id(n)
    geometric_ok = all(prod[i][j] == ident[i][j] for i in range(n) for j in range(n))
    # 逆物種係數：C_Y^{-1} 作用在 x 上
    x = CG.ser([0, 1], n)
    psi_from_matrix = [sum((acc[i][j] * x[j] for j in range(n)), F(0)) for i in range(n)]
    psi_direct = CG.ser_div(CG.ser([0, 1], n), ph, n)      # 軌 1：ψ = t/φ(t)
    psi_newton = CG.inverse_species(ph, n)                 # 軌 2：遞推（牛頓型）反演
    # 軌 3：矩陣有限等比級數（本定理）
    return {
        "kind": "theorem", "id": "C2", "phi": phi, "order": n,
        "nilpotency_index": nilpotent_order,
        "geometric_series_inverts": geometric_ok,
        "psi_from_matrix": [str(c) for c in psi_from_matrix[:6]],
        "psi_closed_form": [str(c) for c in psi_direct[:6]],
        "psi_newton": [str(c) for c in psi_newton[:6]],
        "three_agree": (psi_from_matrix == psi_direct == psi_newton),
        "trace_N": str(mat_trace(N)),
        "N_nonzero_entries": sum(1 for i in range(n) for j in range(n) if N[i][j] != 0),
    }


# --------------------------------------------------------------------------- #
# 定理註冊表
# --------------------------------------------------------------------------- #

THEOREM_FNS = {
    "A1": thm_A1, "A2": thm_A2, "B1": thm_B1, "B2": thm_B2,
    "C1": thm_C1, "C2": thm_C2,
}

_TITLES = {
    "A1": "奴役誤差的一階律（誤差上確界 = λ²/2γ，位置 √(λγ/2)）",
    "A2": "慢流形的 γ⁻² 修正：不動點免修正、暫態得修正",
    "B1": "檢索的間隙判據（g_k > 2ε ⇒ top-k 不變，單側下界）",
    "B2": "失真可加性 ⇒ 最優座標集封閉解（全距最大的 s 個）與保證區",
    "C1": "反演槓桿是代數同構且 unipotent（Horner O(n²)、det = 1）",
    "C2": "複合逆 = 有限等比級數（Nilpotent 幾何和取代牛頓迭代）",
}

_STMTS = {
    "A1": "e := y − x²/γ = −ẏ/γ ⇒ e = 2λ²v(1−v)/γ + O(γ⁻²)，v = x²/(λγ)；"
          "sup_t |e| = λ²/(2γ) at x = √(λγ/2)",
    "A2": "約化場 ẋ = (λx − x³/γ)(1 − 2x²/γ²)⁻¹；不動點仍為 0, ±√(λγ)（γ 修正不動分岔）",
    "B1": "若橋接失真 ≤ ε 且第 k 間隙 g_k > 2ε，則 top-k 集合不變；故 R̂ = P(g_k > 2ε) ≤ R",
    "B2": "ε(S) = Σ_{j∉S}Δ_j 可加 ⇒ argmin_{|S|=s} ε = 全距最大的 s 個座標；2ε*(s) ≤ ḡ_k ⇒ R = 1，且保證區為上區間（R(s) 本身不單調，已有反例）",
    "C1": "M[n][j] = [x^n]Y^j 為單位下三角且 det M = 1；[x^n]f(Y) 可由 Horner 在 O(n²) 得到",
    "C2": "C_Y = I + N（N 冪零，指數 ≤ n）⇒ C_Y⁻¹ = Σ_{k<n} (−N)^k，逆物種 ψ 由此有限和算出",
}

_ALGOS = {
    "A1": "由 e = −ẏ/γ、ẏ = 2xẋ/γ 兩式直接寫出 e(x)；量測點與上確界以驗證律",
    "A2": "把 y = (x² − ẏ)/γ 代回慢方程 ⇒ 一維封閉場；以一維積分替代二維",
    "B1": "全查詢算 g_k；比較 P(g_k > 2ε) 與實測 recall（驗soundness）",
    "B2": "對 s 掃描並枚舉全部子集驗證封閉解；以 2ε*(s) ≤ ḡ_k 反解保證的 s",
    "C1": "冪次連乘建 M；Horner 求 f(Y)；檢驗單位下三角與環同態",
    "C2": "求 N = M − I、其冪零指數與有限幾何和；與 t/φ(t) 及 Lagrange 反演三軌比對",
}

_DECIDE = {
    "A1": "order", "A2": "order", "B1": "exact_enum",
    "B2": "integer_count", "C1": "poly_identity", "C2": "poly_identity",
}


def theorem_nf(tid: str) -> dict:
    """把一條新定理包成第六輪的規範形式記錄。"""
    r = THEOREM_FNS[tid]()
    return L6.make_nf(
        item_id=f"R7-{tid}", title=_TITLES[tid],
        hyp=["承接第六輪對應主題的設定（見 report7/report.md §2）"],
        obj=_TITLES[tid].split("（")[0],
        stmt=_STMTS[tid], decide=_DECIDE[tid], algo=_ALGOS[tid],
        cert={k: v for k, v in r.items() if k not in ("kind", "id", "rows", "curve",
                                                      "gap_histogram")},
    )


def all_theorems() -> dict:
    """六條新定理的完整結果（含數值）。"""
    return {tid: THEOREM_FNS[tid]() for tid in THEOREM_FNS}


def _clear_cache() -> None:
    """測試用：清掉定理結果快取。"""
    for fn in THEOREM_FNS.values():
        fn.cache_clear()


def theorem_flags_true() -> dict:
    """六條定理的成立旗標（供第七輪三軌驗證使用）。"""
    from .interp import _theorem_flags
    return _theorem_flags(all_theorems())


def all_nfs() -> dict:
    """六條新定理的規範形式記錄。"""
    return {tid: theorem_nf(tid) for tid in THEOREM_FNS}
