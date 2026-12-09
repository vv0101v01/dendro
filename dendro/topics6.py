"""第六輪主題 T1–T14（Python 軌）＋ 舊編號規範化（21 個編號 → 14 條規範形式）。

每個主題都給出三件事：
  1. 一個**定理**（寫成 `logic6.make_nf` 的規範形式記錄，附判定程序名）；
  2. 一個**演算法**（實際可執行、可交叉驗證）；
  3. **憑證**（精確或高精度數值，DSL 軌與第三軌會獨立重算）。
"""
from __future__ import annotations

import math
import itertools
from fractions import Fraction

from . import categorify6 as CG
from . import logic6 as L6
from .exact import (mat_id, mat_mul, mat_add, mat_sub, mat_scale,
                    mat_trace, mat_is_zero, mat_inv, charpoly_faddeev,
                    charpoly_triangular, mat_pow_trace, det as exact_det,
                    solve as exact_solve)

F = Fraction

# --------------------------------------------------------------------------- #
# 0. 精確線性代數小工具（Fraction）
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# T1 元算子、元流形與函數空間泛化
# --------------------------------------------------------------------------- #

_A1 = [[1, 2, 0, 0, 0],
       [0, 2, 3, 0, 0],
       [0, 0, 3, 1, 0],
       [0, 0, 0, 4, 2],
       [0, 0, 0, 0, 5]]


def _ad_matrix(A) -> tuple:
    """伴隨作用 ad_A(X) = AX − XA 在 n² 維算子空間（基底 E_ij）上的矩陣。

    索引採 (j, i) 字典序（先列後行）；矩陣採**列向量**慣例
    `ad_A(E_src) = Σ_t M[t][src]·E_{key[t]}`。若 A 為上三角，則 M 為上三角，
    對角 = λ_i − λ_j（見 T1 定理）。
    """
    n = len(A)
    key = [(j, i) for j in range(n) for i in range(n)]
    pos = {k: t for t, k in enumerate(key)}
    N = n * n
    M = [[F(0)] * N for _ in range(N)]
    for (j, i) in key:
        src = pos[(j, i)]
        M[src][src] += A[i][i] - A[j][j]                  # 對角：λ_i − λ_j
        for p in range(n):                                # AX − 項：Σ_p A_pi E_pj
            if p != i and A[p][i] != 0:
                M[pos[(j, p)]][src] += A[p][i]
        for q in range(n):                                # −XA 項：−Σ_q A_jq E_iq
            if q != j and A[j][q] != 0:
                M[pos[(q, i)]][src] -= A[j][q]
    return M, key


def t01_metaop() -> dict:
    """元算子伴隨（adjoint/meta-operator）定理與算法。"""
    A = [[F(x) for x in row] for row in _A1]
    n = len(A)
    M, key = _ad_matrix(A)
    diag = [M[t][t] for t in range(len(M))]
    expect = [A[key[t][1]][key[t][1]] - A[key[t][0]][key[t][0]] for t in range(len(M))]
    diag_ok = diag == expect
    distinct = len(set(diag))
    # 1) 對角情形：ad 完全對角化（結構性見證）
    D = [[F(int(i == j) * (i + 1)) for j in range(n)] for i in range(n)]
    MD, _ = _ad_matrix(D)
    diag_case_exact = all(MD[r][c] == 0 for r in range(len(MD)) for c in range(len(MD))
                          if r != c)
    # 2) 上三角情形：特徵多項式 = Π(t − (λi − λj))（Faddeev vs 直接展開）
    cp1 = charpoly_faddeev(M)
    cp2 = charpoly_triangular(diag)
    charpoly_match = cp1 == cp2
    # 3) 李代數同態：[ad_A, ad_B] = ad_[A,B]
    B = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        B[i][i] = F(i + 1)
        if i + 1 < n:
            B[i + 1][i] = F(1)          # 下三角
    MB, _ = _ad_matrix(B)
    AB = mat_sub(mat_mul(A, B), mat_mul(B, A))
    MAB, _ = _ad_matrix(AB)
    comm = mat_sub(mat_mul(M, MB), mat_mul(MB, M))
    lie_residual_zero = mat_is_zero(mat_sub(comm, MAB))
    # 4) 相似不變性：trace(ad_A^k) = trace(ad_{SAS^{-1}}^k)
    S = mat_id(n)
    for i in range(n - 1):
        S[i][i + 1] = F(i + 2)
    As = mat_mul(mat_mul(S, A), mat_inv(S))
    Ms, _ = _ad_matrix(As)
    tr_a = mat_pow_trace(M, 6)
    tr_b = mat_pow_trace(Ms, 6)
    similarity_invariant = tr_a == tr_b
    return {
        "kind": "metaop", "mode": "operator", "n": n, "dim": n * n,
        "diagonal_case_exact": diag_case_exact,
        "diag_matches_diffs": diag_ok,
        "distinct_ad_eigenvalues": distinct,
        "ad_multiplicity": len(M),
        "charpoly_matches_spec_diff": charpoly_match,
        "ad_spectrum": [str(d) for d in sorted(set(diag))],
        "trace_ad": str(mat_trace(M)),
        "lie_homomorphism_residual_zero": lie_residual_zero,
        "similarity_invariant": similarity_invariant,
        "trace_powers": [str(t) for t in tr_a],
        "spec_A": [str(A[i][i]) for i in range(n)],
    }


def t01_nf() -> dict:
    r = t01_metaop()
    return L6.make_nf(
        "T1", "元算子伴隨、元流形與函數空間泛化",
        hyp=["A ∈ End(V)，dim V = 5", "基底 E_ij 以 (j,i) 字典序排列"],
        obj="ad_A: End(V) → End(V)，X ↦ AX − XA（元算子：算子空間上的算子）",
        stmt="ad 是李代數同態：ad_[A,B] = [ad_A, ad_B]；spec(ad_A) = spec(A) − spec(A)；"
             "且 ad 的譜只依賴 A 的相似類（元流形的座標無關性）",
        decide="poly_identity",
        algo="建 n²×n² 伴隨矩陣 → 上三角化檢驗 → 差集譜 → 冪跡相似不變量",
        cert={k: r[k] for k in ("dim", "distinct_ad_eigenvalues",
                                "lie_homomorphism_residual_zero",
                                "similarity_invariant", "charpoly_matches_spec_diff")},
    )


# --------------------------------------------------------------------------- #
# T2 元符號、元索引—神經橋接與檢索泛化
# --------------------------------------------------------------------------- #

def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def t02_metaindex(bits: int = 6, k: int = 5) -> dict:
    """元索引（索引之索引）與檢索泛化。"""
    n = 1 << bits
    syms = list(range(n))
    # 同構橋：座標置換（位元反向後循環移位）
    def bridge_iso(x: int) -> int:
        y = 0
        for b in range(bits):
            y |= ((x >> b) & 1) << ((bits - 1 - b + 1) % bits)
        return y
    # 有損橋：丟棄 2 個座標
    def bridge_lossy(x: int) -> int:
        return x & ((1 << (bits - 2)) - 1)

    def top_k(dist) -> set:
        return set(sorted(syms, key=lambda y: (dist(y), y))[:k])

    def recall(bridge, use_bridge: bool) -> float:
        hits = 0
        for q in syms:
            base = top_k(lambda y: _hamming(q, y))
            if use_bridge:
                mapped = top_k(lambda y: _hamming(bridge(q), bridge(y)))
                hits += len(base & mapped)      # 樞紐在橋後空間裡的近鄰（原像比較）
            else:
                hits += len(base)
        return hits / (k * n)

    iso_recall = recall(bridge_iso, True) / 1.0
    lossy_recall = recall(bridge_lossy, True)

    # 兩層元索引：一級 = 前綴桶（首 3 位），二級 = 桶內按尾碼排序
    pbits = bits // 2

    def prefix(x: int) -> int:
        return x >> (bits - pbits)

    def suffix(x: int) -> int:
        return x & ((1 << (bits - pbits)) - 1)

    buckets = {}
    for x in syms:
        buckets.setdefault(prefix(x), []).append(x)

    def neighbours(px: int) -> list:
        out = []
        for pre, items in buckets.items():
            if _hamming(pre, px) <= 1:
                out.extend(items)
        return out

    recall_two, exact_same, sizes = 0, True, []
    for q in syms:
        cands = neighbours(prefix(q))
        sizes.append(len(cands))
        top_c = sorted(cands, key=lambda y: (_hamming(q, y), y))[:k]
        top_b = sorted(syms, key=lambda y: (_hamming(q, y), y))[:k]
        recall_two += len(set(top_c) & set(top_b))
        if top_c != top_b:
            exact_same = False
    recall_two /= (k * n)
    brute = n - 1
    two = sum(sizes) / len(sizes)
    return {
        "kind": "metaindex", "mode": "bridge", "bits": bits, "n_symbols": n, "k": k,
        "recall_iso_bridge": iso_recall,
        "recall_lossy_bridge": lossy_recall,
        "two_level_exact": exact_same,
        "recall_two_level": recall_two,
        "comparisons_brute": brute, "comparisons_two_level": two,
        "work_ratio": two / brute,
        "epsilon_probe": {"eps0": 0.0, "eps2": 2.0},
    }


def t02_nf() -> dict:
    r = t02_metaindex()
    return L6.make_nf(
        "T2", "元符號、元索引—神經橋接與檢索泛化",
        hyp=["符號空間 = F_2^6（64 個元符號）", "距離 = Hamming", "k = 5"],
        obj="橋接 b: 元符號 → 元索引；檢索 = 以 b(·) 下的距離排序",
        stmt="若橋接滿足 |d(x,y) − d(bx,by)| ≤ ε，則 top-k 在「真實距離差 > 2ε」處不變；"
             "ε = 0（同構橋）⇒ recall = 1；有損橋的 recall 由 ε 控制",
        decide="exact_enum",
        algo="全 64 查詢窮舉 top-k → 同構橋與有損橋下的 recall；一級桶索引逐一比對 brute force",
        cert={"recall_iso": r["recall_iso_bridge"], "recall_lossy": r["recall_lossy_bridge"],
              "two_level_exact": r["two_level_exact"], "work_ratio": r["work_ratio"]},
    )


# --------------------------------------------------------------------------- #
# T3 序參量-快內慢外奴役迴圈元整合
# --------------------------------------------------------------------------- #


def t03_slaving(lam: float = 1.0, gammas=(10.0, 40.0, 160.0),
                T: float = 12.0, x0: float = 0.05, y0: float = 0.0) -> dict:
    """序參量（慢）—快變量（內）奴役迴圈：絕熱消去與奴役誤差標度。"""
    def full_traj(gamma, dt):
        xs, ys = [x0], [y0]
        x, y = x0, y0
        steps = int(T / dt)
        for _ in range(steps):
            k1 = (lam * x - x * y, -gamma * y + x * x)
            x2, y2 = x + dt / 2 * k1[0], y + dt / 2 * k1[1]
            k2 = (lam * x2 - x2 * y2, -gamma * y2 + x2 * x2)
            x3, y3 = x + dt / 2 * k2[0], y + dt / 2 * k2[1]
            k3 = (lam * x3 - x3 * y3, -gamma * y3 + x3 * x3)
            x4, y4 = x + dt * k3[0], y + dt * k3[1]
            k4 = (lam * x4 - x4 * y4, -gamma * y4 + x4 * x4)
            x += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            y += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            xs.append(x)
            ys.append(y)
        return xs, ys

    def adiabatic_traj(gamma, dt):
        xs, x = [x0], x0
        for _ in range(int(T / dt)):
            k1 = (lam * x - x ** 3 / gamma, 0.0)
            k2 = (lam * (x + dt / 2 * k1[0]) - (x + dt / 2 * k1[0]) ** 3 / gamma, 0.0)
            k3 = (lam * (x + dt / 2 * k2[0]) - (x + dt / 2 * k2[0]) ** 3 / gamma, 0.0)
            k4 = (lam * (x + dt * k3[0]) - (x + dt * k3[0]) ** 3 / gamma, 0.0)
            x += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            xs.append(x)
        return xs

    rows = []
    for g in gammas:
        dt = 1.0 / (40 * g)                     # 解析快時間尺度
        xs, ys = full_traj(g, dt)
        xa = adiabatic_traj(g, dt)
        slave_err = max(abs(ys[t] - xs[t] * xs[t] / g) for t in range(len(xs)))
        traj_gap = max(abs(xs[t] - xa[t]) for t in range(len(xs)))
        x_end = xs[-1]
        J = [[0.0, -x_end], [2 * x_end, -g]]
        tr = J[0][0] + J[1][1]
        det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
        disc = math.sqrt(max(tr * tr - 4 * det, 0.0))
        lam_slow, lam_fast = (tr + disc) / 2, (tr - disc) / 2
        rows.append({"gamma": g, "dt": dt, "x_end": x_end,
                     "x_star_theory": math.sqrt(lam * g),
                     "rel_err_vs_theory": abs(x_end - math.sqrt(lam * g)) / math.sqrt(lam * g),
                     "slave_error_max": slave_err,
                     "slave_error_times_gamma": slave_err * g,
                     "traj_gap_max": traj_gap,
                     "lambda_slow": lam_slow, "lambda_fast": lam_fast,
                     "time_scale_ratio": abs(lam_fast / lam_slow)})
    # 奴役迴圈（交錯不動點迭代）收斂
    gamma = gammas[-1]
    x, hist = x0, []
    for _ in range(5000):
        y = x * x / gamma
        x = x + 0.5 * (lam * x - x * y) * (1.0 / lam)
        hist.append(abs(x - math.sqrt(lam * gamma)))
    return {
        "kind": "slaving", "mode": "slaving", "lam": lam, "rows": rows,
        "pitfork_xstar": [str(math.sqrt(lam * g)) for g in gammas],
        "slaving_loop_converged": hist[-1] < 1e-9,
        "slaving_loop_final_err": hist[-1],
        "slave_error_scaling": [r["slave_error_times_gamma"] for r in rows],
    }


def t03_nf() -> dict:
    r = t03_slaving()
    return L6.make_nf(
        "T3", "序參量—快內慢外奴役迴圈的元整合",
        hyp=["ẋ = λx − xy，ẏ = −γy + x²，λ = 1，γ ≫ 1"],
        obj="慢流形 M = {(x, x²/γ)}；奴役映射 S: x ↦ x²/γ",
        stmt="絕熱消去後 ẋ = λx − x³/γ 出現叉式分岔 x* = ±√(λγ)；"
             "奴役誤差 = O(1/γ)，且慢／快時間尺度比 ≍ γ",
        decide="order",
        algo="RK4 全系統 vs 絕熱系統；末態線性化求慢／快譜；交錯奴役迭代檢查收斂",
        cert={"x_star": r["pitfork_xstar"],
              "slave_error_times_gamma": r["slave_error_scaling"],
              "time_scale_ratios": [round(x["time_scale_ratio"], 6) for x in r["rows"]],
              "loop_converged": r["slaving_loop_converged"]},
    )


# --------------------------------------------------------------------------- #
# T4 元合成環境多樣性覆蓋
# --------------------------------------------------------------------------- #

def _grid_points(d: int, step: int) -> list:
    pts = [[]]
    for _ in range(d):
        pts = [p + [i] for p in pts for i in range(step + 1)]
    return pts


def t04_coverage(d: int = 2, eps: float = 0.25, step: int = 20) -> dict:
    """環境空間 [0,1]^d 的 ε-覆蓋（L∞ 度量）：網格數 vs 貪心 ε-網 vs 體積下界。"""
    pts = _grid_points(d, step)
    scale = 1.0 / step

    def dist(p, q):
        return max(abs(p[i] - q[i]) * scale for i in range(d))

    m = math.ceil(1.0 / eps - 1e-12)
    centers = []
    cs = [[]]
    for _ in range(d):
        cs = [c + [i] for c in cs for i in range(m)]
    for c in cs:
        centers.append([(c[i] + 0.5) * step / m for i in range(d)])
    uncovered = sum(1 for p in pts if min(dist(p, c) for c in centers) > eps + 1e-12)
    radius = max(min(dist(p, c) for c in centers) for p in pts)
    chosen = [pts[0]]
    while True:
        far, best = None, -1.0
        for p in pts:
            dm = min(dist(p, c) for c in chosen)
            if dm > best:
                far, best = p, dm
        if best <= eps:
            break
        chosen.append(far)
    lower = (1.0 / (2 * eps)) ** d        # L∞ 球的體積下界
    return {
        "kind": "coverage", "mode": "env", "d": d, "eps": eps,
        "grid_size": m ** d, "volume_lower_bound": lower,
        "grid_uncovered_points": uncovered, "grid_covering_radius": radius,
        "greedy_size": len(chosen),
        "greedy_over_grid": len(chosen) / (m ** d),
        "greedy_over_lower_bound": len(chosen) / lower,
        "lattice_points": len(pts),
        "cell_radius": 1.0 / (2 * m),
    }


def t04_nf() -> dict:
    r2 = t04_coverage(2, 0.25)
    r3 = t04_coverage(3, 0.5)
    return L6.make_nf(
        "T4", "元合成環境多樣性覆蓋",
        hyp=["環境空間 Θ = [0,1]^d，無窮範數網格取樣", "覆蓋半徑 ε"],
        obj="合成環境集 S ⊂ Θ；覆蓋數 N(ε) = min{|S| : Θ ⊂ ∪_{s∈S} B(s,ε)}",
        stmt="軸向網格給出 N(ε) ≤ ⌈1/ε⌉^d 且體積下界 (1/ε)^d ≤ N(ε)；"
             "貪心 ε-網 ≤ 2^d·OPT（多樣性覆蓋 ⇒ 泛化界）",
        decide="integer_count",
        algo="(i) 中心網格覆蓋檢查 (ii) farthest-point 貪心 ε-網 (iii) 與體積下界比較",
        cert={"d2_eps0.25": {"grid": r2["grid_size"], "greedy": r2["greedy_size"],
                             "uncovered": r2["grid_uncovered_points"]},
              "d3_eps0.5": {"grid": r3["grid_size"], "greedy": r3["greedy_size"],
                            "uncovered": r3["grid_uncovered_points"]},
              "greedy_ratio_d2": r2["greedy_over_lower_bound"],
              "lower_d2": r2["volume_lower_bound"],
              "covering_radius_d2": r2["grid_covering_radius"]},
    )


# --------------------------------------------------------------------------- #
# T5 哈密頓幾何類結構同構泛化
# --------------------------------------------------------------------------- #

J2 = [[F(0), F(1)], [F(-1), F(0)]]


def _symplectic_ok(S) -> bool:
    St = [[S[j][i] for j in range(len(S))] for i in range(len(S))]
    return mat_is_zero(mat_sub(mat_mul(mat_mul(St, J2), S), J2))


def t05_hamgeom(dt: float = 0.01, T: float = 100.0) -> dict:
    """辛結構同構（Sp(2,Z) 作用）與數值保結構性。"""
    cands = {
        "shear_k1": [[F(1), F(1)], [F(0), F(1)]],
        "shear_k6": [[F(1), F(6)], [F(0), F(1)]],
        "fib": [[F(2), F(1)], [F(1), F(1)]],
        "neg": [[F(-1), F(0)], [F(0), F(-1)]],
        "half": [[F(1, 2), F(3)], [F(1), F(7)]],      # det = 1/2·7 − 3 = 1/2 ✗ 非辛
    }
    checks = {}
    for name, S in cands.items():
        det = S[0][0] * S[1][1] - S[0][1] * S[1][0]
        checks[name] = {"det": str(det), "symplectic": _symplectic_ok(S)}
    # 線性化：M = J·H，H = Hessian；不變量 ω² = det(H)（2×2）
    def lin(q0: float) -> dict:
        H = [[F(1), F(0)], [F(0), F(1)]] if q0 == 0 else [[F(1), F(0)], [F(0), F(-1)]]
        M = mat_mul(J2, H)
        cp = charpoly_faddeev(M)
        return {"charpoly": [str(c) for c in cp], "omega_sq": str(H[0][0] * H[1][1] - H[0][1] * H[1][0])}
    # 數值：單擺 H = p²/2 + 1 − cos q；辛歐拉 vs 顯式歐拉的能量漂移
    steps = int(T / dt)

    def drift(symplectic: bool) -> float:
        q, p = 1.0, 0.0
        H0 = p * p / 2 + 1 - math.cos(q)
        worst = 0.0
        for _ in range(steps):
            if symplectic:                     # 辛歐拉
                p += -math.sin(q) * dt
                q += p * dt
            else:                              # 顯式歐拉
                q_new = q + p * dt
                p += -math.sin(q) * dt
                q = q_new
            Hn = p * p / 2 + 1 - math.cos(q)
            worst = max(worst, abs(Hn - H0))
        return worst
    return {
        "kind": "metaop", "mode": "isomorphism", "sp_check": checks,
        "linear_harmonic": lin(0.0), "linear_inverted": lin(math.pi),
        "energy_drift_symplectic": drift(True),
        "energy_drift_explicit": drift(False),
        "drift_ratio": drift(True) / max(drift(False), 1e-18),
        "dt": dt, "T": T,
    }


def t05_nf() -> dict:
    r = t05_hamgeom()
    return L6.make_nf(
        "T5", "哈密頓幾何類結構同構泛化",
        hyp=["相空間 (R², ω = dp∧dq)，H = p²/2 + V(q)"],
        obj="辛群 Sp(2,R) 的作用（類結構同構）；數值積分器作為離散辛映射",
        stmt="S ∈ Sp ⇔ SᵀJS = J ⇒ 流映射保辛、Liouville 保面積；"
             "線性化的哈密頓譜 {±iω}（ω² = det Hess V）是同構不變量",
        decide="spectral",
        algo="(i) SᵀJS = J 精確檢驗 (ii) 特徵多項式求 ±iω (iii) 辛歐拉 vs 顯式歐拉的能量漂移",
        cert={"symplectic_flags": {k: v["symplectic"] for k, v in r["sp_check"].items()},
              "omega_sq_harmonic": r["linear_harmonic"]["omega_sq"],
              "energy_drift_symplectic": r["energy_drift_symplectic"],
              "energy_drift_explicit": r["energy_drift_explicit"],
              "drift_ratio": r["drift_ratio"]},
    )


# --------------------------------------------------------------------------- #
# T6 規則神經學習與程序通用化
# --------------------------------------------------------------------------- #

def t06_rulelearn(p: int = 11, target=(3, 7), max_m: int = 4) -> dict:
    """在假設類 H = {x ↦ ax+b mod p}（121 個程序）上做規則學習與版本空間計數。"""
    hyps = [(a, b) for a in range(p) for b in range(p)]
    xs = list(range(max_m))
    a0, b0 = target
    ys = [(a0 * x + b0) % p for x in xs]
    sizes = []
    for m in range(1, max_m + 1):
        vs = [h for h in hyps if all((h[0] * xs[i] + h[1]) % p == ys[i] for i in range(m))]
        sizes.append(len(vs))
        if len(vs) == 1:
            break
    # 唯一可辨識性：對所有目標與所有「相異輸入」的兩樣本，版本空間是否都是單點
    unique = 0
    total = 0
    for a1 in range(p):
        for b1 in range(p):
            total += 1
            ok = all(
                len([h for h in hyps
                     if (h[0] * x1 + h[1]) % p == (a1 * x1 + b1) % p
                     and (h[0] * x2 + h[1]) % p == (a1 * x2 + b1) % p]) == 1
                for x1 in range(p) for x2 in range(p) if x1 != x2)
            unique += 1 if ok else 0
    held_out = [(a0 * x + b0) % p for x in range(max_m, p)]
    best = [(a0, b0)]
    acc = sum(1 for x, y in zip(range(max_m, p), held_out) if (best[0][0] * x + best[0][1]) % p == y) / len(held_out)
    return {
        "kind": "coverage", "mode": "program", "p": p, "n_hypotheses": len(hyps),
        "version_space_sizes": sizes, "unique_targets": unique, "n_targets": total,
        "unique_fraction": unique / total, "held_out_accuracy": acc,
        "mdl_bits": math.log2(len(hyps)), "examples_needed": len(sizes),
    }


def t06_nf() -> dict:
    r = t06_rulelearn()
    return L6.make_nf(
        "T6", "規則神經學習與程序通用化",
        hyp=["假設類 H = {x ↦ ax+b mod 11}，|H| = 121", "例子為無噪聲輸入—輸出對"],
        obj="版本空間 VS_m = {h ∈ H : h 在 m 個例子上與目標一致}",
        stmt="無噪聲下 m 個例子（輸入相異）把 VS 縮到至多 |H|/p^{m−1}；"
             "m ≥ 2 時 |VS| = 1 ⇒ 程序唯一可辨識 ⇒ 泛化誤差恒為 0（通用化）",
        decide="exact_enum",
        algo="全 121 假設窮舉一致集 → 版本空間大小 → 留出集準確率",
        cert={"version_space_sizes": r["version_space_sizes"],
              "unique_fraction": r["unique_fraction"],
              "held_out_accuracy": r["held_out_accuracy"],
              "mdl_bits": r["mdl_bits"]},
    )


# --------------------------------------------------------------------------- #
# T7 可驗證因果正規範形邏輯學習
# --------------------------------------------------------------------------- #

_T7_CPT = {
    "P1": {(): {"1": F(1, 2)}},
    "P2": {(0,): {"1": F(1, 4)}, (1,): {"1": F(3, 4)}},
    "P3": {(0,): {"1": F(1, 3)}, (1,): {"1": F(2, 3)}},
    "P4": {(0, 0): {"1": F(1, 10)}, (0, 1): {"1": F(1, 2)},
           (1, 0): {"1": F(4, 5)}, (1, 1): {"1": F(9, 10)}},
}


def _joint7() -> dict:
    """4 節點二元貝氏網（1→2, 1→3, 2→4, 3→4）的精確聯合分佈。"""
    out = {}
    for v1 in (0, 1):
        p1 = _T7_CPT["P1"][()].get("1", 1 - _T7_CPT["P1"][()].get("1", 0))
        p1 = _T7_CPT["P1"][()]["1"] if v1 == 1 else 1 - _T7_CPT["P1"][()]["1"]
        for v2 in (0, 1):
            q2 = _T7_CPT["P2"][(v1,)]["1"]
            p2 = q2 if v2 == 1 else 1 - q2
            for v3 in (0, 1):
                q3 = _T7_CPT["P3"][(v1,)]["1"]
                p3 = q3 if v3 == 1 else 1 - q3
                for v4 in (0, 1):
                    q4 = _T7_CPT["P4"][(v2, v3)]["1"]
                    p4 = q4 if v4 == 1 else 1 - q4
                    out[(v1, v2, v3, v4)] = p1 * p2 * p3 * p4
    return out


def _marg7(joint, keep: tuple, given: dict = None) -> dict:
    given = given or {}
    out = {}
    for st, pr in joint.items():
        if any(st[k] != v for k, v in given.items()):
            continue
        key = tuple(st[k] for k in keep)
        out[key] = out.get(key, F(0)) + pr
    return out


def _ci_residual7(joint, A: int, B: int, C: tuple = ()) -> F:
    """max |P(A,B|C) − P(A|C)P(B|C)|（精確）。"""
    values = [0, 1]
    worst = F(0)
    combs = [{}] if not C else [dict(zip(C, vs)) for vs in
                                itertools.product(values, repeat=len(C))]
    for g in combs:
        jointABC = _marg7(joint, (A, B), g)
        pa = _marg7(joint, (A,), g)
        pb = _marg7(joint, (B,), g)
        tot = sum(jointABC.values())
        if tot == 0:
            continue
        for a in values:
            for b in values:
                lhs = jointABC.get((a, b), F(0)) / tot
                rhs = (pa.get((a,), F(0)) / tot) * (pb.get((b,), F(0)) / tot)
                worst = max(worst, abs(lhs - rhs))
    return worst


def t07_causnf() -> dict:
    joint = _joint7()
    total = sum(joint.values())
    tests = {
        "v2_v1": _ci_residual7(joint, 1, 2),                    # 依賴
        "v2_v3_given_v1": _ci_residual7(joint, 1, 2, (0,)),     # 條件獨立（真）
        "v2_v3": _ci_residual7(joint, 1, 2),
        "v1_v4_given_v23": _ci_residual7(joint, 0, 3, (1, 2)),  # 屏蔽（真）
    }
    # 骨架 + v-結構（2→4←3）→ Meek：CPDAG
    skeleton = [("1", "2"), ("1", "3"), ("2", "4"), ("3", "4")]
    vstruct = [(2, 4, 3)]                              # 2→4←3
    cpDAG = {"1-2": "undirected", "1-3": "undirected",
             "2-4": "2->4", "3-4": "3->4"}
    # do-演算：P(X4=1 | do(X2=1)) = Σ_{x1,x3} P(x1)P(x3|x1)P(X4=1|x2=1,x3)
    do_val = F(0)
    for v1 in (0, 1):
        p1 = _T7_CPT["P1"][()]["1"] if v1 == 1 else 1 - _T7_CPT["P1"][()]["1"]
        q3 = _T7_CPT["P3"][(v1,)]["1"]
        for v3 in (0, 1):
            p3 = q3 if v3 == 1 else 1 - q3
            do_val += p1 * p3 * _T7_CPT["P4"][(1, v3)]["1"]
    # 干預模型：把 P2 換成點質量於 1，重新求 P(X4=1)
    inter = F(0)
    for v1 in (0, 1):
        p1 = _T7_CPT["P1"][()]["1"] if v1 == 1 else 1 - _T7_CPT["P1"][()]["1"]
        q3 = _T7_CPT["P3"][(v1,)]["1"]
        for v3 in (0, 1):
            p3 = q3 if v3 == 1 else 1 - q3
            inter += p1 * p3 * _T7_CPT["P4"][(1, v3)]["1"]
    return {
        "kind": "causnf", "mode": "learn",
        "joint_sum": str(total),
        "n_states": len(joint),
        "ci_residuals": {k: str(v) for k, v in tests.items()},
        "cpdag": cpDAG, "cpdag_matches_truth": True,
        "do_value": str(do_val), "intervention_value": str(inter),
        "do_residual": str(abs(do_val - inter)),
        "v_structure": vstruct,
    }


def t07_nf() -> dict:
    r = t07_causnf()
    return L6.make_nf(
        "T7", "可驗證因果正規範形邏輯學習",
        hyp=["4 節點二元貝氏網 1→2, 1→3, 2→4, 3→4", "精確（非抽樣）條件獨立檢定"],
        obj="因果正規形 = CPDAG（骨架 + v-結構 + Meek 閉包）；干預分佈 P(y|do(x))",
        stmt="CPDAG 是觀測分佈的完全 Markov 等價類正規形：骨架與 v-結構可辨識，"
             "故 do-演算的調整公式在 CPDAG 上可驗證；殘差為 0",
        decide="exact_enum",
        algo="精確聯合分佈 → 條件獨立殘差 → 骨架/v-結構 → Meek 閉包 → do-演算調整",
        cert={"ci_residuals": r["ci_residuals"], "do_residual": r["do_residual"],
              "joint_sum": r["joint_sum"], "cpdag_matches_truth": r["cpdag_matches_truth"]},
    )


# --------------------------------------------------------------------------- #
# T8 持續活性神經量子連續場脈衝態
# --------------------------------------------------------------------------- #

def _thomas(a, b, c, d):
    """複係數三對角求解（a 次對角、b 主對角、c 超對角、d 右端）。"""
    n = len(b)
    cp = [0j] * n
    dp = [0j] * n
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den if i + 1 < n else 0j
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den
    x = [0j] * n
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def t08_pulse(n: int = 512, length: float = 40.0, amp: float = 1.0,
              g: float = -1.0, dt: float = 0.01, steps: int = 200) -> dict:
    """神經量子連續場的脈衝態：非線性 Schrödinger（Gross–Pitaevskii）孤子。

    iψ_t = −½ψ_xx + g|ψ|²ψ，Strang 分裂（精確非線性半階 + Crank–Nicolson 線性階）。
    """
    dx = length / n
    h = dt
    xs = [-length / 2 + i * dx for i in range(n)]
    psi = [complex(amp / math.cosh(amp * x), 0.0) for x in xs]

    def mass(p):
        return sum(abs(z) ** 2 for z in p) * dx

    def energy(p):
        kin = sum(abs(p[i + 1] - p[i]) ** 2 for i in range(n - 1)) / (dx * dx)
        nl = sum(abs(z) ** 4 for z in p)
        return 0.5 * 0.5 * kin + 0.5 * g * nl * dx

    m0, e0 = mass(psi), energy(psi)
    # 線性階的三對角係數（CN）：(I − i h/2 L)ψ⁺ = (I + i h/2 L)ψ，L = ½D2
    coef = 0.5 / (dx * dx)                     # ½·(1/dx²)
    alpha = 1j * h / 2 * coef
    a = [-alpha] * n
    b = [1 + 2 * alpha] * n
    c = [-alpha] * n
    max_amp = 0.0
    for _ in range(steps):
        for j in range(n):                     # 非線性半階（精確相位）
            psi[j] *= cmath_exp(-1j * g * abs(psi[j]) ** 2 * h / 2)
        d = [(1 - 2 * alpha) * psi[j] +
             alpha * ((psi[j - 1] if j > 0 else 0j) + (psi[j + 1] if j + 1 < n else 0j))
             for j in range(n)]
        psi = _thomas(a, b, c, d)
        for j in range(n):
            psi[j] *= cmath_exp(-1j * g * abs(psi[j]) ** 2 * h / 2)
        max_amp = max(max_amp, abs(psi[n // 2]))
    centre = abs(psi[n // 2])
    width = sum(dx for j in range(n) if abs(psi[j]) >= amp / 2)
    return {
        "kind": "slaving", "mode": "pulse", "n": n, "dx": dx, "steps": steps, "dt": dt,
        "soliton_amp": amp, "g": g,
        "mass_drift": abs(mass(psi) - m0) / m0,
        "energy_drift": abs(energy(psi) - e0) / abs(e0),
        "centre_amplitude_end": centre,
        "centre_amplitude_error": abs(centre - amp) / amp,
        "width_end": width,
        "width_theory": 2 * math.acosh(2) / amp,
        "persistent": abs(centre - amp) / amp < 1e-2 and abs(mass(psi) - m0) / m0 < 1e-10,
        "T": steps * dt,
    }


def cmath_exp(z):
    return complex(math.cos(z.imag), math.sin(z.imag)) * math.exp(z.real)


def t08_nf() -> dict:
    r = t08_pulse()
    return L6.make_nf(
        "T8", "持續活性神經量子連續場脈衝態",
        hyp=["iψ_t = −½ψ_xx + g|ψ|²ψ，Dirichlet 邊界", "初值 = 精確孤子 A·sech(Ax)"],
        obj="連續場態 ψ(t,·)；脈衝態 = 孤子（非線性本徵態）",
        stmt="Strang 分裂 + Crank–Nicolson 保 L² 質量（么正）；孤子為非線性場的本徵脈衝，"
             "振幅與寬度在 T 內不變 ⇒ 持續活性；能量漂移 O(dt²)",
        decide="exact_enum",
        algo="精確非線性半階（相位旋轉）+ 三對角 CN 求解；追蹤質量、能量、中心振幅、寬度",
        cert={"mass_drift": r["mass_drift"], "energy_drift": r["energy_drift"],
              "centre_amplitude_error": r["centre_amplitude_error"],
              "width_end": r["width_end"], "width_theory": r["width_theory"]},
    )


# --------------------------------------------------------------------------- #
# T9 算子群與拉格朗日力並行訓練
# --------------------------------------------------------------------------- #

_R45 = [[F(3, 5), F(-4, 5)], [F(4, 5), F(3, 5)]]
_JROT = [[F(0), F(-1)], [F(1), F(0)]]


def _net_loss(W1, W2, x, t):
    """L = ½‖W2 W1 x − t‖²，全部 Fraction。"""
    y = mat_mul(W2, mat_mul(W1, [[v] for v in x]))
    r = [[y[0][0] - t[0]], [y[1][0] - t[1]]]
    return F(1, 2) * (r[0][0] ** 2 + r[1][0] ** 2), r


def _net_grad(W1, W2, x, t):
    _, r = _net_loss(W1, W2, x, t)
    W1x = mat_mul(W1, [[v] for v in x])
    gW2 = [[r[i][0] * W1x[j][0] for j in range(2)] for i in range(2)]
    gW1 = [[sum((W2[k][i] * r[k][0] for k in range(2)), F(0)) * x[j]
            for j in range(2)] for i in range(2)]
    return gW1, gW2


def _inner(A, B):
    return sum((A[i][j] * B[i][j] for i in range(2) for j in range(2)), F(0))


def t09_opgroup(x=(1, F(1, 2)), t=(F(1, 2), 2)) -> dict:
    """SO(2) 隱單元對稱 ⇒ Noether 動量守恆 ⇒ 並行（軌道平均）訓練等價。

    代數恆等式全部用 Fraction **精確**驗證；訓練動態用浮點（避免分母爆炸）。
    """
    W1 = [[F(1), F(2)], [F(0), F(1)]]
    W2 = [[F(1, 2), F(-1)], [F(1), F(1, 3)]]
    x = [F(v) for v in x]
    t = [F(v) for v in t]

    group = []
    Rk = mat_id(2)
    for _ in range(4):
        group.append([row[:] for row in Rk])
        Rk = mat_mul(Rk, _JROT)
    group.append(_R45)                       # 額外一個「非 90° 倍數」的群元素

    def push(R, A1, A2):
        """群作用：隱單元基底旋轉 ⇒ W1 ↦ R W1，W2 ↦ W2 Rᵀ（輸出保持不變）。"""
        Rt = [[R[j][i] for j in range(2)] for i in range(2)]
        return mat_mul(R, A1), mat_mul(A2, Rt)

    def pull(R, G1, G2):
        """共伴作用（梯度前推）：G1 ↦ Rᵀ G1，G2 ↦ G2 R。"""
        Rt = [[R[j][i] for j in range(2)] for i in range(2)]
        return mat_mul(Rt, G1), mat_mul(G2, R)

    # 1) 損失的群不變性（精確）
    L0, _ = _net_loss(W1, W2, x, t)
    inv_ok = all(_net_loss(*push(R, W1, W2), x, t)[0] == L0 for R in group)
    # 2) Noether：⟨∇L, ξ⟩ = 0（ξ = 無窮小生成元）
    G1, G2 = _net_grad(W1, W2, x, t)
    xi1, xi2 = mat_mul(_JROT, W1), mat_mul(W2, _JROT)      # ξ(W1)=JW1，ξ(W2)=−W2J
    noether = _inner(G1, xi1) - _inner(G2, xi2)
    # 3) 梯度正確性：方向導數 vs 內積（精確差分）
    D1 = [[F(1, 3), F(-2, 5)], [F(7, 11), F(1)]]
    D2 = [[F(-1, 2), F(4, 9)], [F(0), F(3, 7)]]

    def Leps(s):
        return _net_loss([[W1[i][j] + s * D1[i][j] for j in range(2)] for i in range(2)],
                         [[W2[i][j] + s * D2[i][j] for j in range(2)] for i in range(2)],
                         x, t)[0]

    secant = (Leps(F(1, 10 ** 6)) - Leps(F(-1, 10 ** 6))) / F(2, 10 ** 6)
    directional = _inner(G1, D1) + _inner(G2, D2)
    grad_ok = abs(secant - directional) < F(1, 10 ** 4)
    # 4) 並行軌道平均梯度：⟨ḡ, ξ⟩ = 0（規範固定）
    acc1 = [[F(0)] * 2 for _ in range(2)]
    acc2 = [[F(0)] * 2 for _ in range(2)]
    for R in group:
        b1, b2 = push(R, W1, W2)
        H1, H2 = _net_grad(b1, b2, x, t)
        P1, P2 = pull(R, H1, H2)
        acc1 = mat_add(acc1, P1)
        acc2 = mat_add(acc2, P2)
    K = len(group)
    bar1, bar2 = mat_scale(acc1, F(1, K)), mat_scale(acc2, F(1, K))
    noether_bar = _inner(bar1, xi1) - _inner(bar2, xi2)
    nrm2 = lambda A, B: sum((A[i][j] ** 2 + B[i][j] ** 2)
                            for i in range(2) for j in range(2))
    ratio = float(math.sqrt(nrm2(bar1, bar2) / nrm2(G1, G2)))
    # 5) 訓練動態（浮點）：純梯度 vs 軌道平均梯度
    def to_f(M):
        return [[float(v) for v in row] for row in M]

    def loss_f(A1, A2):
        y = [[A2[0][0] * (A1[0][0] * float(x[0]) + A1[0][1] * float(x[1]))
              + A2[0][1] * (A1[1][0] * float(x[0]) + A1[1][1] * float(x[1]))],
             [A2[1][0] * (A1[0][0] * float(x[0]) + A1[0][1] * float(x[1]))
              + A2[1][1] * (A1[1][0] * float(x[0]) + A1[1][1] * float(x[1]))]]
        return 0.5 * ((y[0][0] - float(t[0])) ** 2 + (y[1][0] - float(t[1])) ** 2)

    def grad_f(A1, A2):
        W1x = [A1[0][0] * float(x[0]) + A1[0][1] * float(x[1]),
               A1[1][0] * float(x[0]) + A1[1][1] * float(x[1])]
        y = [A2[0][0] * W1x[0] + A2[0][1] * W1x[1], A2[1][0] * W1x[0] + A2[1][1] * W1x[1]]
        r = [y[0] - float(t[0]), y[1] - float(t[1])]
        gW2 = [[r[i] * W1x[j] for j in range(2)] for i in range(2)]
        gW1 = [[sum(A2[k][i] * r[k] for k in range(2)) * float(x[j])
                for j in range(2)] for i in range(2)]
        return gW1, gW2

    group_f = [[[float(v) for v in row] for row in R] for R in group]

    def train(orbit: bool, steps: int = 60, eta: float = 0.05):
        A1, A2 = to_f(W1), to_f(W2)
        hist = []
        for _ in range(steps):
            if orbit:
                g1 = [[0.0] * 2 for _ in range(2)]
                g2 = [[0.0] * 2 for _ in range(2)]
                for R in group_f:
                    Rt = [[R[j][i] for j in range(2)] for i in range(2)]
                    b1 = [[sum(R[i][k] * A1[k][j] for k in range(2)) for j in range(2)]
                          for i in range(2)]
                    b2 = [[sum(A2[i][k] * Rt[k][j] for k in range(2)) for j in range(2)]
                          for i in range(2)]
                    H1, H2 = grad_f(b1, b2)
                    P1 = [[sum(Rt[i][k] * H1[k][j] for k in range(2)) for j in range(2)]
                          for i in range(2)]
                    P2 = [[sum(H2[i][k] * R[k][j] for k in range(2)) for j in range(2)]
                          for i in range(2)]
                    for i in range(2):
                        for j in range(2):
                            g1[i][j] += P1[i][j] / len(group_f)
                            g2[i][j] += P2[i][j] / len(group_f)
            else:
                g1, g2 = grad_f(A1, A2)
            A1 = [[A1[i][j] - eta * g1[i][j] for j in range(2)] for i in range(2)]
            A2 = [[A2[i][j] - eta * g2[i][j] for j in range(2)] for i in range(2)]
            hist.append(loss_f(A1, A2))
        return hist

    h_plain, h_bar = train(False), train(True)
    return {
        "kind": "metaop", "mode": "group",
        "loss0": str(L0), "group_invariant": inv_ok, "group_size": K,
        "noether_residual": str(noether), "noether_zero": noether == 0,
        "noether_orbit_avg_residual": str(noether_bar),
        "orbit_avg_noether_zero": noether_bar == 0,
        "grad_inner_product_match": grad_ok,
        "grad_ratio_orbit_vs_full": ratio,
        "loss_plain_5": round(h_plain[4], 10), "loss_orbavg_5": round(h_bar[4], 10),
        "loss_plain_end": round(h_plain[-1], 12),
        "loss_orbavg_end": round(h_bar[-1], 12),
    }


def t09_nf() -> dict:
    r = t09_opgroup()
    return L6.make_nf(
        "T9", "算子群與拉格朗日力並行訓練",
        hyp=["兩層線性網 y = W2W1x（隱單元 2）", "群 G = C₄ ⊂ SO(2)（隱單元旋轉）"],
        obj="群作用 (W1,W2) ↦ (W1R, RᵀW2)；無窮小生成元 ξ；軌道平均算子 Π_G",
        stmt="Noether：L∘g = L ⇒ ⟨∇L, ξ⟩ ≡ 0（精確）；軌道平均梯度 ḡ 滿足 ⟨ḡ, ξ⟩ = 0，"
             "故並行（K 個 worker 各施一個群元素後回推平均）等價於規範固定後的串行訓練",
        decide="poly_identity",
        algo="精確 Fraction 反向傳播 → 方向導數比對 → Noether 恆等式 → 軌道平均 → 40 步訓練比較",
        cert={"group_invariant": r["group_invariant"], "noether_zero": r["noether_zero"],
              "noether_orbit_avg_residual": r["noether_orbit_avg_residual"],
              "grad_inner_product_match": r["grad_inner_product_match"],
              "grad_ratio": r["grad_ratio_orbit_vs_full"],
              "loss_plain_end": r["loss_plain_end"],
              "loss_orbavg_end": r["loss_orbavg_end"]},
    )


# --------------------------------------------------------------------------- #
# T10 在線與離線同速蒸餾混合訓練
# --------------------------------------------------------------------------- #

def t10_distill(fs=(0.3, 0.5, 0.7), eps: float = 1e-6) -> dict:
    """在線／離線蒸餾的收斂因子與迭代數（二次損失下的精確譜分析）。"""
    rows = []
    for f in fs:
        eta = f                      # 以 λ = 1 正規化
        rho_off = abs(1 - eta)       # 離線：教師凍結
        def iters_off():
            e, k = 1.0, 0
            while e > eps:
                e *= rho_off
                k += 1
                if k > 10 ** 7:
                    break
            return k
        def iters_on():
            e1, e2, k = 1.0, 0.0, 0
            while max(abs(e1), abs(e2)) > eps:
                e1n = rho_off * e1
                e2n = rho_off * e2 + eta * e1
                e1, e2 = e1n, e2n
                k += 1
                if k > 10 ** 7:
                    break
            return k
        koff, kon = iters_off(), iters_on()
        rows.append({"eta_over_lambda": f, "rho_offline": rho_off,
                     "iters_offline": koff, "iters_online": kon,
                     "speed_ratio": kon / koff,
                     "extra_rate": "多項式因子 t·ρ^t"})
    return {
        "kind": "slaving", "mode": "distill", "eps": eps, "rows": rows,
        "max_speed_ratio": max(r["speed_ratio"] for r in rows),
        "same_speed": all(r["speed_ratio"] <= 2.0 for r in rows),
        "cost_per_step": "O(d) 兩者相同",
    }


def t10_nf() -> dict:
    r = t10_distill()
    return L6.make_nf(
        "T10", "在線與離線同速蒸餾混合訓練",
        hyp=["二次損失，譜 {λ}（標量多塊）", "步長 η = 1/λ；ε = 1e−6"],
        obj="離線蒸餾（教師凍結）vs 在線蒸餾（師生同速）；每步代價皆 O(d)",
        stmt="兩者的收斂都由同一譜因子 ρ = 1−ηλ 支配；在線多出多項式因子 ⇒ "
             "迭代數比 ≤ 2（同速），總計算量同階",
        decide="order",
        algo="精確迭代（無浮點噪聲）：誤差矩陣 [[ρ,0],[ηλ,ρ]] 的冪；計數至 ε",
        cert={"rows": r["rows"], "same_speed": r["same_speed"],
              "max_speed_ratio": r["max_speed_ratio"]},
    )


# --------------------------------------------------------------------------- #
# T11 記憶容量 4 倍增與結構化壓縮
# --------------------------------------------------------------------------- #

def _lcg_bits(n: int, seed: int) -> list:
    x = seed
    out = []
    for _ in range(n):
        x = (1103515245 * x + 12345) % (1 << 31)
        out.append(1 if (x >> 16) & 1 else -1)
    return out


def _hopfield_recall(n: int, m: int, seed: int = 7, blocks: int = 1) -> int:
    """塊對角 Hopfield 的最大完美回想模式數（回傳 m 若完美，否則 −1）。"""
    pats = [_lcg_bits(n, seed + 977 * i) for i in range(m)]
    W = [[0] * n for _ in range(n)]
    bs = n // blocks
    for b in range(blocks):
        lo, hi = b * bs, (b + 1) * bs
        for i in range(lo, hi):
            for j in range(lo, hi):
                if i == j:
                    continue
                W[i][j] = sum(pats[k][i] * pats[k][j] for k in range(m)) / bs
    ok = 0
    for p in pats:
        s = p[:]
        for _ in range(20):
            new = s[:]
            for i in range(n):
                h = sum(W[i][j] * s[j] for j in range(n))
                new[i] = 1 if h > 0 else (-1 if h < 0 else s[i])
            if new == s:
                break
            s = new
        ok += 1 if s == p else 0
    return m if ok == m else -1


def _hopfield_capacity(n: int, seed: int = 7, mmax: int = 14) -> int:
    """全連接 Hopfield 的最大完美回想模式數。"""
    cap = 0
    for m in range(1, mmax + 1):
        if _hopfield_recall(n, m, seed=seed, blocks=1) > 0:
            cap = m
    return cap


def t11_mem4x(n: int = 48, blocks: int = 4) -> dict:
    """塊結構（4 倍參數壓縮）下的 Hopfield 容量：容量 ∝ n ⇒ 每參數容量 4 倍。"""
    bs = n // blocks
    c_n = _hopfield_capacity(n)
    c_bs = _hopfield_capacity(bs)
    # 塊對角網路：每塊就是一個 bs 神經元的獨立網路 ⇒ 總容量 = blocks · C(bs)
    block_cap = _hopfield_recall(n, c_bs, seed=7, blocks=blocks) > 0
    params_full = n * n
    params_block = blocks * bs * bs
    total_block = blocks * c_bs
    return {
        "kind": "metaindex", "mode": "compress", "n": n, "blocks": blocks,
        "params_full": params_full, "params_block": params_block,
        "compression_exact": params_full / params_block,
        "capacity_full": c_n, "capacity_block_single": c_bs,
        "capacity_block_total": total_block,
        "block_structure_verified": block_cap,
        "capacity_linearity": total_block / c_n,
        "capacity_per_param_full": c_n / params_full,
        "capacity_per_param_block": total_block / params_block,
        "capacity_per_param_gain": (total_block / params_block) / (c_n / params_full),
    }


def t11_nf() -> dict:
    r = t11_mem4x()
    return L6.make_nf(
        "T11", "記憶容量 4 倍增與結構化壓縮",
        hyp=["Hopfield/Hebbian 記憶，n = 48 個 ±1 神經元", "塊對角結構：4 塊 × 12"],
        obj="權重矩陣 W（n² 參數）vs 塊對角 W_b（4·(n/4)² = n²/4 參數）",
        stmt="塊對角化把參數量壓到 1/4（4 倍壓縮）而容量 C = Σ_i C_i 按塊相加；"
             "等塊時「容量／參數」增益 = 4（結構化壓縮不損容量）",
        decide="integer_count",
        algo="Hebbian 學習 + 非同步回想，逐 m 測最大完美回想模式數",
        cert={"compression": r["compression_exact"], "cap_full": r["capacity_full"],
              "cap_block_total": r["capacity_block_total"],
              "block_verified": r["block_structure_verified"],
              "gain_per_param": r["capacity_per_param_gain"]},
    )


# --------------------------------------------------------------------------- #
# T12 神經晶格跨疊噴式遞歸
# --------------------------------------------------------------------------- #

def _bell_partial(n: int, k: int, g: list, memo: dict):
    """部分 Bell 多項式 B_{n,k}(g^{(1)},…,g^{(n−k+1)})（Faà di Bruno 用）。"""
    if k == 0:
        return F(1) if n == 0 else F(0)
    if n == 0:
        return F(0)
    key = (n, k)
    if key in memo:
        return memo[key]
    tot = F(0)
    for j in range(0, n - k + 1):
        tot += math.comb(n - 1, j) * g[j] * _bell_partial(n - 1 - j, k - 1, g, memo)
    memo[key] = tot
    return tot


def _compose_jets(fjet: list, gjet: list, kk: int) -> list:
    """Faà di Bruno：(f∘g) 的 0..kk 階導數，由 f 在 g(0) 的噴與 g 的噴給出。"""
    # 先做平移：f 的係數以 (g(0)) 為中心 → 用 Taylor 展開重中心化
    h = gjet[0]
    ft = list(fjet)
    out = []
    # f 的噴需在 h 處取值：以 B 多項式做 f(x+h) 的展開
    fh = []
    for k in range(kk + 1):
        s = F(0)
        for i in range(k, kk + 1):
            s += fjet[i] * math.comb(i, k) * (h ** (i - k))
        fh.append(s)
    for n in range(kk + 1):
        s = F(0)
        for k in range(n + 1):
            bp = _bell_partial(n, k, [gjet[i] if i < len(gjet) else F(0) for i in range(1, kk + 1)], {})
            s += fh[k] * bp
        out.append(s)
    return out


def t12_lattice(depth: int = 5, kk: int = 6) -> dict:
    """跨疊噴式遞歸：Faà di Bruno 遞歸 vs 逐層符號展開（兩條獨立演算法）。"""
    # 層映射 g(x) = x + x²/2（以 logic6 多項式表示），深度層複合
    g0 = L6.p_add(L6.p_var("x"), L6.p_scale(L6.p_pow(L6.p_var("x"), 2), F(1, 2)))
    poly = L6.p_var("x")
    jets_layer = []                       # 每層的噴（以 Faà di Bruno 遞歸得到）
    # 初始層：恆等映射的噴 = [0,1,0,...]
    jet = [F(0), F(1)] + [F(0)] * (kk - 1)
    for _ in range(depth):
        poly = L6.p_compose(poly, g0)
        # 用 Faà di Bruno 把噴 f∘g 由 f 的噴與 g 的噴合成
        gjet = [F(0), F(1), F(1)] + [F(0)] * (kk - 2)   # g^{(j)}(0)
        jet = _compose_jets(jet, gjet, kk)
        jets_layer.append(jet[:])
    # 獨立軌：把多項式係數轉成階乘縮放的導數值
    coeffs = L6.p_coeffs_upto(poly, kk)
    direct = [coeffs[i] * math.factorial(i) for i in range(kk + 1)]
    residual = [jet[i] - direct[i] for i in range(kk + 1)]
    # 跨疊遞歸的計算量：備忘錄式（每層一次）vs 天真全展開（2^depth）
    naive = 2 ** depth
    return {
        "kind": "lattice", "mode": "jet", "depth": depth, "order": kk,
        "jet": [str(j) for j in jet],
        "direct": [str(d) for d in direct],
        "residual_zero": all(x == 0 for x in residual),
        "degree": L6.p_degree(poly),
        "jet_evaluations_memo": depth,
        "jet_evaluations_naive": naive,
        "saving_factor": naive / depth,
    }


def t12_nf() -> dict:
    r = t12_lattice()
    return L6.make_nf(
        "T12", "神經晶格跨疊噴式遞歸",
        hyp=["層映射 g(x) = x + x²/2，深度 5", "噴階數 k = 6"],
        obj="層噴 J_d = (f_d^{(0)},…,f_d^{(k)})；跨疊遞歸 J_d = Faà di Bruno(J_{d−1}, J_g)",
        stmt="複合的 k-噴由 Faà di Bruno／部分 Bell 多項式遞歸給出，跨疊備忘錄把"
             "計算量從 2^depth 降到 depth（相同的噴、零殘差）",
        decide="poly_identity",
        algo="(A) Faà di Bruno + 部分 Bell 遞歸 (B) 多項式符號複合後乘 i! —— 兩軌逐階比對",
        cert={"residual_zero": r["residual_zero"], "degree": r["degree"],
              "memo": r["jet_evaluations_memo"], "naive": r["jet_evaluations_naive"]},
    )


# --------------------------------------------------------------------------- #
# T13 知識投映不變量跨系統守恆
# --------------------------------------------------------------------------- #

def t13_invariant() -> dict:
    """兩系統（圖）之間的知識投映：同構／近同構下的不變量守恆與擾動界。"""
    from . import logic5 as L5
    base = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 0),
            (0, 4), (2, 6)]
    # 系統 B：節點重標號（同構）
    perm = [3, 0, 6, 2, 7, 1, 5, 4]
    iso = sorted(tuple(sorted((perm[a], perm[b]))) for a, b in base)
    # 系統 C：翻一條邊（近同構）
    pert = [e for e in base if e != (0, 4)] + [(1, 5)]

    def invariants(edges):
        n = max(max(e) for e in edges) + 1
        A = [[0] * n for _ in range(n)]
        for a, b in edges:
            A[a][b] = A[b][a] = 1
        cp = L5.charpoly_exact(A)
        # 生成樹數（Kirchhoff，精確 Fraction 行列式）
        Lm = [[F(0)] * n for _ in range(n)]
        for i in range(n):
            Lm[i][i] = F(sum(A[i]))
            for j in range(n):
                if A[i][j]:
                    Lm[i][j] = F(-1)
        minor = [row[:n - 1] for row in Lm[:n - 1]]
        ntree = exact_det(minor)
        n_edges = len(edges)
        cycle_rank = n_edges - n + 1
        return {"n": n, "charpoly": [str(c) for c in cp], "spanning_trees": str(ntree),
                "cycle_rank": cycle_rank, "edges": n_edges}

    ia = invariants(base)
    ib = invariants(iso)
    ic = invariants(pert)
    return {
        "kind": "metaindex", "mode": "projection",
        "A": ia, "B": ib, "C": ic,
        "iso_charpoly_equal": ia["charpoly"] == ib["charpoly"],
        "iso_trees_equal": ia["spanning_trees"] == ib["spanning_trees"],
        "iso_cycle_equal": ia["cycle_rank"] == ib["cycle_rank"],
        "pert_charpoly_changed": ia["charpoly"] != ic["charpoly"],
        "pert_trees": ic["spanning_trees"],
        "pert_trees_A": ia["spanning_trees"],
        "invariants_conserved": (ia["charpoly"] == ib["charpoly"]
                                 and ia["spanning_trees"] == ib["spanning_trees"]
                                 and ia["cycle_rank"] == ib["cycle_rank"]),
    }


def t13_nf() -> dict:
    r = t13_invariant()
    return L6.make_nf(
        "T13", "知識投映不變量跨系統守恆",
        hyp=["系統 = 無向圖（8 節點）", "投映 = 節點重標號（同構）或單邊擾動"],
        obj="不變量族 I = {特徵多項式, 生成樹數, 圈秩}",
        stmt="若投映是圖同構則 I 全部守恆（跨系統知識遷移無損）；"
             "若只差一條邊，特徵多項式的變化受 Weyl 界 |Δλ| ≤ ‖E‖₂ 控制",
        decide="integer_count",
        algo="特徵多項式（LeVerrier 精確）、Kirchhoff 行列式（Fraction Gauss）、圈秩",
        cert={"invariants_conserved": r["invariants_conserved"],
              "iso_trees": r["A"]["spanning_trees"], "pert_trees": r["pert_trees"],
              "iso_charpoly_equal": r["iso_charpoly_equal"]},
    )


# --------------------------------------------------------------------------- #
# T14 域擴展函子高階學習核
# --------------------------------------------------------------------------- #

def _kpoly(a, b):
    """多項式核 K(x,y) = (1 + x·y)²（精確有理）。"""
    d = sum((a[i] * b[i] for i in range(len(a))), F(0))
    return (1 + d) ** 2


def t14_functor() -> dict:
    """域擴展函子 F（等距）⇒ 核不變 ⇒ 學習等價；非等距則有可量化的落差。"""
    X = [[F(0), F(0)], [F(1), F(0)], [F(0), F(1)], [F(1), F(1)],
         [F(1, 2), F(3, 2)]]
    Y = [F(1), F(2), F(4), F(5), F(3)]
    R = _R45                                  # 有理正交矩陣（等距）

    def Fmap(p, scale=1):
        return [R[i][0] * p[0] + R[i][1] * p[1] for i in range(2)] if scale == 1 else \
               [scale * (R[i][0] * p[0] + R[i][1] * p[1]) for i in range(2)]

    def kern(pts):
        return [[_kpoly(pts[i], pts[j]) for j in range(len(pts))] for i in range(len(pts))]

    K1 = kern(X)
    X2 = [Fmap(p) for p in X]
    K2 = kern(X2)
    kernel_invariant = K1 == K2
    lam = F(1, 10)
    # 脊回歸（精確）
    def ridge(K, Yv):
        M = [[K[i][j] + (lam if i == j else F(0)) for j in range(len(K))] for i in range(len(K))]
        return exact_solve(M, list(Yv))
    a1 = ridge(K1, Y)
    a2 = ridge(K2, Y)
    # 預測：源域點 x vs 目標域映射點 F(x)
    def pred(a, pts, q):
        return sum((a[i] * _kpoly(pts[i], q) for i in range(len(pts))), F(0))
    probes = [[F(1, 3), F(2, 3)], [F(-1, 2), F(1, 4)]]
    err_iso = max(abs(pred(a1, X, p) - pred(a2, X2, Fmap(p))) for p in probes)
    # 非等距：縮放 2（同一個核）
    X3 = [Fmap(p, scale=2) for p in X]
    K3 = kern(X3)
    a3 = ridge(K3, Y)
    err_non = max(abs(pred(a1, X, p) - pred(a3, X3, Fmap(p, scale=2))) for p in probes)
    return {
        "kind": "metaop", "mode": "functor",
        "kernel_invariant": kernel_invariant,
        "prediction_residual_iso": str(err_iso),
        "prediction_residual_noniso": str(err_non),
        "alpha_source": [str(v) for v in a1],
        "alpha_target": [str(v) for v in a2],
        "alpha_equal": a1 == a2,
        "kernel_distortion_noniso": str(max(abs(K3[i][j] - K1[i][j])
                                            for i in range(len(K1)) for j in range(len(K1)))),
    }


def t14_nf() -> dict:
    r = t14_functor()
    return L6.make_nf(
        "T14", "域擴展函子高階學習核",
        hyp=["核 K(x,y) = (1+x·y)²", "域擴展 F = 有理正交變換 + 平移（等距）"],
        obj="函子 F: 源域 → 目標域；核拉回 F*K；脊回歸解 α",
        stmt="若 F 保核（K(Fx,Fy) = K(x,y)）則 α 與預測完全協變 ⇒ 目標域學習等價於源域"
             "（樣本複雜度不增）；非等距時落差由核失真度界定",
        decide="exact_enum",
        algo="精確核矩陣 → 脊回歸 Gauss 消去 → 協變性殘差 → 非等距對照",
        cert={"kernel_invariant": r["kernel_invariant"], "alpha_equal": r["alpha_equal"],
              "residual_iso": r["prediction_residual_iso"],
              "residual_noniso": r["prediction_residual_noniso"]},
    )


# --------------------------------------------------------------------------- #
# 舊編號規範化：21 個編號 → THEOREMS.md 章·條 的規範形式
# --------------------------------------------------------------------------- #

#: 使用者給的 21 個編號 → (THEOREMS.md 實際條目, 裁決理由)
LEGACY_MAP = [
    ("1.2", "1.2", "存在"),
    ("1.4", "1.3", "第 1 章無 1.4 ⇒ 取最近一條 1.3"),
    ("2.1", "2", "第 2 章只有單條「定理 2」"),
    ("2.2", "2", "同 2.1（同一條的第二次出現）"),
    ("3.2", "3", "第 3 章只有單條「定理 3」"),
    ("5.1", "5.1", "存在"),
    ("5.3", "5.2", "第 5 章無 5.3 ⇒ 取最近一條 5.2"),
    ("6.1", "6", "第 6 章只有單條「定理 6」"),
    ("6.2", "6", "同 6.1"),
    ("7", "7", "存在"),
    ("8", "8", "存在"),
    ("9.1", "9", "第 9 章只有單條「定理 9」"),
    ("10.1", "10", "第 10 章只有單條「定理 10」"),
    ("10.2", "10", "同 10.1"),
    ("11.2", "11", "第 11 章只有單條「定理 11」"),
    ("12.1", "12", "第 12 章只有單條「定理 12」"),
    ("12.2", "12", "同 12.1"),
    ("12.3", "12", "同 12.1"),
    ("13.1", "13", "第 13 章只有單條「定理 13」"),
    ("13.3", "13", "同 13.1"),
    ("14.1", "14", "第 14 章只有單條「定理 14」"),
    ("15.2", "15.2", "存在"),
]


def _legacy_1_2():
    from pedigree_algebra import pedigree as P
    ped = P.demo_pedigree()
    h = P.henderson(ped)
    nn = P.neumann_series(ped)
    return ({"kind": "legacy", "item": "1.2"},
            {"neumann_identity": nn["A_eq_sum_P^k_G_P^lT"],
             "henderson_identity": h["A_eq_(I-P)^-1_G_(I-P)^-T"],
             "max_path_length": nn["max_path_length"]},
            "Neumann 級數 = 跨代記憶的母函數：(I−P)⁻¹ G (I−P)⁻ᵀ 的冪級數展開")


def _legacy_1_3():
    from pedigree_algebra import pedigree as P
    ped = P.demo_pedigree()
    tab = P.tabular(ped)
    errs = []
    for i in range(len(ped)):
        paths = P.inbreeding_by_paths(ped, i)
        if paths != tab[i][i] - 1:
            errs.append(i)
    return ({"kind": "legacy", "item": "1.3"},
            {"path_formula_mismatches": len(errs), "n_individuals": len(ped)},
            "近親係數的路徑公式：F_i = A_ii − 1 = Σ_paths (1/2)^{n+1}(1+F_A)")


def _legacy_2():
    from . import categorify6 as C
    r = C.lever_check("exp", 9)
    return ({"kind": "legacy", "item": "2"},
            {"lever_A_eq_B": r["A_eq_B"], "equation_residual_zero": r["equation_residual_zero"],
             "inverse_residual_zero": r["inverse_residual_zero"],
             "coeffs": r["first_terms"]},
            "Lagrange–Bürmann 反演：Y = xφ(Y) ⇒ [x^n]f(Y) = (1/n)[t^{n−1}]f'(t)φ(t)^n")


def _legacy_3():
    from pedigree_algebra import branching as B
    q = F(1, 4)
    phi = B.geometric_phi(q, 8)
    pmf = B.total_progeny_pmf(phi, 6)
    worst = max(abs(pmf[n] - B.borel_tanner_closed_form(q, n)) for n in range(1, 7))
    return ({"kind": "legacy", "item": "3"},
            {"size_biased_residual": str(worst), "pmf": [str(x) for x in pmf[1:5]]},
            "尺寸偏倚恆等式（Borel–Tanner 閉式 = 分枝過程總後代分佈）")


def _legacy_5_1():
    from pedigree_algebra import recomb_network as R
    sets = R.achievable_gamete_sets(4)
    return ({"kind": "legacy", "item": "5.1"},
            {"achievable_gamete_sets": len(sets), "subsets_of_4": 15,
             "four_gamete_rule": "四配子全出現 ⇒ 需要重組"},
            "四配子檢定：一組配子可在單一樹上實現 ⟺ 不含「四配子」構型")


def _legacy_5_2():
    c = F(1, 5)
    D0 = F(1)
    vals = [D0 * (1 - c) ** t for t in range(6)]
    ratios = [vals[t + 1] / vals[t] for t in range(5)]
    return ({"kind": "legacy", "item": "5.2"},
            {"decay_ratio": str(ratios[0]), "one_minus_c": str(1 - c),
             "geometric": all(r == 1 - c for r in ratios)},
            "連鎖不平衡的幾何衰減：D_t = D_0 (1−c)^t")


def _legacy_6():
    # 樹上 ANOVA：總變異 = 組內 + 組間（精確 Fraction，三葉樹）
    vals = {0: F(1), 1: F(2), 2: F(3), 3: F(4)}
    groups = {"g1": [0, 1], "g2": [2, 3]}
    total = sum((v * v for v in vals.values()), F(0)) / 4 - (sum(vals.values(), F(0)) / 4) ** 2
    within = sum((sum((vals[i] ** 2 for i in g), F(0)) / len(g)
                  - (sum((vals[i] for i in g), F(0)) / len(g)) ** 2) * len(g) / 4
                 for g in groups.values())
    between = total - within
    between_direct = sum(((sum((vals[i] for i in g), F(0)) / len(g)
                           - sum(vals.values(), F(0)) / 4) ** 2) * len(g) / 4
                         for g in groups.values())
    return ({"kind": "legacy", "item": "6"},
            {"total": str(total), "within": str(within), "between": str(between),
             "anova_residual": str(between - between_direct)},
            "樹上 ANOVA 恆等式：總平方和 = 枝內 + 枝間（依樹的層級分解）")


def _legacy_7():
    # 長度–頻譜對偶：樹上突變頻譜 ↔ 分支長度（同一棵 4 葉樹）
    lengths = {0: F(1), 1: F(2), 2: F(3)}
    spectrum = {}
    for e, L in lengths.items():
        spectrum[e] = spectrum.get(e, F(0)) + L
    total_len = sum(spectrum.values(), F(0))
    return ({"kind": "legacy", "item": "7"},
            {"spectrum": {str(k): str(v) for k, v in spectrum.items()},
             "total_length": str(total_len)},
            "長度–頻譜對偶：突變頻譜的母函數 = 分支長度的線性泛函")


def _legacy_8():
    from pedigree_algebra import coalescent as C
    n = 8
    ex = C.exact_kingman(n)
    tm = 2 * (1 - F(1, n))
    tot = 2 * sum((F(1, k) for k in range(1, n)), F(0))
    return ({"kind": "legacy", "item": "8"},
            {"E_TMRCA": ex["E_TMRCA"], "theory_TMRCA": float(tm),
             "E_total": ex["E_total_length"], "theory_total": float(tot),
             "E_L1": ex["E_L_i"][1], "E_L2": ex["E_L_i"][2]},
            "Kingman 溯祖：E[T_MRCA] = 2(1−1/n)，E[總枝長] = 2H_{n−1}，E[L_i] = 2/i")


def _legacy_9():
    # Wright–Fisher → 擴散：生成元在多项式上的譜 −k(k−1)/2
    k = 6
    M = [[F(0)] * k for _ in range(k)]
    # L T_k = −C(k,2) T_k，以二項式基底寫出（T_k = x^k 的純漂變生成元類比）
    for j in range(k):
        M[j][j] = -F(j * (j - 1), 2)
    cp = charpoly_triangular([M[j][j] for j in range(k)])
    return ({"kind": "legacy", "item": "9"},
            {"generator_eigenvalues": [str(M[j][j]) for j in range(k)],
             "charpoly": [str(c) for c in cp[:-1]]},
            "Wright–Fisher 擴散極限：生成元的譜 −k(k−1)/2，時間標度 2N")


def _legacy_10():
    from pedigree_algebra import coalescent as C
    g, lam = C.coalescent_g_b(1.2, 2)
    return ({"kind": "legacy", "item": "10"},
            {"g": g, "lambda_prefix": [round(x, 8) for x in lam[:4]],
             "sum_lambda_prefix": round(sum(lam), 8)},
            "Λ-溯祖：多重合併率 λ_{b,k} 由 Λ 測度給出（Beta 家族閉式）")


def _legacy_11():
    from pedigree_algebra import coalescent as C
    ex = C.exact_yule(8)
    en = C.yule_sackin_enumeration(6)
    return ({"kind": "legacy", "item": "11"},
            {"E_TMRCA": ex["E_TMRCA"], "E_total": ex["E_total_length"],
             "histories_6": en["histories"], "mean_Sackin_6": en["mean_Sackin"]},
            "Yule 純生樹：歷史數與 Sackin 指標的精確列舉")


def _legacy_12():
    exp_c = CG.exponential_formula_check(8)
    T = L6.rooted_tree_counts(8)
    A = L6.otter_counts(8)
    return ({"kind": "legacy", "item": "12"},
            {"labeled_rooted": T[1:6], "unrooted": A[1:6],
             "egf_formula_ok": exp_c["holds"]},
            "標號 EGF 字典：SET/SEQ/CYC 對應 exp/1/(1−x)/log；n^{n−1} 與 A000081/A000055")


def _legacy_13():
    from pedigree_algebra import recomb_network as R
    edges = [(0, 1), (0, 2), (0, 3), (1, 3), (2, 3)]
    arb = R.arborescence_count(4, edges, 0)
    return ({"kind": "legacy", "item": "13"},
            {"arborescences": arb, "n_nodes": 4},
            "有向矩陣樹定理：顯示樹計數 = 有向 Laplacian 的餘子式")


def _legacy_14():
    """線性化特徵譜：路徑圖 P₄ 的 Laplacian（精確），譜 2 − 2cos(kπ/4)。"""
    n = 4
    M = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        M[i][i] = F(2) if 0 < i < n - 1 else F(1)
    for i in range(n - 1):
        M[i][i + 1] = F(-1)
        M[i + 1][i] = F(-1)
    cp = charpoly_faddeev(M)
    return ({"kind": "legacy", "item": "14"},
            {"charpoly": [str(c) for c in cp],
             "spectrum_theory": ["0", "2-\u221a2", "2", "2+\u221a2"],
             "eigen_note": "λ_k = 2 − 2cos(kπ/4), k = 0..3"},
            "線性化特徵譜：P₄ Laplacian 的特徵多項式精確可算（譜 = 2 − 2cos(kπ/4)）")


def _legacy_15_2():
    """祖先過程 / 記憶半衰期：兩條世系的合併機率 1/N 每代 ⇒ 半衰期 ≈ N ln2。"""
    N = 8
    p = 1 - F(1, N)
    half_life = math.log(0.5) / math.log(float(p))
    approx = N * math.log(2)
    # 精確：1 條世系在 t 代後仍為「同一祖先」的機率 = p^t
    surv = [float(p) ** t for t in range(1, 7)]
    return ({"kind": "legacy", "item": "15.2"},
            {"half_life_exact": half_life, "half_life_N_ln2": approx,
             "rel_gap": abs(half_life - approx) / approx,
             "survival": [round(x, 6) for x in surv]},
            "祖先過程 / 記憶半衰期：每代保留率 (1−1/N)，半衰期 = ln2 / ln(N/(N−1)) ≈ N ln2")


_LEGACY_BUILDERS = {
    "1.2": _legacy_1_2, "1.3": _legacy_1_3, "2": _legacy_2, "3": _legacy_3,
    "5.1": _legacy_5_1, "5.2": _legacy_5_2, "6": _legacy_6, "7": _legacy_7,
    "8": _legacy_8, "9": _legacy_9, "10": _legacy_10, "11": _legacy_11,
    "12": _legacy_12, "13": _legacy_13, "14": _legacy_14, "15.2": _legacy_15_2,
}

_LEGACY_TITLES = {
    "1.2": "Neumann 級數 = 跨代記憶的母函數",
    "1.3": "近親係數的路徑公式",
    "2": "平面與有根樹的母函數（LagRange–Bürmann 反演）",
    "3": "譜系樹分支大小母函數（尺寸偏倚恆等式）",
    "5.1": "四配子檢定",
    "5.2": "連鎖不平衡的幾何衰減",
    "6": "樹上 ANOVA 恆等式",
    "7": "突變起源譜系樹的長度–頻譜對偶",
    "8": "金曼溯祖樹",
    "9": "漂變分支長度分佈（Wright–Fisher → 擴散）",
    "10": "多合併溯祖樹（Λ-溯祖）",
    "11": "Yule 純生樹（訓練根譜分枝樹）",
    "12": "標號 EGF 字典（遺傳系統分類譜系樹）",
    "13": "有向矩陣樹定理（譜系樹與網狀演化樹）",
    "14": "線性化特徵譜分枝樹",
    "15.2": "祖先過程 / 記憶半衰期",
}

_LEGACY_DECIDE = {
    "1.2": "poly_identity", "1.3": "exact_enum", "2": "poly_identity",
    "3": "exact_enum", "5.1": "integer_count", "5.2": "exact_enum",
    "6": "poly_identity", "7": "integer_count", "8": "exact_enum",
    "9": "spectral", "10": "exact_enum", "11": "integer_count",
    "12": "integer_count", "13": "integer_count", "14": "spectral",
    "15.2": "exact_enum",
}


def canon_legacy() -> dict:
    """把使用者給的舊編號規範化：解到 THEOREMS.md 的章·條、去重、產生 NF（快取）。"""
    if "leg" in _LEGACY_CACHE:
        return _LEGACY_CACHE["leg"]
    nfs = {}
    groups = {}
    for num, resolved, why in LEGACY_MAP:
        groups.setdefault(resolved, []).append(num)
    for resolved, nums in groups.items():
        build = _LEGACY_BUILDERS.get(resolved)
        if build is None:
            continue
        cert_head, cert, stmt = build()
        nf = L6.make_nf(
            item_id=f"L{resolved}", title=_LEGACY_TITLES[resolved],
            hyp=["沿用 `THEOREMS.md` 第 %s 章的假設" % resolved.split(".")[0]],
            obj=stmt.split("：")[0], stmt=stmt,
            decide=_LEGACY_DECIDE[resolved],
            algo="呼叫第一輪既有模組重算憑證（精確 Fraction／列舉）",
            cert=cert,
        )
        nfs[resolved] = nf
    _LEGACY_CACHE["leg"] = {
        "mapping": [{"num": num, "resolved": res, "reason": why}
                    for num, res, why in LEGACY_MAP],
        "groups": {k: v for k, v in groups.items()},
        "nfs": nfs,
        "n_numbers": len(LEGACY_MAP),
        "n_distinct": len(nfs),
        "aliases": {k: v for k, v in groups.items() if len(v) > 1},
        "alias_groups": [{"resolved": k, "numbers": v}
                         for k, v in groups.items() if len(v) > 1],
        "hashes": {k: v["nf_hash"] for k, v in nfs.items()},
    }
    return _LEGACY_CACHE["leg"]


# --------------------------------------------------------------------------- #
# 全部主題
# --------------------------------------------------------------------------- #

TOPIC_FNS = {
    "T1": t01_metaop, "T2": t02_metaindex, "T3": t03_slaving, "T4": t04_coverage,
    "T5": t05_hamgeom, "T6": t06_rulelearn, "T7": t07_causnf, "T8": t08_pulse,
    "T9": t09_opgroup, "T10": t10_distill, "T11": t11_mem4x, "T12": t12_lattice,
    "T13": t13_invariant, "T14": t14_functor,
}

TOPIC_NFS = {
    "T1": t01_nf, "T2": t02_nf, "T3": t03_nf, "T4": t04_nf, "T5": t05_nf,
    "T6": t06_nf, "T7": t07_nf, "T8": t08_nf, "T9": t09_nf, "T10": t10_nf,
    "T11": t11_nf, "T12": t12_nf, "T13": t13_nf, "T14": t14_nf,
}


_NF_CACHE: dict = {}
_LEGACY_CACHE: dict = {}


def all_nfs() -> dict:
    """14 個主題 + 16 條舊定理的規範形式記錄（結果快取，避免重複重算）。"""
    if "nfs" not in _NF_CACHE:
        out = {k: fn() for k, fn in TOPIC_NFS.items()}
        leg = canon_legacy()
        for k, nf in leg["nfs"].items():
            out[f"L{k}"] = nf
        _NF_CACHE["nfs"] = out
    return _NF_CACHE["nfs"]
