"""第五輪：十二個樹狀／譜／演化主題 + 一個硬體樹狀縮減形式。

每個函式回傳 dict，內含：演算法、由結構**推導**出的定理／恆等式，以及可驗證的殘差。
全部只用標準函式庫；能用 Fraction 的地方一律精確。
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

from . import logic5 as L5
from .exact import det as exact_det
from . import num as N
from . import power as PW

# --------------------------------------------------------------------------- #
# T1 進化論-演變：Price 恆等式、Fisher 定理、Felsenstein 剪枝
# --------------------------------------------------------------------------- #

T01_P = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)]
T01_W = [Fraction(4, 5), Fraction(1), Fraction(6, 5)]
T01_Z = [Fraction(0), Fraction(1), Fraction(1)]


def t01_evolution(steps: int = 400, dt: float = 0.01) -> dict:
    """定理 1.1（Price）：z 不變時 Δz̄ = Cov(w,z)/w̄（殘差 0）。
    定理 1.2（Fisher 自然選擇基本定理）：d ln w̄/dt = Var(w)/w̄²。
    定理 1.3（Felsenstein 剪枝 = 全枚舉）：樹上似然的 DP 等於對所有內部狀態求和。
    """
    p0, w, z = T01_P, T01_W, T01_Z
    wbar = sum(a * b for a, b in zip(p0, w))
    zbar = sum(a * b for a, b in zip(p0, z))
    p1 = [a * b / wbar for a, b in zip(p0, w)]
    zbar1 = sum(a * b for a, b in zip(p1, z))
    cov = sum(a * (b - wbar) * (c - zbar) for a, b, c in zip(p0, w, z))
    price_pred = cov / wbar
    price_res = abs((zbar1 - zbar) - price_pred)
    # Fisher：連續複製者方程 x_i' = x_i (w_i − w̄)
    x = [float(v) for v in p0]
    wfd = [float(v) for v in w]
    ratios, means = [], []
    for t in range(steps):
        wb = sum(a * b for a, b in zip(x, wfd))
        var = sum(a * (b - wb) ** 2 for a, b in zip(x, wfd))
        xn = [a + dt * a * (b - wb) for a, b in zip(x, wfd)]
        wb2 = sum(a * b for a, b in zip(xn, wfd))
        if wb > 0 and wb2 > 0:
            observed = (math.log(wb2) - math.log(wb)) / dt
            predicted = var / wb ** 2
            if predicted > 1e-12:
                ratios.append(observed / predicted)
        means.append(wb)
        x = xn
    fisher_ratio = sum(ratios[-50:]) / len(ratios[-50:]) if ratios else None
    # Felsenstein：樹 (0 根, 1 內部, 2/3/4 葉)
    tree = L5.make_tree(5, [(0, 1), (0, 2), (1, 3), (1, 4)])
    leaves = {2: 0, 3: 1, 4: 1}
    mu = Fraction(1, 10)
    prune = _felsenstein(tree, leaves, mu, root=0)
    brute = _felsenstein_brute(tree, leaves, mu)
    return {"kind": "evolution", "topic": "T1",
            "price_residual": float(price_res),
            "price_pred": float(price_pred), "delta_z": float(zbar1 - zbar),
            "fisher_ratio": fisher_ratio,
            "mean_fitness_first": means[0], "mean_fitness_last": means[-1],
            "fitness_monotone": all(means[i] <= means[i + 1] + 1e-12
                                    for i in range(len(means) - 1)),
            "pruning": prune, "brute_force": brute,
            "pruning_residual": float(abs(prune - brute))}


def _felsenstein(tree: dict, leaves: dict, mu: Fraction, root: int = 0) -> Fraction:
    """Felsenstein 剪枝（2 狀態、對稱突變模型），精確 Fraction。"""
    kids = L5.children_map(tree, root)
    keep = {1 - mu: 1, mu: 0}          # 機率 → 保持/改變的佔位
    def rec(v) -> dict:
        if v in leaves:
            s = leaves[v]
            return {s: Fraction(1), 1 - s: Fraction(0)}
        like = {0: Fraction(1), 1: Fraction(1)}
        for c in kids[v]:
            child = rec(c)
            for s in (0, 1):
                tot = sum((1 - mu if s == t else mu) * child[t] for t in (0, 1))
                like[s] *= tot
        return like
    L = rec(root)
    return L[0] + L[1]


def _felsenstein_brute(tree: dict, leaves: dict, mu: Fraction) -> Fraction:
    """全枚舉所有內部節點狀態後求和（指數時間，作為第三軌）。"""
    internal = [v for v in tree["adj"] if v not in leaves]
    total = Fraction(0)
    for assign in itertools.product((0, 1), repeat=len(internal)):
        st = dict(leaves)
        st.update(dict(zip(internal, assign)))
        if st.get(0) is None:
            continue
        pr = Fraction(1)
        for a, b in tree["edges"]:
            pr *= (1 - mu) if st[a] == st[b] else mu
        total += pr
    return total


# --------------------------------------------------------------------------- #
# T2 動態遞迴結合樹：平均連結 + Lance–Williams 更新
# --------------------------------------------------------------------------- #

T02_PTS = [(0, 0), (2, 0), (0, 2), (5, 5), (7, 4), (9, 6)]


def _d2(a, b) -> Fraction:
    return Fraction((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def t02_jointree(points=None, insert_extra: bool = True) -> dict:
    """動態遞迴結合樹（平均連結）。

    定理 2.1（Lance–Williams 一致性）：對平均連結，更新
        d(A∪B, C) = (|A| d(A,C) + |B| d(B,C)) / (|A|+|B|)
    等於「由原始點對重算平均值」，殘差 0。
    定理 2.2（共表遺傳矩陣是超度量）：c(i,j) = i,j 合併時的高度，
    滿足 c(i,j) ≤ max(c(i,k), c(k,j))（強三角不等式）。
    """
    pts = list(points or T02_PTS)
    out = _average_linkage(pts)
    res = {"kind": "jointree", "topic": "T2", "n": len(pts),
           "merges": out["merges"], "ultrametric": out["ultrametric"],
           "monotone": out["monotone"],
           "lw_residual": out["lw_residual"],
           "cophenetic": [[str(x) for x in row] for row in out["cophenetic"]]}
    if insert_extra:
        pts2 = pts + [(11, 1)]
        out2 = _average_linkage(pts2)
        res["after_insert"] = {"n": len(pts2), "ultrametric": out2["ultrametric"],
                               "monotone": out2["monotone"],
                               "lw_residual": out2["lw_residual"],
                               "n_merges": len(out2["merges"])}
        res["dynamic_consistent"] = (out2["ultrametric"] and out2["monotone"]
                                     and out2["lw_residual"] == 0)
    return res


def _average_linkage(pts):
    n = len(pts)
    clusters = {i: [i] for i in range(n)}
    D = {}
    for i in range(n):
        for j in range(i + 1, n):
            D[(i, j)] = _d2(pts[i], pts[j])
    heights = {i: Fraction(0) for i in range(n)}
    merges = []
    lw_res = 0.0
    nxt = n
    cophen = [[Fraction(0)] * n for _ in range(n)]
    active = set(clusters)
    while len(active) > 1:
        best = None
        for a, b in itertools.combinations(sorted(active), 2):
            d = D.get((min(a, b), max(a, b)))
            if best is None or d < best[0]:
                best = (d, a, b)
        d, a, b = best
        new = nxt
        nxt += 1
        members = clusters[a] + clusters[b]
        clusters[new] = members
        for i in members:
            for j in members:
                if i < j:
                    cophen[i][j] = cophen[j][i] = d
        heights[new] = d
        merges.append({"height": float(d), "a": a, "b": b, "size": len(members)})
        # Lance–Williams
        for c in sorted(active - {a, b}):
            dab = D[(min(a, b), max(a, b))]
            dac = D[(min(a, c), max(a, c))]
            dbc = D[(min(b, c), max(b, c))]
            lw = (len(clusters[a]) * dac + len(clusters[b]) * dbc) / (
                len(clusters[a]) + len(clusters[b]))
            D[(min(new, c), max(new, c))] = lw
            # 第三軌：由原始點對重算
            brute = Fraction(0)
            cnt = 0
            for i in clusters[new]:
                for j in clusters[c]:
                    brute += _d2(pts[i], pts[j])
                    cnt += 1
            brute = brute / cnt
            lw_res = max(lw_res, float(abs(lw - brute)))
        active -= {a, b}
        active.add(new)
    ultra = True
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if cophen[i][j] > max(cophen[i][k], cophen[k][j]):
                    ultra = False
    mono = all(merges[i]["height"] <= merges[i + 1]["height"] + 1e-12
               for i in range(len(merges) - 1))
    return {"merges": merges, "ultrametric": ultra, "monotone": mono,
            "lw_residual": lw_res, "cophenetic": cophen}


# --------------------------------------------------------------------------- #
# T3 超譜樹：超圖 Laplacian 的譜與零特徵值
# --------------------------------------------------------------------------- #


def _hyper_adj(n: int, hedges, weights=None):
    """超圖鄰接（無自環）：A_ij = Σ_{e∋i,j} w(e)/δ(e)，δ(e) = max(|e|−1, 1)。

    δ 的選法使 2-均勻超圖退化為普通圖（A = 鄰接矩陣），
    因而圖正規化 Laplacian 的古典定理可原樣套用。
    """
    hedges = [list(e) for e in hedges]
    W = [1 for _ in hedges] if weights is None else list(weights)
    n = n
    A = [[0] * n for _ in range(n)]
    for e, we in zip(hedges, W):
        de = max(len(e) - 1, 1)
        for i in e:
            for j in e:
                if i != j:
                    A[i][j] += we / de
    return A


def hyper_laplacian(n: int, hedges, weights=None):
    """正規化超圖 Laplacian（浮點）：L = I − D_v^{−1/2} A D_v^{−1/2}，譜 ⊂ [0, 2]。

    2-均勻超圖時即圖正規化 Laplacian，故 Chung 定理「λ_max = 2 ⇔ 二分」適用。
    """
    A = _hyper_adj(n, hedges, weights)
    d = [sum(A[i][j] for j in range(n) if j != i) for i in range(n)]
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                L[i][i] = 1.0 if d[i] > 0 else 0.0
            elif d[i] > 0 and d[j] > 0:
                L[i][j] = -float(A[i][j]) / math.sqrt(float(d[i]) * float(d[j]))
    return L


def hyper_laplacian_exact(n: int, hedges, weights=None):
    """與 L 同慣性的精確矩陣 D_v − A（Fraction）：零特徵值重數 = n − rank。"""
    W = None if weights is None else [Fraction(x) for x in weights]
    if W is not None:
        W = [Fraction(x) / 1 for x in W]
    A = [[Fraction(x) for x in row] for row in _hyper_adj(n, hedges, W)]
    L = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        L[i][i] = sum(A[i][j] for j in range(n) if j != i)
        for j in range(n):
            if i != j:
                L[i][j] = -A[i][j]
    return L


def _rank_frac(A) -> int:
    """Fraction 矩陣的秩（高斯消去）。"""
    M = [[Fraction(x) for x in row] for row in A]
    rows = len(M)
    cols = len(M[0]) if rows else 0
    rank = 0
    for c in range(cols):
        piv = None
        for r in range(rank, rows):
            if M[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        M[rank], M[piv] = M[piv], M[rank]
        pv = M[rank][c]
        M[rank] = [x / pv for x in M[rank]]
        for r in range(rows):
            if r != rank and M[r][c] != 0:
                f = M[r][c]
                M[r] = [M[r][k] - f * M[rank][k] for k in range(cols)]
        rank += 1
    return rank


def t03_hyper() -> dict:
    """超譜樹：超圖 Laplacian 的零特徵值 = 連通分量數；λ_max = 2 ⇔ 二分。

    定理 3.1：dim ker L = 連通分量數（以同慣性精確矩陣的秩驗證；殘差 0）。
    定理 3.2（Chung）：對簡單圖，λ_max(L_norm) = 2 ⇔ 某分量為二分（窮舉 4 節點圖）。
    定理 3.3：L 的譜 ⊂ [0, 2]（所有案例驗證）。
    """
    cases = []
    H1 = [[0, 1, 2], [2, 3], [2, 4, 5]]        # 超樹（Berge-acyclic）
    H2 = [[0, 1, 2], [3, 4]]                   # 兩個分量
    bip = [[0, 1], [1, 2], [2, 3], [3, 0]]
    nonbip = [[0, 1], [1, 2], [2, 0]]
    for name, n, H in (("hypertree", 6, H1), ("two_components", 5, H2),
                       ("bipartite_cycle", 4, bip), ("triangle", 3, nonbip)):
        Lf = hyper_laplacian(n, H)
        Le = hyper_laplacian_exact(n, H)
        sp = sorted(L5.spectrum(Lf))
        cases.append({"name": name, "n": n, "components": _components(n, H),
                      "nullity": n - _rank_frac(Le),
                      "lambda_max": sp[-1], "lambda_min": sp[0],
                      "in_unit_interval": all(-1e-9 <= x <= 2.0 + 1e-9 for x in sp),
                      "spectrum": sp})
    enum = _lambda_max_vs_bipartite(4)
    return {"kind": "hyper", "topic": "T3", "cases": cases, "graph_enum": enum,
            "bipartite_iff": enum["mismatches"] == 0,
            "nullity_matches_components": all(c["nullity"] == c["components"]
                                              for c in cases),
            "spectra_in_unit_interval": all(c["in_unit_interval"] for c in cases)}


def _components(n: int, hedges) -> int:
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in hedges:
        for v in e[1:]:
            a, b = find(e[0]), find(v)
            if a != b:
                parent[a] = b
    return len({find(v) for v in range(n)})


def _lambda_max_vs_bipartite(n: int) -> dict:
    """窮舉 n 節點簡單圖，檢查 λ_max(L_norm) = 2 ⇔ 二分（Chung 定理）。"""
    pairs = list(itertools.combinations(range(n), 2))
    checked = 0
    mism = 0
    skipped = 0
    for mask in range(1 << len(pairs)):
        edges = [pairs[i] for i in range(len(pairs)) if mask >> i & 1]
        if not edges:            # 無邊圖：d(v)=0，L=0，定理前提不成立
            skipped += 1
            continue
        L = hyper_laplacian(n, [[a, b] for a, b in edges])
        sp = L5.spectrum(L)
        lam = max(sp) if sp else 0.0
        bip = _is_bipartite(n, edges)
        checked += 1
        if (abs(lam - 2.0) < 1e-9) != bip:
            mism += 1
    return {"graphs": checked, "mismatches": mism, "skipped_edgeless": skipped}


def _is_bipartite(n: int, edges) -> bool:
    color = {}
    adj = {i: [] for i in range(n)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    for s in range(n):
        if s in color:
            continue
        color[s] = 0
        stack = [s]
        while stack:
            v = stack.pop()
            for w in adj[v]:
                if w not in color:
                    color[w] = 1 - color[v]
                    stack.append(w)
                elif color[w] == color[v]:
                    return False
    return True


# --------------------------------------------------------------------------- #
# T4 動態量子圖譜重構樹：星狀量子圖的世俗方程與 Weyl 律
# --------------------------------------------------------------------------- #


def _secular_det(k: float, lengths) -> float:
    """世俗行列式（無極點形式）：2n 個未知數 (a_i, b_i)。

    方程：b_i − b_1 = 0（n−1 條連續性）、a_i sin(kL_i) + b_i cos(kL_i) = 0
    （n 條葉端 Dirichlet）、Σ_i a_i = 0（中心 Kirchhoff）⇒ det = 0。
    等價於 Σ_i cot(k L_i) = 0，但對所有 k 都連續（後者在 sin(kL_i)=0 有極點）。
    """
    n = len(lengths)
    M = [[0.0] * (2 * n) for _ in range(2 * n)]
    row = 0
    for i in range(1, n):                      # 連續性：b_i = b_1
        M[row][2 * i + 1] = 1.0
        M[row][1] = -1.0
        row += 1
    for i in range(n):                         # 葉端 Dirichlet
        M[row][2 * i] = math.sin(k * lengths[i])
        M[row][2 * i + 1] = math.cos(k * lengths[i])
        row += 1
    for i in range(n):                         # Kirchhoff：a_1 + ... + a_n = 0
        M[row][2 * i] = 1.0
    return exact_det(M)


def _qgraph_roots(lengths, kmax: float, samples: int = 3000) -> list[float]:
    """以世俗行列式的變號掃描 + 二分法求特徵值（k>0）。"""
    xs = [kmax * i / samples for i in range(samples + 1)]
    ys = [_secular_det(x, lengths) for x in xs]
    scale = max(abs(y) for y in ys) or 1.0
    ys = [y / scale for y in ys]
    roots = []
    for i in range(len(xs) - 1):
        if ys[i] == 0.0 and xs[i] > 1e-9:
            roots.append(xs[i])
        elif ys[i] * ys[i + 1] < 0:
            lo, hi = xs[i], xs[i + 1]
            for _ in range(70):
                mid = 0.5 * (lo + hi)
                if _secular_det(lo, lengths) * _secular_det(mid, lengths) <= 0:
                    hi = mid
                else:
                    lo = mid
            r = 0.5 * (lo + hi)
            if r > 1e-9:
                roots.append(r)
    out = []
    for r in roots:
        if not out or abs(r - out[-1]) > 1e-6:
            out.append(r)
    return out


def _star_fd_eigs(lengths, m: int = 24, k: int = 4) -> list[float]:
    """星狀量子圖的有限差分／有限元素離散（第三軌）。

    節點：0 = 中心，每邊 m 個內點，葉端取 Dirichlet（消去）。
    剛度矩陣 K 為權重 1/h_i 的圖 Laplacian，質量矩陣 M 為集中質量
    （內點 h_i、兩端 h_i/2）。解廣義問題 K u = λ M u ⇔ 對稱化
    M^{−1/2} K M^{−1/2} 的特徵問題，特徵值 → k²。
    """
    hs = [L / (m + 1) for L in lengths]
    offs, tot = [], 1
    for _ in hs:
        offs.append(tot)
        tot += m
    n = tot
    K = [[0.0] * n for _ in range(n)]
    M = [0.0] * n
    M[0] = sum(h / 2.0 for h in hs)
    for e, h in enumerate(hs):
        base = offs[e]
        w = 1.0 / h
        # 中心 ↔ 第一個內點
        K[0][0] += w
        K[0][base] -= w
        K[base][0] -= w
        K[base][base] += w
        M[base] += h
        for j in range(1, m):
            K[base + j - 1][base + j - 1] += w
            K[base + j - 1][base + j] -= w
            K[base + j][base + j - 1] -= w
            K[base + j][base + j] += w
            M[base + j] += h
        # 最後一個內點 ↔ 葉（Dirichlet 0）
        K[base + m - 1][base + m - 1] += w
        M[base + m - 1] -= h / 2.0
    # 對稱化
    sq = [math.sqrt(x) for x in M]
    A = [[K[i][j] / (sq[i] * sq[j]) for j in range(n)] for i in range(n)]
    w, _ = N.jacobi_eigen(A)
    return sorted(w)[:k]


def _decoupled_roots(lengths, kmax: float, tol: float = 1e-9) -> list[tuple[float, int]]:
    """解耦分支的封閉形式：至少兩條邊同時滿足 sin(k L_i) = 0 的 k，附重數 |S|−1。

    取 c = 0 後，S = {i : k L_i ∈ πℤ} 上的係數自由，只需 Kirchhoff Σ_{i∈S} a_i = 0，
    故重數為 |S| − 1。此類 k 是 Σ cot(k L_i) 的極點，故被 Σcot 形式漏掉。
    """
    out = []
    n = len(lengths)
    mmax = [int(kmax * L / math.pi) + 2 for L in lengths]
    for i in range(n):
        for mi in range(1, mmax[i] + 1):
            k = math.pi * mi / lengths[i]
            if k > kmax + 1e-12:
                break
            S = [j for j in range(n) if abs(k * lengths[j] / math.pi
                                          - round(k * lengths[j] / math.pi)) < tol]
            if len(S) >= 2:
                out.append((k, len(S) - 1))
    merged: list[tuple[float, int]] = []
    for k, mult in sorted(out):
        if merged and abs(k - merged[-1][0]) < 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], mult))
        else:
            merged.append((k, mult))
    return merged


def _full_spectrum(lengths, kmax: float) -> list[float]:
    """完整譜（含重數）：一般分支（det 變號求根）∪ 解耦分支（封閉形式）。"""
    generic = _qgraph_roots(lengths, kmax)
    dec = _decoupled_roots(lengths, kmax)
    ks = list(generic)
    for k, mult in dec:
        if not any(abs(k - g) < 1e-7 for g in ks):
            ks.extend([k] * mult)
        else:
            ks.extend([k] * max(mult - 1, 0))
    return sorted(ks)


def t04_quantum_graph(lengths=(1.0, 2.0, 1.5), kmax: float = 20.0) -> dict:
    """星狀量子圖（metric graph）的譜結構。

    定理 4.1（世俗行列式）：ψ_i = a_i sin(kx) + b_i cos(kx)，連續性 b_i = b_1、
    葉端 Dirichlet、中心 Kirchhoff Σ a_i = 0 給出 2n×2n 子系統，特徵值 ⇔ det M(k) = 0。
    定理 4.2（一般／解耦分支分裂）：Σ_i cot(k L_i) = 0 只涵蓋 c ≠ 0 的一般分支；
    至少兩條邊同時 sin(k L_i) = 0 時另有解耦分支，重數 |S| − 1，Σcot 在此為極點而漏掉。
    兩支合起來 = 完整譜（與有限差分的計數與位置都吻合）。
    定理 4.3（差分交叉驗證）：最低數個 k² 與有限差分離散 Laplacian 低頻譜一致。
    """
    L = list(lengths)
    generic = _qgraph_roots(L, kmax)
    dec = _decoupled_roots(L, kmax)
    spec = _full_spectrum(L, kmax)
    es = [k * k for k in spec]
    fd = _star_fd_eigs(L, m=24, k=min(5, len(es)))
    n_cmp = min(len(es), len(fd))
    rel = [abs(es[i] - fd[i]) / fd[i] for i in range(n_cmp) if fd[i] > 0]
    # 一致性檢查：非解耦的求根點必須滿足 Σcot = 0
    generic_ok = True
    for k in generic:
        if any(abs(k - d) < 1e-7 for d, _ in dec):
            continue
        zeros = [abs(math.sin(k * L[i])) < 1e-6 for i in range(len(L))]
        if sum(zeros) >= 2:
            continue
        tot = sum(math.cos(k * L[i]) / math.sin(k * L[i])
                  for i in range(len(L)) if not zeros[i])
        if abs(tot) > 1e-4:
            generic_ok = False
    return {"kind": "qgraph", "topic": "T4", "lengths": L,
            "n_generic": len(generic), "n_decoupled": sum(m for _, m in dec),
            "n_eigs": len(spec),
            "n_overlap": len(generic) + sum(m for _, m in dec) - len(spec),
            "first_roots": [round(x, 6) for x in spec[:6]],
            "first_energies": es[:5], "fd_energies": fd,
            "fd_max_rel_err": max(rel) if rel else None,
            "decoupled_first": [round(d, 6) for d, _ in dec[:4]],
            "generic_roots_satisfy_cot": generic_ok}


# --------------------------------------------------------------------------- #
# T5 動態分子圖遞迴譜分解樹：Hückel 譜
# --------------------------------------------------------------------------- #


def t05_molecular(n: int = 6) -> dict:
    """Hückel 分子軌域：π 能階 = 分子圖鄰接矩陣的特徵值。

    定理 5.1（線性多烯）：路徑 P_n 的特徵值 λ_k = 2cos(kπ/(n+1))，k = 1..n。
    定理 5.2（遞迴分解）：對樹狀分子，P_T = x P_{T−v} − Σ_{u∼v} P_{T−v−u}
    與 Faddeev–LeVerrier 精確特徵多項式一致（殘差 0）。
    定理 5.3（動態加鍵的交錯）：加一條鍵後 λ_i(A) ≤ λ_i(A+E) ≤ λ_{i+1}(A)。
    """
    P = L5.path_tree(n)
    A = L5.adjacency_matrix(P)
    sp = L5.spectrum(A)
    closed = sorted((2 * math.cos(k * math.pi / (n + 1)) for k in range(1, n + 1)),
                    reverse=True)
    gap = max(abs(a - b) for a, b in zip(sp, closed))
    cp = L5.charpoly_exact(A)
    mp = L5.matching_poly(P)
    poly_agree = list(reversed(cp)) == mp
    # 支鏈分子：1,3-丁二烯 + 甲基（仍是樹）
    br = L5.make_tree(6, [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5)])
    cp_br = L5.charpoly_exact(L5.adjacency_matrix(br))
    mp_br = L5.matching_poly(br)
    # 動態：加一條鍵（Laplacian 的 PSD 更新）⇒ 所有特徵值單調不減
    Lap = L5.laplacian_matrix(P)
    Lap2 = [row[:] for row in Lap]
    Lap2[0][0] += 1
    Lap2[n - 1][n - 1] += 1
    Lap2[0][n - 1] -= 1
    Lap2[n - 1][0] -= 1
    sl = sorted(L5.spectrum(Lap))
    sl2 = sorted(L5.spectrum(Lap2))
    interl = all(b >= a - 1e-9 for a, b in zip(sl, sl2))
    huckel = sum(abs(x) for x in sp)
    return {"kind": "molecular", "topic": "T5", "n": n,
            "spectrum": sp, "closed_form_gap": gap,
            "poly_agree": poly_agree, "branched_poly_agree": list(reversed(cp_br)) == mp_br,
            "huckel_energy": huckel,
            "interlacing_after_edge": interl,
            "fiedler_before": sl[1] if len(sl) > 1 else None,
            "fiedler_after": sl2[1] if len(sl2) > 1 else None}


# --------------------------------------------------------------------------- #
# T6 張量譜樹：展開矩陣譜與多線性截斷誤差
# --------------------------------------------------------------------------- #


def t06_tensor(shape=(3, 3, 3), rank: int = 2, cut: int = 2) -> dict:
    """張量譜樹（TT／多線性秩）。

    定理 6.1（截斷誤差精確式）：以 mode-1 前 ``cut`` 個左奇異向量投影，
        ‖T − P_cut T‖_F² = Σ_{i>cut} σ_i²（殘差 0）。
    定理 6.2（秩-1 ⇒ 所有 TT 秩為 1）。
    定理 6.3（TT 秩上界）：各 mode 展開秩 ≤ CP 秩。
    """
    a = [[1.0, 0.5], [0.3, -1.0], [0.0, 2.0]][:shape[0]]
    b = [[0.5, -0.3], [1.2, 0.1], [0.4, 0.7]][:shape[1]]
    c = [[0.9, 0.2], [-0.6, 1.1], [0.3, -0.8]][:shape[2]]
    tensors = {}
    for rk in (rank, 1):
        T = [[[sum(a[i][m] * b[j][m] * c[k][m] for m in range(rk))
               for k in range(shape[2])] for j in range(shape[1])]
             for i in range(shape[0])]
        tensors[rk] = T
    T = tensors[rank]
    X = _unfold(T, 0)
    XXt = [[sum(X[i][t] * X[j][t] for t in range(len(X[0]))) for j in range(len(X))]
           for i in range(len(X))]
    w, V = N.jacobi_eigen(XXt)
    order = sorted(range(len(w)), key=lambda i: -w[i])
    sigma = [math.sqrt(max(w[i], 0.0)) for i in order]
    keep = order[:cut]
    tail_sq = sum(x * x for i, x in enumerate(sigma) if i >= cut)
    m, cols = len(X), len(X[0])
    # 每個保留方向對每個行向量（= X 的行）的係數 u·x_t
    coef = [[sum(V[i][cc] * X[i][t] for i in range(m)) for t in range(cols)]
            for cc in keep]
    proj = [[sum(V[i][cc] * coef[ci][t] for ci, cc in enumerate(keep))
             for t in range(cols)] for i in range(m)]
    err_sq = sum((X[i][t] - proj[i][t]) ** 2
                 for i in range(len(X)) for t in range(len(X[0])))
    ranks = [_numeric_rank(_unfold(T, m)) for m in range(3)]
    ranks1 = [_numeric_rank(_unfold(tensors[1], m)) for m in range(3)]
    return {"kind": "tensor", "topic": "T6", "shape": list(shape),
            "cp_rank": rank, "sigma": sigma, "tt_ranks": ranks,
            "multilinear_rank": max(ranks), "cut": cut,
            "tail_sq": tail_sq, "proj_sq": err_sq,
            "error_residual": abs(tail_sq - err_sq),
            "rank_bound_holds": max(ranks) <= rank,
            "rank_one_tt_ranks": ranks1,
            "rank_one_is_rank_one": max(ranks1) == 1}


def _unfold(T, mode: int):
    s0, s1, s2 = len(T), len(T[0]), len(T[0][0])
    if mode == 0:
        return [[T[i][j][k] for j in range(s1) for k in range(s2)] for i in range(s0)]
    if mode == 1:
        return [[T[i][j][k] for i in range(s0) for k in range(s2)] for j in range(s1)]
    return [[T[i][j][k] for i in range(s0) for j in range(s1)] for k in range(s2)]


def _numeric_rank(M, tol: float = 1e-8) -> int:
    """數值秩（列簡化 + 容差）。"""
    A = [list(map(float, row)) for row in M]
    rows, cols = len(A), len(A[0])
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if abs(A[i][c]) > tol:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        pv = A[r][c]
        A[r] = [x / pv for x in A[r]]
        for i in range(rows):
            if i != r and abs(A[i][c]) > 0:
                f = A[i][c]
                A[i] = [A[i][k] - f * A[r][k] for k in range(cols)]
        r += 1
    return r


# --------------------------------------------------------------------------- #
# T7 動態質譜裂解樹：裂解樹 DP 與暴力枚舉
# --------------------------------------------------------------------------- #

FRAG_LOSSES = {18: "H2O", 28: "CO", 44: "CO2", 17: "NH3", 46: "HCOOH"}


def t07_fragtree(precursor: int = 136,
                 peaks=(136, 118, 100, 90, 72, 44, 28)) -> dict:
    """質譜裂解樹（fragmentation tree）的動態規劃。

    定理 7.1（DAG 上的最佳裂解樹）：質量遞減給出 DAG，加性分數下
        best[v] = max_{u: m_u > m_v} (best[u] + [m_u − m_v ∈ L])
    為精確最佳解；與全枚舉所有父節點指派一致（殘差 0）。
    定理 7.2（質量平衡）：沿任一路徑的損失和 = 端點質量差。
    """
    masses = sorted({int(m) for m in peaks}, reverse=True)
    allowed = set(FRAG_LOSSES)
    # DP（由重到輕）
    best = {m: (0, None) for m in masses}
    for v in masses:
        for u in masses:
            if u <= v:
                continue
            gain = best[u][0] + (1 if (u - v) in allowed else 0)
            if gain > best[v][0]:
                best[v] = (gain, u)
    dp_edges = [(best[m][1], m) for m in masses if m != masses[0]]
    dp_score = sum(1 for (u, v) in dp_edges if (u - v) in allowed)
    # 暴力：所有父節點指派
    options = {m: [u for u in masses if u > m] for m in masses if m != masses[0]}
    keys = sorted(options)
    brute_best = -1
    brute_edges = None
    for combo in itertools.product(*[options[k] for k in keys]):
        score = sum(1 for (k, u) in zip(keys, combo) if (u - k) in allowed)
        if score > brute_best:
            brute_best, brute_edges = score, list(zip(combo, keys))
    # 質量平衡檢查
    parent = {m: best[m][1] for m in masses if m != masses[0]}
    balance_ok = True
    for m in masses:
        if m == masses[0]:
            continue
        total, cur = 0, m
        steps = 0
        while parent.get(cur) is not None and steps < 20:
            total += parent[cur] - cur
            cur = parent[cur]
            steps += 1
        if cur - m != total:
            balance_ok = False
    explained = sum(1 for (u, v) in dp_edges if (u - v) in allowed)
    return {"kind": "fragtree", "topic": "T7", "precursor": precursor,
            "peaks": masses, "n_peaks": len(masses),
            "dp_score": dp_score,
            "brute_score": brute_best,
            "score_residual": abs(dp_score - brute_best),
            "explained": explained,
            "losses": [FRAG_LOSSES.get(u - v, f"?{u - v}") for (u, v) in dp_edges],
            "edges": [[u, v] for (u, v) in dp_edges],
            "mass_balance_ok": balance_ok,
            "n_assignments": len(list(itertools.product(*[options[k] for k in keys])))}


# --------------------------------------------------------------------------- #
# T8 譜聚類樹：Fiedler 遞迴二分與 Cheeger 不等式
# --------------------------------------------------------------------------- #


def _norm_laplacian(n: int, edges):
    A = [[0.0] * n for _ in range(n)]
    for a, b in edges:
        A[a][b] = A[b][a] = 1.0
    d = [sum(A[i]) for i in range(n)]
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                L[i][i] = 1.0 if d[i] > 0 else 0.0
            elif d[i] > 0 and d[j] > 0:
                L[i][j] = -A[i][j] / math.sqrt(d[i] * d[j])
    return L, d


def _conductance(n, edges, S) -> float:
    S = set(S)
    vol = 0.0
    cut = 0
    deg = {i: 0 for i in range(n)}
    for a, b in edges:
        deg[a] += 1
        deg[b] += 1
        if (a in S) != (b in S):
            cut += 1
    for i in S:
        vol += deg[i]
    tot = sum(deg.values())
    if vol == 0 or tot - vol == 0:
        return 1.0
    return cut / min(vol, tot - vol)


def t08_spectral_cluster(n_clique: int = 5, recursive: int = 2) -> dict:
    """譜聚類樹：Fiedler 向量 → 掃描切割 → Cheeger 不等式。

    定理 8.1（Cheeger）：λ2/2 ≤ h(G) ≤ sqrt(2 λ2)，h 為正規化 Cheeger 常數。
    定理 8.2（掃描切割近似最佳）：Fiedler 排序的掃描切割值落在上述界內。
    定理 8.3（遞迴二分）：去掉橋後各連通塊的 λ2 遠大於整圖 λ2。
    """
    k = n_clique
    edges = []
    for a in range(k):
        for b in range(a + 1, k):
            edges.append((a, b))
            edges.append((a + k, b + k))
    edges.append((0, k))                     # 橋
    n = 2 * k
    L, d = _norm_laplacian(n, edges)
    w, V = N.jacobi_eigen(L)
    order = sorted(range(n), key=lambda i: w[i])
    lam2 = w[order[1]]
    fiedler = [V[i][order[1]] for i in range(n)]
    idx = sorted(range(n), key=lambda i: fiedler[i])
    best = None
    for cut_at in range(1, n):
        S = idx[:cut_at]
        h = _conductance(n, edges, S)
        if best is None or h < best[0]:
            best = (h, S)
    h_best, S_best = best
    cheeger_lower = lam2 / 2.0
    cheeger_upper = math.sqrt(2.0 * lam2)
    # 遞迴二分：檢查切出的兩塊
    blocks = [sorted(S_best), sorted(set(range(n)) - set(S_best))]
    sub = []
    for blk in blocks:
        e2 = [(a, b) for a, b in edges if a in blk and b in blk]
        idx_map = {v: i for i, v in enumerate(blk)}
        e2 = [(idx_map[a], idx_map[b]) for a, b in e2]
        L2, _ = _norm_laplacian(len(blk), e2)
        w2, _ = N.jacobi_eigen(L2)
        s2 = sorted(w2)
        sub.append({"size": len(blk), "lambda2": s2[1] if len(s2) > 1 else 0.0})
    return {"kind": "cluster", "topic": "T8", "n": n, "m_edges": len(edges),
            "lambda2": lam2, "fiedler_gap": w[order[1]],
            "cheeger_h": h_best, "cheeger_lower": cheeger_lower,
            "cheeger_upper": cheeger_upper,
            "cheeger_holds": cheeger_lower - 1e-9 <= h_best <= cheeger_upper + 1e-9,
            "block_sizes": [len(b) for b in blocks],
            "block_lambda2": sub,
            "recursion_improves": all(s["lambda2"] > lam2 for s in sub)}


# --------------------------------------------------------------------------- #
# T9 動態譜樹：交錯定理與 Laplacian 單調性
# --------------------------------------------------------------------------- #


def t09_dynamic_spectrum(n: int = 7, added_edges=None) -> dict:
    """動態譜樹：刪點交錯、加邊單調。

    定理 9.1（Cauchy 交錯）：A 為對稱矩陣、A_{-v} 為刪去一行一列的主子矩陣，
        λ_i(A) ≥ λ_i(A_{-v}) ≥ λ_{i+1}(A)。
    定理 9.2（Laplacian 單調）：加邊 L' = L + (e_i − e_j)(e_i − e_j)ᵀ 為 PSD 更新，
        故 λ_k(L') ≥ λ_k(L)。
    """
    if added_edges is None:
        added_edges = [(0, n - 1), (0, n - 2), (0, n - 3)]
    added_edges = [(a, b) for (a, b) in added_edges if a < n and b < n and a != b]
    T = L5.path_tree(n)
    A = L5.adjacency_matrix(T)
    spA = L5.spectrum(A)
    interlace_ok = True
    worst = 0.0
    for v in range(n):
        sub = [[A[i][j] for j in range(n) if j != v] for i in range(n) if i != v]
        spS = L5.spectrum(sub)
        for i in range(len(spS)):
            lo, hi = spS[i], spS[i + 1] if i + 1 < len(spS) else None
            if spA[i] < spS[i] - 1e-9:
                interlace_ok = False
                worst = max(worst, spS[i] - spA[i])
            if i + 1 < len(spA) and spA[i + 1] > spS[i] + 1e-9:
                interlace_ok = False
                worst = max(worst, spA[i + 1] - spS[i])
    Lap = L5.laplacian_matrix(T)
    cur = [row[:] for row in Lap]
    mono_ok = True
    fiedlers = [sorted(L5.spectrum(cur))[1]]
    for (a, b) in added_edges:
        if cur[a][b] != 0:
            continue
        cur[a][a] += 1
        cur[b][b] += 1
        cur[a][b] -= 1
        cur[b][a] -= 1
        new_sp = sorted(L5.spectrum(cur))
        old_sp = sorted(L5.spectrum([[cur[i][j] - (1 if i == j and i in (a, b) else 0)
                                      + (1 if i != j and {i, j} == {a, b} else 0)
                                      for j in range(n)] for i in range(n)]))
        if any(new_sp[i] < old_sp[i] - 1e-9 for i in range(n)):
            mono_ok = False
        fiedlers.append(new_sp[1])
    return {"kind": "dynspec", "topic": "T9", "n": n,
            "spectrum": spA, "interlacing_holds": interlace_ok,
            "interlacing_violation": worst,
            "laplacian_monotone": mono_ok,
            "fiedler_track": fiedlers,
            "fiedler_increasing": all(fiedlers[i] <= fiedlers[i + 1] + 1e-9
                                      for i in range(len(fiedlers) - 1))}


# --------------------------------------------------------------------------- #
# T10 動態共譜樹：共譜不合同對與嫁接不變性
# --------------------------------------------------------------------------- #


def t10_cospectral(nmax: int = 10, graft: int = 3) -> dict:
    """動態共譜樹。

    定理 10.1（共譜不合同存在）：8 節點樹中存在特徵多項式相同但不同構的樹對
        （以 Fraction 特徵多項式精確判定）。
    定理 10.2（嫁接不變性，Schwenk 型）：對共譜樹對中「對應位置」接上同一棵樹，
        共譜性保持（以精確特徵多項式驗證嫁接後仍共譜）。
    """
    pair = None
    counts = []
    for n in range(2, nmax + 1):
        trees = L5.all_trees(n)
        counts.append({"n": n, "trees": len(trees)})
        groups = {}
        for t in trees:
            key = tuple(L5.charpoly_exact(L5.adjacency_matrix(t)))
            groups.setdefault(key, []).append(t)
        for key, grp in groups.items():
            if len(grp) >= 2 and pair is None:
                a, b = grp[0], grp[1]
                if not L5.is_isomorphic(a, b):
                    pair = (n, a, b, list(key))
    if pair is None:
        return {"kind": "cospectral", "topic": "T10", "found": False,
                "counts": counts}
    n, t1, t2, poly = pair
    keep = 0
    tried = 0
    example = None
    for v in range(n):
        for w in range(n):
            tried += 1
            g1 = _graft_tail(t1, v, graft)
            g2 = _graft_tail(t2, w, graft)
            p1 = L5.charpoly_exact(L5.adjacency_matrix(g1))
            p2 = L5.charpoly_exact(L5.adjacency_matrix(g2))
            if p1 == p2 and not L5.is_isomorphic(g1, g2):
                keep += 1
                if example is None:
                    example = [v, w]
    return {"kind": "cospectral", "topic": "T10", "found": True, "n": n,
            "counts": counts, "poly": [str(x) for x in poly],
            "isomorphic": L5.is_isomorphic(t1, t2),
            "same_spectrum": _same_spectrum(L5.spectrum(L5.adjacency_matrix(t1)),
                                            L5.spectrum(L5.adjacency_matrix(t2))),
            "walk_invariants": _walks(t1),
            "walks_equal": _walks(t1) == _walks(t2),
            "subtree_spectra_differ": _subtree_spectra(t1) != _subtree_spectra(t2),
            "graft_len": graft, "graft_tried": tried, "graft_preserving": keep,
            "graft_example": example,
            "t1_edges": t1["edges"], "t2_edges": t2["edges"]}


def _same_spectrum(a, b, tol: float = 1e-8) -> bool:
    return len(a) == len(b) and all(abs(x - y) < tol for x, y in zip(sorted(a), sorted(b)))


def _walks(tree: dict, k: int = 6) -> list[int]:
    """閉走道數 tr(A^k)（精確整數）：共譜的必要條件。"""
    A = L5.adjacency_matrix(tree)
    n = tree["n"]
    M = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    out = []
    for _ in range(k):
        M = [[sum(M[i][t] * A[t][j] for t in range(n)) for j in range(n)]
             for i in range(n)]
        out.append(sum(M[i][i] for i in range(n)))
    return out


def _subtree_spectra(tree: dict) -> list:
    """連通子樹（≥3 節點）的特徵多項式多重集：比譜更細的不變量。"""
    out = []
    for nodes in L5.connected_subsets(tree):
        if len(nodes) < 3:
            continue
        sub = L5.induced(tree, nodes)
        out.append(tuple(str(x) for x in L5.charpoly_exact(L5.adjacency_matrix(sub))))
    return sorted(out)


def _graft_tail(tree: dict, v: int, length: int) -> dict:
    """在頂點 v 接上一條長度 length 的路徑（共同尾）。"""
    edges = [tuple(e) for e in tree["edges"]]
    n = tree["n"]
    prev = v
    for _ in range(length):
        edges.append((prev, n))
        prev = n
        n += 1
    return L5.make_tree(n, edges)


# --------------------------------------------------------------------------- #
# T11 基因因子：系譜親緣係數與遺傳率（育種者方程）
# --------------------------------------------------------------------------- #

T11_PED = {0: (None, None), 1: (None, None), 2: (0, 1), 3: (0, 1),
           4: (None, None), 5: (2, 4), 6: (None, None), 7: (3, 6), 8: (5, 7)}


def kinship_matrix(ped: dict, n: int) -> list[list[Fraction]]:
    """親緣（kinship）係數矩陣，精確 Fraction。

    Φ_ii = (1 + F_i)/2、Φ_ij = (1/2)(Φ_{f_j,i} + Φ_{m_j,i})（父或母缺 → 該項 0）。
    遞迴要求父母索引小於子代索引（拓撲序）。
    """
    Phi = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        f, m = ped.get(i, (None, None))
        for j in range(i + 1):
            if j == i:
                F = Phi[f][m] if (f is not None and m is not None) else Fraction(0)
                Phi[i][i] = (1 + F) / 2
            else:
                x = Phi[f][j] if f is not None else Fraction(0)
                y = Phi[m][j] if m is not None else Fraction(0)
                Phi[i][j] = Phi[j][i] = (x + y) / 2
    return Phi


def _path_kinship(ped: dict, n: int, i: int, j: int, F: dict) -> Fraction:
    """路徑公式：Φ_ij = Σ_{簡單路徑} (1/2)^{邊數+1} (1+F_A)。

    路徑必須「先沿父／母鏈向上、再沿子代鏈向下」；A 為折返點
    （全為上升步時 A = j，全為下降步時 A = i）。
    """
    parents = {v: [p for p in ped.get(v, (None, None)) if p is not None] for v in range(n)}
    children = {v: [] for v in range(n)}
    for v, ps in parents.items():
        for p in ps:
            children[p].append(v)
    total = Fraction(0)

    def dfs(v, visited, edges, mode, top):
        nonlocal total
        if mode == "up":
            for w in parents[v]:
                if w in visited:
                    continue
                if w == j:
                    total += Fraction(1, 2 ** (edges + 2)) * (1 + F.get(j, Fraction(0)))
                else:
                    dfs(w, visited | {w}, edges + 1, "up", top)
        for w in children[v]:
            if w in visited:
                continue
            new_top = v if mode == "up" else top
            if w == j:
                total += Fraction(1, 2 ** (edges + 2)) * (1 + F.get(new_top, Fraction(0)))
            else:
                dfs(w, visited | {w}, edges + 1, "down", new_top)

    dfs(i, frozenset([i]), 0, "up", None)
    return total


def t11_genefactors(ped=None, n: int = 9, p: Fraction = Fraction(1, 3),
                    a: Fraction = Fraction(1), d: Fraction = Fraction(0, 1),
                    threshold: int = 1) -> dict:
    """基因因子：親緣係數（遞迴 vs 路徑公式）與育種者方程。

    定理 11.1（親緣遞迴）：Φ_ii = (1+F_i)/2、Φ_ij = (Φ_{f_j i} + Φ_{m_j i})/2，
        與路徑公式 Σ_A (1+F_A)/2·w_i[A]·w_j[A] 完全一致（殘差 0）。
    定理 11.2（近交係數）：F_i = Φ_{f_i m_i}；初表兄妹之子 F = 1/16。
    定理 11.3（育種值）：V_A = 2pqα²（直接枚舉育種值即可驗證）。
    定理 11.4（育種者方程）：R = h²·S，加性（d = 0）時精確成立；d ≠ 0 時的
        偏差由非加性（顯性）部分給出。
    """
    P = dict(ped or T11_PED)
    Phi = kinship_matrix(P, n)
    F = {}
    for i in range(n):
        f, m = P.get(i, (None, None))
        F[i] = Phi[f][m] if (f is not None and m is not None) else Fraction(0)
    max_res = Fraction(0)
    for i in range(n):
        for j in range(i + 1, n):
            r = abs(Phi[i][j] - _path_kinship(P, n, i, j, F))
            max_res = max(max_res, r)
    # 單一位點遺傳模型
    q = 1 - p
    alpha = a + d * (q - p)
    geno_freq = {0: p * p, 1: 2 * p * q, 2: q * q}       # 0 = AA, 1 = Aa, 2 = aa
    eff = {0: a, 1: d, 2: -a}
    bv = {0: 2 * q * alpha, 1: (q - p) * alpha, 2: -2 * p * alpha}   # 育種值
    mean_p = sum(geno_freq[g] * eff[g] for g in eff)
    V_P = sum(geno_freq[g] * (eff[g] - mean_p) ** 2 for g in eff)
    V_A = sum(geno_freq[g] * bv[g] ** 2 for g in eff)     # 育種值均值 = 0
    V_D = V_P - V_A
    h2 = V_A / V_P if V_P else Fraction(0)
    # 截斷選拔：選表現型 ≥ threshold 的個體，隨機交配
    sel = [g for g in eff if eff[g] >= threshold]
    p_sel = sum(geno_freq[g] for g in sel)
    S = Fraction(0)
    R = Fraction(0)
    if p_sel:
        mean_sel = sum(geno_freq[g] * eff[g] for g in sel) / p_sel
        S = mean_sel - mean_p
        # 選中族的等位基因頻率
        def gamete_p(g):        # 產生 A 配子的機率
            return {0: Fraction(1), 1: Fraction(1, 2), 2: Fraction(0)}[g]
        pa = sum(geno_freq[g] * gamete_p(g) for g in sel) / p_sel
        mean_off = (pa * pa * a + 2 * pa * (1 - pa) * d - (1 - pa) ** 2 * a)
        R = mean_off - mean_p
    return {"kind": "genefactors", "topic": "T11", "n": n,
            "kinship_sibs_2_3": str(Phi[2][3]),
            "kinship_cousins_5_7": str(Phi[5][7]),
            "F_inbred_8": str(F[8]),
            "F_expected": str(Fraction(1, 16)),
            "path_recursion_residual": float(max_res),
            "V_A": float(V_A), "V_A_closed": float(2 * p * q * alpha * alpha),
            "V_D": float(V_D), "V_P": float(V_P),
            "V_A_identity_residual": float(abs(V_A - 2 * p * q * alpha * alpha)),
            "V_decomposition_residual": float(abs(V_P - V_A - V_D)),
            "h2": float(h2), "S": float(S), "R": float(R),
            "R_predicted": float(h2 * S), "breeder_residual": float(abs(R - h2 * S))}


# --------------------------------------------------------------------------- #
# T12 家族因子-込代：代際算子的迭代與衰減率
# --------------------------------------------------------------------------- #


def t12_family_generations(gens: int = 12, ped=None, n: int = 9) -> dict:
    """家族因子—込代：代際算子的特徵值 {1, 1/2}。

    定理 12.1（祖源比例）：連續回交代下創始血統比例 = 2^{−g}（精確）。
    定理 12.2（關係係數衰減）：r_g = 2·Φ_g = 2^{−g}，log₂ 斜率 = −1。
    定理 12.3（算子譜）：T = [[1/2, 0], [1/2, 1]] 的特徵值為 {1/2, 1}；
        1 對應「總血統守恆」，1/2 為創始血統的衰減率（譜半徑 1，衰減率 1/2）。
    定理 12.4（祖先數）：無近交時第 g 代祖先數 = 2^g（精確整數）。
    """
    anc = [Fraction(1)]
    for _ in range(gens):
        anc.append(anc[-1] / 2)
    exact = all(anc[g] == Fraction(1, 2 ** g) for g in range(gens + 1))
    logs = [math.log2(float(anc[g])) for g in range(1, gens + 1)]
    slope = (logs[-1] - logs[0]) / (gens - 1)
    T = [[Fraction(1, 2), Fraction(0)], [Fraction(1, 2), Fraction(1)]]
    v = [Fraction(1), Fraction(0)]
    traj = []
    for _ in range(gens):
        v = [T[i][0] * v[0] + T[i][1] * v[1] for i in range(2)]
        traj.append(v[0])
    tr = T[0][0] + T[1][1]
    det = T[0][0] * T[1][1] - T[0][1] * T[1][0]
    disc = float(tr * tr - 4 * det)
    lam = sorted([(float(tr) + math.sqrt(disc)) / 2, (float(tr) - math.sqrt(disc)) / 2],
                 reverse=True)
    # 祖先數：無近交 2^g
    counts = [2 ** g for g in range(min(gens, 8) + 1)]
    # T11 系譜中各代的「實際」不同祖先數（近交造成碰撞）
    P = dict(ped or T11_PED)
    actual = []
    frontier = [n - 1]
    for _ in range(4):
        nxt = set()
        for x in frontier:
            f, m = P.get(x, (None, None))
            for p_ in (f, m):
                if p_ is not None:
                    nxt.add(p_)
        actual.append(len(nxt))
        frontier = sorted(nxt)
        if not frontier:
            break
    return {"kind": "family", "topic": "T12", "gens": gens,
            "ancestry_exact_halving": exact,
            "ancestry_first": [float(x) for x in anc[:6]],
            "log2_slope": slope,
            "operator_eigenvalues": lam,
            "decay_rate": lam[1],
            "trajectory_matches": all(traj[g] == anc[g + 1] for g in range(gens)),
            "ancestor_counts_unrelated": counts,
            "ancestor_counts_pedigree": actual,
            "collision_observed": actual[0] > 0 and len(set(actual)) < len(actual)}


# --------------------------------------------------------------------------- #
# H7 硬體配合樹：縮減樹 arity 的能量最佳化（功效能）
# --------------------------------------------------------------------------- #


def hw_reduction_energy(n: int, arity: int, c_op: float = PW.PJ_FP64_FMA,
                        c_x: float = 3.0, payload: int = 8,
                        c_hdr: float = 25.0) -> dict:
    """a 元縮減樹的靜態能量（pJ）。

    內部節點數 = (n−1)/(a−1)，每點做 (a−1) 次加法（合計 n−1 次，與 a 無關）、
    讀入 a 個值（全對全匯流排能量 ∝ a²）、送出 1 個訊息：
        E(a) = (n−1)·[c_op + (c_x·a² + c_msg)/(a−1)]，c_msg = payload·0.9 + c_hdr。
    """
    c_msg = payload * PW.PJ_PER_BYTE_DRAM + c_hdr
    nodes = (n - 1) / (arity - 1)
    per_node = c_op + (c_x * arity * arity + c_msg) / (arity - 1)
    depth = max(1, math.ceil(math.log(n) / math.log(arity)))
    return {"arity": arity, "depth": depth, "nodes": nodes, "c_msg": c_msg,
            "per_node_pj": per_node, "energy_pj": (n - 1) * per_node,
            "compute_pj": -sum([0]) + (n - 1) * c_op,
            "comm_pj": (n - 1) * c_msg / (arity - 1),
            "crossbar_pj": (n - 1) * c_x * arity * arity / (arity - 1)}


def h7_powertree(n: int = 1 << 20, arity_max: int = 16, c_x: float = 3.0,
                 payload: int = 8, c_hdr: float = 25.0) -> dict:
    """硬體配合／功效能：縮減樹 arity 的能量最佳化。

    定理 H7.1（連續鬆弛）：min_a [c_op + (c_x a² + c_msg)/(a−1)] 的駐點
        a* = 1 + sqrt(1 + c_msg/c_x)（解 c_x a² − 2c_x a − c_msg = 0）。
    定理 H7.2（整數最佳）：掃描表格的 |argmin − a*| ≤ 0.5。
    定理 H7.3（節能）：相對二元樹的節能比 1 − E(a*)/E(2)。
    另附 DVFS 最佳電壓下的能量（來自 power.dvfs_optimum）作交叉參考。
    """
    c_msg = payload * PW.PJ_PER_BYTE_DRAM + c_hdr
    table = [hw_reduction_energy(n, a, c_x=c_x, payload=payload, c_hdr=c_hdr)
             for a in range(2, arity_max + 1)]
    best = min(table, key=lambda r: r["energy_pj"])
    closed = 1.0 + math.sqrt(1.0 + c_msg / c_x)

    def E(x: float) -> float:
        return (n - 1) * (PW.PJ_FP64_FMA + (c_x * x * x + c_msg) / (x - 1))

    lo, hi = 1.2, 60.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(300):
        c = hi - gr * (hi - lo)
        d = lo + gr * (hi - lo)
        if E(c) < E(d):
            hi = d
        else:
            lo = c
    golden = 0.5 * (lo + hi)
    binary = hw_reduction_energy(n, 2, c_x=c_x, payload=payload, c_hdr=c_hdr)
    dvfs = PW.dvfs_optimum()
    return {"kind": "powertree", "topic": "H7", "n": n, "c_x": c_x,
            "c_op": PW.PJ_FP64_FMA, "c_msg": c_msg,
            "closed_form_arity": closed, "golden_section": golden,
            "golden_residual": abs(golden - closed),
            "integer_best": best["arity"],
            "integer_offset": abs(best["arity"] - closed),
            "integer_best_energy_pj": best["energy_pj"],
            "binary_energy_pj": binary["energy_pj"],
            "saving_ratio": 1.0 - best["energy_pj"] / binary["energy_pj"],
            "depth_at_best": best["depth"], "depth_binary": binary["depth"],
            "energy_per_leaf_best": best["energy_pj"] / n,
            "dvfs_v_star": dvfs["v_star"], "dvfs_e_star": dvfs["e_star"],
            "table": [{"arity": r["arity"], "depth": r["depth"],
                       "energy_pj": round(r["energy_pj"], 3)} for r in table]}
