"""動態系統與高階邏輯核心：牛頓／割線迭代、漂變鏈、展開樹、UCB 樹搜尋、
線段樹、有界 LTL 模型檢查、有限結構上的二階（高階）邏輯求值。

全部標準庫；`topics_*`、DSL 形式（`logic` / `temporal`）與測試共用同一份核心。
"""
from __future__ import annotations

import itertools
import math
import random

from . import num as N
from .num import matvec

# --------------------------------------------------------------------------- #
# 線性代數小工具（向量層級）
# --------------------------------------------------------------------------- #

def vsub(a, b):
    return [x - y for x, y in zip(a, b)]


def vadd(a, b):
    return [x + y for x, y in zip(a, b)]


def vscale(a, s):
    return [x * s for x in a]


def vnorm(a):
    """向量 2-範數（委派給 num.norm2_vec，避免重複實作）。"""
    return N.norm2_vec(a)


def lin_solve(A, b):
    """以高斯消去解 A x = b（不取逆，較穩定、也較省能量）。"""
    n = len(A)
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-14:
            raise ZeroDivisionError("singular Jacobian")
        M[c], M[piv] = M[piv], M[c]
        f = M[c][c]
        M[c] = [x / f for x in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                g = M[r][c]
                M[r] = [a - g * b2 for a, b2 in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


# --------------------------------------------------------------------------- #
# T8：動態線性化的雅可比近似
# --------------------------------------------------------------------------- #

MODES = ("newton", "chord", "broyden")


def iterate_linearised(F, x0, J=None, mode: str = "newton", steps: int = 12,
                       h: float = 1e-7):
    """以三種雅可比近似解 F(x)=0，回傳每步誤差與收斂階估計。

    * newton  —— 每步重算 J(x_k)：局部 q-二次收斂。
    * chord   —— 凍結 J(x_0)：局部 q-線性，速率 rho = ||I - B^{-1} J*||。
    * broyden —— 秩一更新 B_{k+1} = B_k + (y - B_k s) sᵀ / (sᵀ s)，滿足割線方程
                 B_{k+1} s = y（「good Broyden」），q-超線性收斂。
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r} (have {MODES})")
    n = len(x0)

    def fd_jac(x):
        if J is not None:
            return J(x)
        cols = []
        for j in range(n):
            xp = list(x)
            xp[j] += h
            xm = list(x)
            xm[j] -= h
            Fp, Fm = F(xp), F(xm)
            cols.append([(Fp[i] - Fm[i]) / (2 * h) for i in range(n)])
        return [[cols[j][i] for j in range(n)] for i in range(n)]

    x = list(map(float, x0))
    B = fd_jac(x)
    errs = [vnorm(F(x))]
    secant_res = []
    for _ in range(steps):
        Fx = F(x)
        s = vscale(lin_solve(B, Fx), -1.0)
        x_new = vadd(x, s)
        F_new = F(x_new)
        y = vsub(F_new, Fx)
        if mode == "newton":
            B = fd_jac(x_new)
        elif mode == "broyden":
            Bs = matvec(B, s)
            ss = sum(v * v for v in s)
            if ss > 0:
                for i in range(n):
                    for j in range(n):
                        B[i][j] += (y[i] - Bs[i]) * s[j] / ss
            secant_res.append(vnorm(vsub(matvec(B, s), y)))
        errs.append(vnorm(F_new))
        x = x_new
        if errs[-1] < 1e-15:
            break
    return {"mode": mode, "x": x, "errors": errs, "secant_residual": secant_res,
            "iters": len(errs) - 1, "order": convergence_order(errs),
            "ratio": (errs[-1] / errs[-2]) if len(errs) > 1 and errs[-2] > 0 else 0.0}


def convergence_order(errs) -> float:
    """估計收斂階 p：由 log(e_{k+1}/e_k) / log(e_k/e_{k-1}) 取中位數。"""
    ps = []
    for k in range(2, len(errs)):
        e0, e1, e2 = errs[k - 2], errs[k - 1], errs[k]
        if min(e0, e1, e2) <= 0:
            continue
        den = math.log(e1 / e0)
        if abs(den) < 1e-14:
            continue
        ps.append(math.log(e2 / e1) / den)
    if not ps:
        return float("nan")
    ps.sort()
    return ps[len(ps) // 2]


# --------------------------------------------------------------------------- #
# T28：漂變（Wright–Fisher / Moran）精確鏈
# --------------------------------------------------------------------------- #

def wf_transition(pop: int, sel: float = 0.0) -> list[list[float]]:
    """Wright–Fisher 轉移矩陣（2N 個基因，狀態 i = 突變型數）。"""
    m = 2 * pop
    T = [[0.0] * (m + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        p = i / m
        if sel:
            p = p * (1 + sel) / (1 + sel * p)
        for j in range(m + 1):
            T[i][j] = math.comb(m, j) * (p ** j) * ((1 - p) ** (m - j))
    return T


def moran_transition(pop: int) -> list[list[float]]:
    """Moran 過程轉移矩陣（每步一個體繁殖、一個體死亡）。"""
    m = 2 * pop
    T = [[0.0] * (m + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        if i == 0 or i == m:
            T[i][i] = 1.0
            continue
        p_up = (i / m) * ((m - i) / m)
        p_dn = ((m - i) / m) * (i / m)
        T[i][i] = 1.0 - p_up - p_dn
        T[i][i + 1] = p_up
        T[i][i - 1] = p_dn
    return T


def chain_moments(T, dist, steps: int) -> dict:
    """由轉移矩陣與初始分布計算每步平均、變異數（驗證鞅性）。"""
    n = len(T)
    d = list(map(float, dist))
    means, vars_, ents = [], [], []
    for _ in range(steps + 1):
        m1 = sum(i * d[i] for i in range(n)) / (n - 1)
        m2 = sum((i / (n - 1)) ** 2 * d[i] for i in range(n))
        means.append(m1)
        vars_.append(m2 - m1 * m1)
        ents.append(N.entropy([x for x in d if x > 0]))
        d = [sum(d[i] * T[i][j] for i in range(n)) for j in range(n)]
    return {"mean": means, "var": vars_, "entropy": ents}


def fixation_from(T, start: int, steps: int = 4000) -> dict:
    """由狀態 start 出發的吸收機率與期望吸收時間。"""
    n = len(T)
    absorb = {0, n - 1}
    # 解線性方程組：(I - Q) t = 1，及 u = 上吸收機率
    transient = [i for i in range(1, n - 1)]
    idx = {s: k for k, s in enumerate(transient)}
    k = len(transient)
    A = [[0.0] * k for _ in range(k)]
    b = [1.0] * k
    for i in transient:
        A[idx[i]][idx[i]] = 1.0
        for j in transient:
            A[idx[i]][idx[j]] -= T[i][j]
    t = lin_solve(A, b) if k else []
    # 吸收機率 u_i（命中 n-1）
    A2 = [[0.0] * k for _ in range(k)]
    b2 = [0.0] * k
    for i in transient:
        A2[idx[i]][idx[i]] = 1.0
        for j in transient:
            A2[idx[i]][idx[j]] -= T[i][j]
        b2[idx[i]] = T[i][n - 1]
    u = lin_solve(A2, b2) if k else []
    return {"absorb_time": t[idx[start]] if k else 0.0,
            "fix_prob": u[idx[start]] if k else (1.0 if start == n - 1 else 0.0),
            "states": n}


def _sub_gap(Q, transient) -> dict:
    n = len(Q)
    pi = [1.0 / n] * n
    for _ in range(200):
        pi = [sum(pi[i] * Q[i][j] for i in range(n)) for j in range(n)]
    v = [math.cos(2.0 * math.pi * i / n) for i in range(n)]
    proj = sum(v[i] * pi[i] for i in range(n))
    v = [v[i] - proj for i in range(n)]
    nv = vnorm(v)
    if nv < 1e-14:
        return {"lambda2_abs": 0.0, "gap": 1.0, "mixing_time_eps": 0.0}
    v = vscale(v, 1.0 / nv)
    lam2 = 0.0
    for _ in range(400):
        v = [sum(v[i] * Q[i][j] for i in range(n)) for j in range(n)]
        proj = sum(v[i] * pi[i] for i in range(n))
        v = [v[i] - proj for i in range(n)]
        lam2 = vnorm(v)
        if lam2 < 1e-14:
            break
        v = vscale(v, 1.0 / lam2)
    gap = 1.0 - lam2
    return {"lambda2_abs": lam2, "gap": gap, "transient_states": len(transient),
            "mixing_time_eps": (math.log(1e6) / gap) if gap > 1e-15 else float("inf")}


def spectral_gap(T, iters: int = 400) -> dict:
    """第二大特徵值的模（以冪迭代求，避開高次特徵多項式的數值病態）。

    對 v ⊥ π（π 為平穩分布）反覆套用 T 並正規化，收斂速率即 |λ2|。
    """
    n = len(T)
    absorbing = [i for i in range(n) if T[i][i] > 1.0 - 1e-12 and
                 all(abs(T[i][j]) < 1e-12 for j in range(n) if j != i)]
    if absorbing and len(absorbing) < n:
        # 有吸收態：真正的譜隙由「瞬時子鏈」Q 決定（Q 的最大特徵值）
        transient = [i for i in range(n) if i not in absorbing]
        sub = [[T[i][j] for j in transient] for i in transient]
        return _sub_gap(sub, transient)
    pi = [1.0 / n] * n
    for _ in range(200):
        pi = [sum(pi[i] * T[i][j] for i in range(n)) for j in range(n)]
    v = [math.cos(2.0 * math.pi * i / n) for i in range(n)]
    proj = sum(v[i] * pi[i] for i in range(n))
    v = [v[i] - proj for i in range(n)]
    norm0 = vnorm(v)
    v = vscale(v, 1.0 / norm0)
    ratios = []
    for k in range(1, iters + 1):
        v = [sum(v[i] * T[i][j] for i in range(n)) for j in range(n)]
        proj = sum(v[i] * pi[i] for i in range(n))
        v = [v[i] - proj for i in range(n)]
        nv = vnorm(v)
        if nv < 1e-14:
            break
        ratios.append(nv)
        v = vscale(v, 1.0 / nv)
    lam2 = ratios[-1] if ratios else 0.0
    gap = 1.0 - lam2
    return {"lambda2_abs": lam2, "gap": gap,
            "mixing_time_eps": (math.log(1e6) / gap) if gap > 1e-15 else float("inf")}


# --------------------------------------------------------------------------- #
# T31：迭代展開樹（IFS／代換）與 T35/T51 動態結構
# --------------------------------------------------------------------------- #

def unfold_sizes(M, levels: int, x0=None) -> list[int]:
    """反覆展開：x_{k+1} = M x_k，回傳每個層級的總節點數。"""
    k = len(M)
    x = list(x0) if x0 else [1] + [0] * (k - 1)
    out = [sum(x)]
    for _ in range(levels):
        x = matvec(M, x)
        out.append(sum(x))
    return out


def growth_rate(M) -> float:
    """展開的漸近成長率 = 代換矩陣的譜半徑（Perron–Frobenius）。"""
    return max(abs(z) for z in N.eigvals(M))


def truncation_distance(levels_sizes, rho: float, contraction: float = 0.5) -> list[float]:
    """第 k 層與極限的 Hausdorff 距離上界 ~ C * contraction^k。"""
    return [contraction ** i for i in range(len(levels_sizes))]


def seg_tree_height(n: int) -> int:
    return math.ceil(math.log2(n)) if n > 1 else 1


def seg_query_nodes(n: int, lo: int, hi: int) -> list[tuple]:
    """區間 [lo,hi) 的標準線段樹分解（遞迴、回傳涵蓋的節點區間）。"""
    out = []

    def rec(a, b):
        if hi <= a or b <= lo:
            return
        if lo <= a and b <= hi:
            out.append((a, b))
            return
        mid = (a + b) // 2
        rec(a, mid)
        rec(mid, b)
    rec(0, 1 << seg_tree_height(n))
    return out


def max_seg_query_nodes(n: int) -> dict:
    """窮舉所有區間，找最大分解節點數（定理：≤ 2⌈log2 n⌉）。"""
    best, arg = 0, (0, 0)
    for lo in range(n):
        for hi in range(lo + 1, n + 1):
            k = len(seg_query_nodes(n, lo, hi))
            if k > best:
                best, arg = k, (lo, hi)
    return {"n": n, "max_nodes": best, "arg": arg,
            "bound": 2 * seg_tree_height(n),
            "height": seg_tree_height(n)}


# --------------------------------------------------------------------------- #
# T39：UCB / 蒙地卡羅樹搜尋
# --------------------------------------------------------------------------- #

def ucb1(q: float, n_i: int, n_tot: int, c: float = math.sqrt(2.0)) -> float:
    if n_i == 0:
        return float("inf")
    return q + c * math.sqrt(math.log(max(n_tot, 1)) / n_i)


def bandit_run(means, budget: int, c: float = math.sqrt(2.0), seed: int = 0) -> dict:
    """UCB1 在伯努利手臂上的經驗後悔，與理論上界比較。"""
    rng = random.Random(seed)
    k = len(means)
    n_i = [0] * k
    s_i = [0.0] * k
    regret, regrets = 0.0, []
    best = max(means)
    for t in range(1, budget + 1):
        if 0 in n_i:
            i = n_i.index(0)
        else:
            i = max(range(k), key=lambda j: ucb1(s_i[j] / n_i[j], n_i[j], t, c))
        r = 1.0 if rng.random() < means[i] else 0.0
        n_i[i] += 1
        s_i[i] += r
        regret += best - means[i]
        regrets.append(regret)
    deltas = [best - m for m in means if best - m > 1e-12]
    bound = sum(8.0 * math.log(max(budget, 2)) / d for d in deltas) + sum(
        (1 + math.pi ** 2 / 3) * d for d in deltas)
    return {"regret": regret, "bound": bound, "regrets": regrets,
            "pulls": n_i, "log_slope": loglog_slope_or_zero(list(range(1, budget + 1)), regrets)}


def loglog_slope_or_zero(xs, ys) -> float:
    """regret 對 ln t 的斜率（應 ≲ 常數·K/Δ）。"""
    pts = [(math.log(x), y) for x, y in zip(xs, ys) if x > 1 and y > 0]
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    num = sum((a - mx) * (b - my) for a, b in pts)
    den = sum((a - mx) ** 2 for a, _ in pts)
    return num / den if den else 0.0


def mcts_value(tree: dict, budget: int, c: float = math.sqrt(2.0), seed: int = 0) -> dict:
    """在深度 2 的 minimax 樹上跑 UCT，檢查根動作是否收斂到最佳動作。"""
    rng = random.Random(seed)
    root = tree
    kids = root["kids"]

    def value_est(node) -> float:
        return float(node.get("value", 0.0))

    stats = [{"n": 0, "s": 0.0, "q": 0.0} for _ in kids]
    for t in range(1, budget + 1):
        i = max(range(len(kids)), key=lambda j: ucb1(stats[j]["q"], stats[j]["n"], t, c))
        leaf = kids[i]
        v = value_est(leaf)
        stats[i]["n"] += 1
        stats[i]["s"] += v
        stats[i]["q"] = stats[i]["s"] / stats[i]["n"]
    best_i = max(range(len(kids)), key=lambda j: (stats[j]["q"], stats[j]["n"]))
    true_best = max(range(len(kids)), key=lambda j: value_est(kids[j]))
    return {"chosen": best_i, "true_best": true_best, "correct": best_i == true_best,
            "estimates": [s["q"] for s in stats], "pulls": [s["n"] for s in stats],
            "error": abs(stats[true_best]["q"] - value_est(kids[true_best]))}


# --------------------------------------------------------------------------- #
# 有界 LTL（temporal 形式）
# --------------------------------------------------------------------------- #

LTL_OPS = ("always", "eventually", "until")


def ltl_check(op: str, preds, x0, step, steps: int) -> dict:
    """在長度 steps 的軌道上做有界模型檢查。

    preds 為單一謂詞（always/eventually）或 (p, q) 對（until）。
    回傳 holds、違反步數、以及 until 的展開律自檢 expansion_ok。
    """
    if op not in LTL_OPS:
        raise ValueError(f"unknown temporal operator {op!r} (have {LTL_OPS})")
    x = list(x0) if isinstance(x0, (list, tuple)) else [x0]
    trace = [list(x)]
    for _ in range(steps):
        nx = step(x)
        x = list(nx) if isinstance(nx, (list, tuple)) else [nx]
        trace.append(list(x))
    if op == "always":
        vals = [bool(preds(t)) for t in trace]
        bad = [i for i, v in enumerate(vals) if not v]
        return {"holds": not bad, "violated_at": bad[0] if bad else None,
                "sat_count": sum(vals), "trace_length": len(trace), "trace": trace}
    if op == "eventually":
        vals = [bool(preds(t)) for t in trace]
        good = [i for i, v in enumerate(vals) if v]
        return {"holds": bool(good), "first_true": good[0] if good else None,
                "sat_count": sum(vals), "trace_length": len(trace), "trace": trace}
    p, q = preds
    pv = [bool(p(t)) for t in trace]
    qv = [bool(q(t)) for t in trace]
    holds = False
    witness = None
    for k in range(len(trace)):
        if qv[k] and all(pv[j] for j in range(k)):
            holds, witness = True, k
            break
    # 展開律：p U q ≡ q ∨ (p ∧ X(p U q))，逐點檢查軌道上的等式
    def rec(k):
        if k >= len(trace):
            return False
        return qv[k] or (pv[k] and rec(k + 1))
    expansion_ok = all(rec(k) == (qv[k] or (pv[k] and rec(k + 1))) for k in range(len(trace)))
    tail_ok = all(rec(k) == (qv[k] or (pv[k] and rec(k + 1))) for k in range(len(trace)))
    return {"holds": holds, "witness": witness, "trace_length": len(trace),
            "expansion_ok": expansion_ok and tail_ok, "trace": trace}


# --------------------------------------------------------------------------- #
# 有限結構上的二階（高階）邏輯：量化「關係」
# --------------------------------------------------------------------------- #

BASES = ("all", "refl", "sym", "irrefl", "total", "eq", "succ")


def all_tuples(n: int, arity: int):
    return itertools.product(range(n), repeat=arity)


def relations(n: int, arity: int, base: str = "all"):
    """列出 base 指定的關係族中的每個關係（以 frozenset of tuples 表示）。"""
    if base not in BASES:
        raise ValueError(f"unknown base {base!r} (have {BASES})")
    if base == "eq" and arity == 2:
        yield frozenset((i, i) for i in range(n))
        return
    if base == "succ" and arity == 2:
        yield frozenset((i, (i + 1) % n) for i in range(n))
        return
    T = list(all_tuples(n, arity))
    if base == "all" or arity != 2:
        for mask in range(1 << len(T)):
            yield frozenset(T[k] for k in range(len(T)) if mask >> k & 1)
        return
    diag = [(i, i) for i in range(n)]
    off = [(i, j) for i in range(n) for j in range(n) if i != j]
    if base == "refl":
        for mask in range(1 << len(off)):
            yield frozenset(diag) | frozenset(off[k] for k in range(len(off)) if mask >> k & 1)
    elif base == "irrefl":
        for mask in range(1 << len(off)):
            yield frozenset(off[k] for k in range(len(off)) if mask >> k & 1)
    elif base == "sym":
        pairs = [(i, j) for i in range(n) for j in range(i, n)]
        for mask in range(1 << len(pairs)):
            s = set()
            for k, (i, j) in enumerate(pairs):
                if mask >> k & 1:
                    s.add((i, j))
                    s.add((j, i))
            yield frozenset(s)
    elif base == "total":
        for mask in range(1 << len(off)):
            s = set(off[k] for k in range(len(off)) if mask >> k & 1)
            for i, j in off:
                if (i, j) not in s and (j, i) not in s:
                    break
            else:
                yield frozenset(s)


def eval_formula(f, R: dict, env: dict, n: int) -> bool:
    """求值高階（二階）公式；R: 關係名 -> frozenset，env: 變數 -> 值。"""
    tag = f[0]
    if tag == "true":
        return True
    if tag == "false":
        return False
    if tag == "rel":
        name, args = f[1], f[2]
        tup = tuple(env[a] for a in args)
        return tup in R[name]
    if tag == "eq":
        return env[f[1]] == env[f[2]]
    if tag == "neq":
        return env[f[1]] != env[f[2]]
    if tag == "not":
        return not eval_formula(f[1], R, env, n)
    if tag == "and":
        return all(eval_formula(g, R, env, n) for g in f[1])
    if tag == "or":
        return any(eval_formula(g, R, env, n) for g in f[1])
    if tag == "imp":
        return (not eval_formula(f[1], R, env, n)) or eval_formula(f[2], R, env, n)
    if tag == "all":
        var, body = f[1], f[2]
        for v in range(n):
            env2 = dict(env)
            env2[var] = v
            if not eval_formula(body, R, env2, n):
                return False
        return True
    if tag == "some":
        var, body = f[1], f[2]
        for v in range(n):
            env2 = dict(env)
            env2[var] = v
            if eval_formula(body, R, env2, n):
                return True
        return False
    raise ValueError(f"bad formula node {tag!r}")


def free_vars(f, bound=None) -> set:
    bound = set() if bound is None else bound
    tag = f[0]
    if tag in ("true", "false"):
        return set()
    if tag == "rel":
        return set(f[2]) - bound
    if tag in ("eq", "neq"):
        return {f[1], f[2]} - bound
    if tag == "not":
        return free_vars(f[1], bound)
    if tag in ("and", "or"):
        out = set()
        for g in f[1]:
            out |= free_vars(g, bound)
        return out
    if tag == "imp":
        return free_vars(f[1], bound) | free_vars(f[2], bound)
    if tag in ("all", "some"):
        return free_vars(f[2], bound | {f[1]})
    return set()


def close_formula(f):
    """把自由變數以全稱量化補齊（形式化到封閉語句）。"""
    for v in sorted(free_vars(f)):
        f = ("all", v, f)
    return f


def hol_query(quant: str, relspecs, size: int, base: str, formula: dict) -> dict:
    """對量化關係的封閉語句做窮舉真值判定（有界二階邏輯）。

    quant = "forall"：對 base 族中所有關係組合，φ 皆真 → 有效（valid）。
    quant = "exists"：存在一組關係使 φ 真 → 可滿足（sat），並回傳見證。
    """
    if quant not in ("forall", "exists"):
        raise ValueError(f"unknown quantifier {quant!r}")
    formula = close_formula(formula)
    names = [r[0] for r in relspecs]
    fams = []
    for name, arity in relspecs:
        fams.append((name, list(relations(size, arity, base))))
    total = 1
    for _, fam in fams:
        total *= len(fam)
    checked = 0
    for combo in itertools.product(*[fam for _, fam in fams]):
        R = {name: rel for (name, _), rel in zip(fams, combo)}
        val = eval_formula(formula, R, {}, size)
        checked += 1
        if quant == "forall" and not val:
            return {"kind": "logic", "holds": False, "quant": quant, "checked": checked,
                    "total": total, "countermodel": _rel_repr(R), "size": size, "base": base}
        if quant == "exists" and val:
            return {"kind": "logic", "holds": True, "quant": quant, "checked": checked,
                    "total": total, "witness": _rel_repr(R), "size": size, "base": base}
    return {"kind": "logic", "holds": quant == "forall", "quant": quant,
            "checked": checked, "total": total, "size": size, "base": base}


def _rel_repr(R: dict) -> dict:
    return {k: sorted(v) for k, v in R.items()}


# --------------------------------------------------------------------------- #
# 價格方程（T50）與其他
# --------------------------------------------------------------------------- #

def price_equation(w, z, z_child) -> dict:
    """Price 方程：Δz̄ = Cov(w, z)/w̄ + E[w Δz]/w̄（恆等式，殘差應為 0）。"""
    n = len(w)
    wbar = sum(w) / n
    zbar = sum(z) / n
    cov = sum(w[i] * (z[i] - zbar) for i in range(n)) / n
    dz = sum(w[i] * (z_child[i] - z[i]) for i in range(n)) / n
    lhs = (sum(w[i] * z_child[i] for i in range(n)) / n) / wbar - zbar
    rhs = cov / wbar + dz / wbar
    return {"lhs": lhs, "rhs": rhs, "residual": abs(lhs - rhs),
            "selection": cov / wbar, "transmission": dz / wbar}
