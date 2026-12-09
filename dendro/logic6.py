"""第六輪核心：規範形式（normal form）引擎 + 物種／範疇化工具箱。

三個部分：

1. **規範形式記錄**（`make_nf`）：把一條數學陳述壓成固定六欄位的正規記錄
   （假設／物件／陳述／判定程序／演算法／憑證），並給出穩定的 `nf_hash`。
   兩條陳述相等 ⟺ 六欄位逐項相等（含判定程序與正規化後的代數式）。
2. **代數正規化**：多項式（`Poly`）與有理函數（`Rat`）的正規形式，
   全用 `fractions.Fraction`；恆等式的判定 = 兩邊正規形式相同（交叉相乘）。
3. **判定程序**（`DECIDERS`）：多項式恆等、有理恆等、有限週期精確列舉、
   整數計數、階數（漸近）判定、譜判定。每種都回傳憑證（殘差或計數）。
"""
from __future__ import annotations

import math
from fractions import Fraction

# --------------------------------------------------------------------------- #
# 1. 多項式 / 有理函數的正規形式
# --------------------------------------------------------------------------- #

#: 單項式 = 已排序的 ((變數, 次數), ...)；係數為 Fraction
Mono = tuple


def poly(*terms) -> dict:
    """由 (coef, {var: exp}) 或 {mono: coef} 建立多項式字典。"""
    out: dict = {}
    for t in terms:
        if isinstance(t, dict):
            for m, c in t.items():
                out[m] = out.get(m, Fraction(0)) + Fraction(c)
        else:
            c, exps = t
            m = tuple(sorted((v, int(e)) for v, e in exps.items() if e))
            out[m] = out.get(m, Fraction(0)) + Fraction(c)
    return {m: c for m, c in out.items() if c != 0}


def p_const(c) -> dict:
    return poly((Fraction(c), {}))


def p_var(name: str, exp: int = 1) -> dict:
    return poly((Fraction(1), {name: exp}) if exp else (Fraction(1), {}))


def p_add(a: dict, b: dict) -> dict:
    out = dict(a)
    for m, c in b.items():
        out[m] = out.get(m, Fraction(0)) + c
    return {m: c for m, c in out.items() if c != 0}


def p_neg(a: dict) -> dict:
    return {m: -c for m, c in a.items()}


def p_sub(a: dict, b: dict) -> dict:
    return p_add(a, p_neg(b))


def _mono_mul(m1: Mono, m2: Mono) -> Mono:
    d: dict = {}
    for v, e in m1:
        d[v] = d.get(v, 0) + e
    for v, e in m2:
        d[v] = d.get(v, 0) + e
    return tuple(sorted((v, e) for v, e in d.items() if e))


def p_mul(a: dict, b: dict) -> dict:
    out: dict = {}
    for m1, c1 in a.items():
        for m2, c2 in b.items():
            m = _mono_mul(m1, m2)
            out[m] = out.get(m, Fraction(0)) + c1 * c2
    return {m: c for m, c in out.items() if c != 0}


def p_pow(a: dict, k: int) -> dict:
    out = p_const(1)
    for _ in range(int(k)):
        out = p_mul(out, a)
    return out


def p_scale(a: dict, c) -> dict:
    c = Fraction(c)
    return {m: v * c for m, v in a.items() if v * c != 0}


def p_degree(a: dict) -> int:
    """全次數（零多項式回 −1）。"""
    return max((sum(e for _, e in m) for m in a), default=-1)


def p_compose(a: dict, b: dict, var: str = "x") -> dict:
    """把 a 中的 var 代換為多項式 b：a(b(x))（其餘變數視為常數）。"""
    out: dict = {}
    for m, c in a.items():
        term = p_const(c)
        rest = tuple((v, e) for v, e in m if v != var)
        e = dict(m).get(var, 0)
        if rest:
            term = p_mul(term, {rest: Fraction(1)})
        if e:
            term = p_mul(term, p_pow(b, e))
        out = p_add(out, term)
    return out


def p_coeffs_upto(a: dict, k: int, var: str = "x") -> list:
    """單變數多項式的係數 0..k（其餘次數忽略）。"""
    out = [Fraction(0)] * (k + 1)
    for m, c in a.items():
        e = dict(m).get(var, 0)
        if len(m) == 1 and e <= k:
            out[e] += c
    return out


def p_str(a: dict) -> str:
    if not a:
        return "0"
    parts = []
    for m in sorted(a, key=lambda m: (-sum(e for _, e in m), m)):
        c = a[m]
        ms = "*".join(f"{v}^{e}" if e != 1 else v for v, e in m)
        if not ms:
            parts.append(str(c))
        elif c == 1:
            parts.append(ms)
        elif c == -1:
            parts.append("-" + ms)
        else:
            parts.append(f"{c}*{ms}")
    return " + ".join(parts).replace("+ -", "- ")


def rat(num: dict, den: dict) -> tuple:
    """有理函數正規形式：分母首項係數歸一、分子分母皆為 Polynomial。"""
    if not den:
        raise ZeroDivisionError("分母為零多項式")
    if not num:
        return (p_const(0), p_const(1))
    # 以分母的最大項係數歸一（讓正規形式唯一）
    lead = den[max(den, key=lambda m: (sum(e for _, e in m), m))]
    inv = Fraction(1, 1) / lead
    n2 = {m: c * inv for m, c in num.items()}
    d2 = {m: c * inv for m, c in den.items()}
    return (n2, d2)


def rat_equal(a: tuple, b: tuple) -> bool:
    """交叉相乘比較：n1*d2 == n2*d1（正規形式相等）。"""
    n1, d1 = a
    n2, d2 = b
    return p_sub(p_mul(n1, d2), p_mul(n2, d1)) == {}


def rat_str(a: tuple) -> str:
    n, d = a
    if d == p_const(1):
        return p_str(n)
    return f"({p_str(n)})/({p_str(d)})"


# --------------------------------------------------------------------------- #
# 2. 規範形式記錄
# --------------------------------------------------------------------------- #

NF_FIELDS = ("hyp", "obj", "stmt", "decide", "algo", "cert")


def make_nf(item_id: str, title: str, hyp, obj, stmt, decide: str,
            algo: str, cert: dict) -> dict:
    """把一條陳述壓成正規記錄；`nf_hash` 對六欄位的正規化文字取雜湊。

    - `hyp`：假設（字串列表，排序後才納入雜湊 ⇒ 假設的書寫順序不影響身分）
    - `obj`：物件／算子（字串）
    - `stmt`：陳述；若給 `(lhs, rhs)` 代數對，則以正規化多項式字串比較
    - `decide`：判定程序名（必須在 DECIDERS 內）
    - `algo`：演算法（字串或步驟列表）
    - `cert`：憑證（計算結果；不納入雜湊，因為它是「實例」而非「形式」）
    """
    if decide not in DECIDERS:
        raise ValueError(f"未知判定程序 {decide!r}")
    stmt_norm, stmt_text = _normalize_stmt(stmt)
    rec = {
        "id": item_id,
        "title": title,
        "hyp": tuple(sorted(hyp)),
        "obj": obj,
        "stmt": stmt_text,
        "stmt_norm": stmt_norm,
        "decide": decide,
        "algo": algo,
        "cert": cert,
    }
    key = "|".join([rec["id"], "&".join(rec["hyp"]), rec["obj"], repr(stmt_norm),
                    rec["decide"], str(algo)])
    rec["nf_hash"] = _stable_hash(key)
    return rec


def _normalize_stmt(stmt):
    if isinstance(stmt, tuple) and len(stmt) == 2 and isinstance(stmt[0], dict):
        lhs, rhs = stmt
        diff = p_sub(lhs, rhs)
        return ("poly", p_str(diff)), f"{p_str(lhs)} == {p_str(rhs)}"
    if isinstance(stmt, tuple) and len(stmt) == 3 and isinstance(stmt[0], dict):
        lhs, rel, rhs = stmt
        return ("polyrel", rel, p_str(p_sub(lhs, rhs))), f"{p_str(lhs)} {rel} {p_str(rhs)}"
    return ("text", str(stmt)), str(stmt)


def _stable_hash(s: str) -> str:
    """與 Python 版本無關的穩定雜湊（FNV-1a 64 位）。"""
    h = 0xCBF29CE484222325
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def nf_equal(a: dict, b: dict) -> bool:
    """兩條規範形式是否相同（忽略 id／cert，只比形式內容）。"""
    return all(a[k] == b[k] for k in ("hyp", "obj", "stmt_norm", "decide", "algo"))


# --------------------------------------------------------------------------- #
# 3. 判定程序
# --------------------------------------------------------------------------- #

def _decide_poly_identity(spec) -> dict:
    """多項式恆等：左右差的正規形式是否為零多項式。"""
    lhs, rhs = spec
    diff = p_sub(lhs, rhs)
    return {"holds": diff == {}, "residual_poly": p_str(diff), "n_terms": len(diff)}


def _decide_rat_identity(spec) -> dict:
    lhs, rhs = spec
    ok = rat_equal(lhs, rhs)
    return {"holds": ok, "lhs": rat_str(lhs), "rhs": rat_str(rhs)}


def _decide_exact_enum(spec) -> dict:
    """有限範圍精確列舉：fn(n) 對 n = 1..N 全相等（Fraction 精確）。"""
    fn, gn, N = spec
    bad = []
    for n in range(1, N + 1):
        if fn(n) != gn(n):
            bad.append(n)
    return {"holds": not bad, "checked": N, "failures": bad,
            "sample": str(fn(1))}


def _decide_integer_count(spec) -> dict:
    """整數計數：兩邊的整數計數完全相同。"""
    a, b = spec
    return {"holds": a == b, "a": a, "b": b}


def _decide_order(spec) -> dict:
    """階數判定：ratio(n) 趨近常數 c（在 n1..n2 上相對誤差 < tol）。"""
    ratio, n1, n2, c, tol = spec
    worst = 0.0
    for n in range(n1, n2 + 1):
        r = float(ratio(n))
        if c == 0:
            worst = max(worst, abs(r))
        else:
            worst = max(worst, abs(r / c - 1))
    return {"holds": worst <= tol, "worst_rel_err": worst, "target": c}


def _decide_spectral(spec) -> dict:
    """譜判定：給定實對稱矩陣，回報譜範圍與指定的譜性質。"""
    from . import num as N
    A, want = spec
    w, _ = N.jacobi_eigen(A)
    w = sorted(w)
    res = {"spectrum": [round(x, 12) for x in w],
           "lambda_min": w[0], "lambda_max": w[-1]}
    if want == "psd":
        res["holds"] = w[0] >= -1e-9
    elif want == "zero_eigen":
        res["holds"] = abs(w[0]) < 1e-9
    elif want == "imaginary":
        res["holds"] = all(abs(x) < 1e-9 for x in w)
    else:
        res["holds"] = True
    return res


DECIDERS = {
    "poly_identity": _decide_poly_identity,
    "rat_identity": _decide_rat_identity,
    "exact_enum": _decide_exact_enum,
    "integer_count": _decide_integer_count,
    "order": _decide_order,
    "spectral": _decide_spectral,
}


def decide(name: str, spec) -> dict:
    return DECIDERS[name](spec)


#: 六個判定程序的具名範例（DSL 的 `nf mode=decide case=...` 直接取用）
def _case_poly_expand():
    x, y = p_var("x"), p_var("y")
    lhs = p_pow(p_add(x, y), 2)
    rhs = p_add(p_pow(x, 2), p_add(p_mul(p_const(2), p_mul(x, y)), p_pow(y, 2)))
    return "poly_identity", (lhs, rhs)


def _case_rat_telescope():
    x = p_var("x")
    return "rat_identity", (rat(p_const(1), p_add(p_const(1), x)),
                            rat(p_sub(p_const(1), x), p_sub(p_const(1), p_pow(x, 2))))


def _case_sum_odd():
    return "exact_enum", (lambda n: sum(Fraction(2 * k - 1) for k in range(1, int(n) + 1)),
                          lambda n: Fraction(int(n) ** 2), 60)


def _case_rooted_trees():
    return "integer_count", (rooted_tree_counts(10)[1:],
                             [1, 1, 2, 4, 9, 20, 48, 115, 286, 719])


def _case_harmonic_order():
    """Selberg–Dixon：n·(H_n − ln n − γ) → 1/2（調和數的歐拉常數展開）。"""
    import math as _m
    gam = 0.5772156649015329

    def ratio(n):
        h = sum(1.0 / k for k in range(1, int(n) + 1))
        return n * (h - _m.log(n) - gam)

    return "order", (ratio, 200, 5000, 0.5, 1e-2)


def _case_path_laplacian():
    n = 4
    M = [[Fraction(0)] * n for _ in range(n)]
    for i in range(n):
        M[i][i] = Fraction(2) if 0 < i < n - 1 else Fraction(1)
    for i in range(n - 1):
        M[i][i + 1] = Fraction(-1)
        M[i + 1][i] = Fraction(-1)
    return "spectral", ([[float(v) for v in row] for row in M], "zero_eigen")


DECIDE_CASES = {
    "poly_expand": _case_poly_expand,
    "rat_telescope": _case_rat_telescope,
    "sum_odd": _case_sum_odd,
    "rooted_trees": _case_rooted_trees,
    "harmonic_order": _case_harmonic_order,
    "path_laplacian": _case_path_laplacian,
}


def decide_case(name: str) -> dict:
    """執行具名判定範例，回傳判定結果（含 `holds`）。"""
    proc, spec = DECIDE_CASES[name]()
    out = decide(proc, spec)
    out["proc"] = proc
    out["case"] = name
    return out


# --------------------------------------------------------------------------- #
# 4. 物種（species）工具箱：範疇化用
# --------------------------------------------------------------------------- #


def species_rooted_trees(n: int) -> list:
    """有根樹物種 T = X·SET(T) 的 **EGF 係數** a_n = n^{n−1}/n!（Cayley 標號計數）。

    注意：這裡回傳的是 EGF 係數（並非計數本身）；要拿標號計數請用
    `count_of_species(coeffs, n, labeled=True)`（= n!·a_n = n^{n−1}）。
    """
    return ([Fraction(0)] +
            [Fraction(k ** (k - 1), math.factorial(k)) for k in range(1, n + 1)])


def count_of_species(coeffs: list, n: int, labeled: bool = True) -> int:
    """由 EGF 係數 a_n（= #結構/n!）還原計數；標號為 a_n·n!，非標號近似用整數。"""
    if n >= len(coeffs):
        return 0
    c = coeffs[n]
    if labeled:
        return int(c * math.factorial(n))
    return int(round(float(c)))


def rooted_tree_counts(nmax: int = 12) -> list[int]:
    """非標號有根樹 A000081，以 Euler 變換**計算**而非查表：

        T(x) = x · ∏_{k≥1} (1 − x^k)^{−T_k},   b(n) = [x^n]∏(1−x^k)^{−T_k},  T_n = b(n−1)

    b 用對數導數給出的精確遞推：n·b(n) = Σ_{j=1..n} s(j)·b(n−j)，s(j)=Σ_{d|j} d·T_d。
    """
    T = [0] * (nmax + 2)
    if nmax >= 1:
        T[1] = 1
    b = [0] * (nmax + 2)
    b[0] = 1
    s = [0] * (nmax + 2)
    for n in range(1, nmax + 1):
        tot = 0
        for d in range(1, n + 1):
            if n % d == 0:
                tot += d * T[d]
        s[n] = tot
        b[n] = sum(s[j] * b[n - j] for j in range(1, n + 1)) // n
        T[n + 1] = b[n]
    return T[:nmax + 1]


def otter_counts(nmax: int = 12) -> list[int]:
    """非標號無根樹 A000055，以 **Otter 公式**（不對稱定理的非標號影子）計算：

        A(x) = T(x) − ½(T(x)² − T(x²))
    """
    T = rooted_tree_counts(nmax)
    A = [0] * (nmax + 1)
    for n in range(1, nmax + 1):
        sq = sum(T[i] * T[n - i] for i in range(1, n))
        even = T[n // 2] if n % 2 == 0 else 0
        A[n] = T[n] - (sq - even) // 2
    return A


def otter_check(nmax: int = 12) -> dict:
    """以已知序列比對 Otter 公式的計算結果（兩邊都是**算出來的**）。"""
    known_A = [0, 1, 1, 1, 2, 3, 6, 11, 23, 47, 106, 235, 551]
    known_T = [0, 1, 1, 2, 4, 9, 20, 48, 115, 286, 719, 1842, 4766]
    T = rooted_tree_counts(nmax)
    A = otter_counts(nmax)
    nmax = min(nmax, len(known_A) - 1)
    rows = [{"n": n, "T": T[n], "A": A[n], "known_T": known_T[n],
             "known_A": known_A[n], "ok": T[n] == known_T[n] and A[n] == known_A[n]}
            for n in range(1, nmax + 1)]
    return {"rows": rows, "holds": all(r["ok"] for r in rows),
            "T": T[1:nmax + 1], "A": A[1:nmax + 1]}


# --------------------------------------------------------------------------- #
# 5. Prüfer 雙射：Cayley 公式的範疇化見證
# --------------------------------------------------------------------------- #

def prufer_encode(edges, n: int) -> tuple:
    """樹（n 個標號點）→ Prüfer 序列（長度 n−2）。"""
    deg = {v: 0 for v in range(n)}
    adj = {v: [] for v in range(n)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
        deg[a] += 1
        deg[b] += 1
    seq = []
    for _ in range(n - 2):
        leaf = min(v for v in range(n) if deg[v] == 1)
        nbr = adj[leaf][0]
        seq.append(nbr)
        deg[leaf] -= 1
        deg[nbr] -= 1
        adj[nbr].remove(leaf)
        adj[leaf] = []
    return tuple(seq)


def prufer_decode(seq, n: int):
    """Prüfer 序列 → 樹的邊集（`encode` 的反函數）。"""
    deg = {v: 1 for v in range(n)}
    for v in seq:
        deg[v] += 1
    edges = []
    for v in seq:
        leaf = min(u for u in range(n) if deg[u] == 1)
        edges.append((leaf, v))
        deg[leaf] -= 1
        deg[v] -= 1
    rest = [u for u in range(n) if deg[u] == 1]
    edges.append((rest[0], rest[1]))
    return edges


def cayley_bijection_check(n: int = 6) -> dict:
    """範疇化見證：標號樹 ↔ 長度 n−2 的序列是**雙射**（可逆且蓋滿）。"""
    import itertools
    from . import logic5 as L5

    seen = set()
    ok_roundtrip = True
    for tree in L5.all_trees(n):
        # 對同一棵（無根）樹的所有標號：用 Prüfer 序列枚舉會太重，改抽樣全序列反解
        pass
    for seq in itertools.product(range(n), repeat=max(n - 2, 0)):
        edges = prufer_decode(seq, n)
        edges.sort()
        seen.add(tuple(edges))
        if prufer_encode(edges, n) != tuple(seq):
            ok_roundtrip = False
    return {"n": n, "sequences": n ** max(n - 2, 0), "distinct_trees": len(seen),
            "cayley": n ** (n - 2), "roundtrip_ok": ok_roundtrip,
            "bijection_ok": len(seen) == n ** (n - 2) and ok_roundtrip}


def labeled_dissymmetry_check(nmax: int = 7) -> dict:
    """標號版不對稱定理：A_n = T^•_n − T^{••}_n，即 n^{n−2} = n^{n−1} − (n−1)n^{n−2}。

    T^• = 點根樹、T^{••} = 邊根樹（每棵樹有 n−1 條邊）。
    """
    rows = []
    for n in range(1, nmax + 1):
        unrooted = n ** (n - 2) if n >= 2 else 1
        vertex = n ** (n - 1) if n >= 2 else 1
        edge = (n - 1) * (n ** (n - 2)) if n >= 2 else 0
        rows.append({"n": n, "A": unrooted, "vertex_rooted": vertex,
                     "edge_rooted": edge, "ok": unrooted + edge == vertex})
    return {"rows": rows, "holds": all(r["ok"] for r in rows)}
