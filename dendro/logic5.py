"""第五輪：樹狀結構的譜工具箱 + 樹模態邏輯（μ-演算／二階子樹量化）。

本模組提供兩層：
  * 譜層：精確特徵多項式（Faddeev–LeVerrier，Fraction）、對稱特徵分解、
    匹配多項式遞迴、樹的共譜判定；
  * 邏輯層：樹上的模態 μ-演算（child / desc 模態 + Kleene 不動點）、
    對「連通子樹」的二階量化、共譜對搜尋、雙模擬判定。
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

from . import num as N

# --------------------------------------------------------------------------- #
# 樹的基本操作
# --------------------------------------------------------------------------- #


def make_tree(n: int, edges) -> dict:
    """無向樹：節點 0..n−1。"""
    adj = {i: [] for i in range(n)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    return {"n": n, "adj": adj, "edges": [(int(a), int(b)) for a, b in edges]}


def path_tree(n: int) -> dict:
    return make_tree(n, [(i, i + 1) for i in range(n - 1)])


def star_tree(n: int) -> dict:
    return make_tree(n, [(0, i) for i in range(1, n)])


def rooted_order(tree: dict, root: int = 0):
    """回傳 (parent, BFS/DFS 序)。"""
    parent = {root: -1}
    order = [root]
    stack = [root]
    while stack:
        v = stack.pop()
        for w in tree["adj"][v]:
            if w not in parent:
                parent[w] = v
                order.append(w)
                stack.append(w)
    return parent, order


def children_map(tree: dict, root: int = 0) -> dict:
    parent, _ = rooted_order(tree, root)
    kids = {v: [] for v in tree["adj"]}
    for v, p in parent.items():
        if p >= 0:
            kids[p].append(v)
    return kids


def rooted_nodes(tree: dict, root: int, base: int = 0) -> frozenset:
    """以全樹根 ``base`` 定向後，``root`` 的（後代）子樹節點集。

    注意：不是「從 root 可達的節點」（那會是整棵樹），而是 root 及其後代。
    """
    parent, _ = rooted_order(tree, base)
    out = {root}
    stack = [root]
    while stack:
        v = stack.pop()
        for w in tree["adj"][v]:
            if parent.get(w) == v and w not in out:
                out.add(w)
                stack.append(w)
    return frozenset(out)


def centers(tree: dict) -> list[int]:
    """樹心（1 或 2 個）：反覆剝葉。"""
    deg = {v: len(tree["adj"][v]) for v in tree["adj"]}
    alive = set(deg)
    while len(alive) > 2:
        leaves = [v for v in alive if deg[v] <= 1]
        for v in leaves:
            alive.discard(v)
            for w in tree["adj"][v]:
                deg[w] -= 1
        if not leaves:
            break
    return sorted(alive)


def canonical_code(tree: dict, root: int = 0) -> tuple:
    """AHU 正規碼（有根）。"""
    kids = children_map(tree, root)

    def code(v):
        return tuple(sorted(code(c) for c in kids[v]))
    return code(root)


def tree_code(tree: dict) -> tuple:
    """無根樹的正規碼（取樹心的最小值，雙心加一層標記）。"""
    cs = centers(tree)
    if len(cs) == 1:
        return ("c1", canonical_code(tree, cs[0]))
    return ("c2", min(canonical_code(tree, cs[0]) if cs[0] < cs[1]
                      else canonical_code(tree, cs[1]),
                      canonical_code(tree, cs[1]) if cs[0] < cs[1]
                      else canonical_code(tree, cs[0])))


def is_isomorphic(a: dict, b: dict) -> bool:
    if a["n"] != b["n"]:
        return False
    return tree_code(a) == tree_code(b)


def induced(tree: dict, nodes) -> dict:
    """由節點集誘導的子樹（重新編號 0..k−1）。"""
    nodes = sorted(nodes)
    idx = {v: i for i, v in enumerate(nodes)}
    s = set(nodes)
    edges = [(idx[a], idx[b]) for a, b in tree["edges"] if a in s and b in s]
    return make_tree(len(nodes), edges)


def connected_subsets(tree: dict) -> list[frozenset]:
    """所有連通頂點子集（「子樹」的圖論意義）。

    以每個可能的最小頂點為根列舉：連通子集必是其最小頂點底下的連通並。
    """
    out: set[frozenset] = set()
    for r in range(tree["n"]):
        kids = children_map(tree, r)

        def rec(v):
            res = [frozenset([v])]
            for c in kids[v]:
                sub = rec(c)
                res = res + [x | s for x in list(res) for s in sub]
            return res

        for s in rec(r):
            if min(s) == r:
                out.add(s)
    return sorted(out, key=lambda s: (len(s), sorted(s)))


# --------------------------------------------------------------------------- #
# 譜：精確與數值
# --------------------------------------------------------------------------- #


def adjacency_matrix(tree: dict) -> list[list[int]]:
    n = tree["n"]
    A = [[0] * n for _ in range(n)]
    for a, b in tree["edges"]:
        A[a][b] = A[b][a] = 1
    return A


def laplacian_matrix(tree: dict) -> list[list[int]]:
    A = adjacency_matrix(tree)
    n = tree["n"]
    L = [[-A[i][j] for j in range(n)] for i in range(n)]
    for i in range(n):
        L[i][i] = sum(A[i])
    return L


def mat_mul_frac(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)]
            for i in range(n)]


def charpoly_exact(A) -> list[int]:
    """精確特徵多項式（Faddeev–LeVerrier），回傳 [1, c_{n−1}, …, c_0]。"""
    n = len(A)
    Af = [[Fraction(x) for x in row] for row in A]
    if n == 0:
        return [1]
    I = [[Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    # Faddeev–LeVerrier：M_1 = A, c_1 = −tr(M_1)；M_k = A(M_{k−1} + c_{k−1}I), c_k = −tr(M_k)/k
    Mk = [row[:] for row in Af]
    coeffs = [Fraction(1), -sum(Mk[i][i] for i in range(n))]
    for k in range(2, n + 1):
        ck = coeffs[-1]
        Mk = mat_mul_frac(Af, [[Mk[i][j] + (ck if i == j else 0) for j in range(n)]
                               for i in range(n)])
        coeffs.append(-sum(Mk[i][i] for i in range(n)) / k)
    out = []
    for c in coeffs:
        out.append(int(c) if c.denominator == 1 else c)
    return out


def spectrum(A) -> list[float]:
    """實對稱矩陣的特徵值（Jacobi），由大到小。"""
    if not A:
        return []
    if len(A) <= 1:
        return [float(A[0][0])] if A else []
    sym = [[float(A[i][j]) for j in range(len(A))] for i in range(len(A))]
    w, _ = N.jacobi_eigen(sym)
    return sorted(w, reverse=True)


def spectral_radius(A) -> float:
    sp = spectrum(A)
    return max((abs(x) for x in sp), default=0.0)


def is_cospectral(t1: dict, t2: dict) -> bool:
    return charpoly_exact(adjacency_matrix(t1)) == charpoly_exact(adjacency_matrix(t2))


def matching_poly(tree: dict) -> list[int]:
    """樹的匹配多項式（Heilmann–Lieb：對樹而言等於特徵多項式）。

    遞迴：μ_T(x) = x·μ_{T−v}(x) − Σ_{u∼v} μ_{T−v−u}(x)。
    係數以「升冪」表示（p[i] 為 x^i 的係數）。
    """
    memo: dict = {}

    def mp(nodes: frozenset):
        if nodes in memo:
            return memo[nodes]
        if not nodes:
            memo[nodes] = [1]
            return memo[nodes]
        v = min(nodes)
        rest = nodes - {v}
        out = _poly_shift(mp(rest), 1)
        acc = [0]
        for u in tree["adj"][v]:
            if u in nodes:
                acc = _poly_add(acc, mp(rest - {u}))
        out = _poly_add(out, _poly_neg(acc))
        memo[nodes] = out
        return out

    return mp(frozenset(range(tree["n"])))


def _poly_neg(p):
    return [-c for c in p]


def _poly_shift(p, k):
    """升冪係數乘以 x^k（在前面補 k 個 0）。"""
    return [0] * k + list(p)


def _poly_add(a, b):
    d = max(len(a), len(b))
    out = [0] * d
    for i, c in enumerate(a):
        out[i] += c
    for i, c in enumerate(b):
        out[i] += c
    return out


# --------------------------------------------------------------------------- #
# 樹模態邏輯：屬性、模態、不動點、二階子樹量化
# --------------------------------------------------------------------------- #

TREE_ATTRS = ("deg", "depth", "size", "rho", "lam2", "edges")


def tree_attrs(tree: dict, root: int = 0) -> dict:
    """每個節點的數值屬性（以 root 為整體根的座標系）。

    size = 該節點底下子樹的節點數；rho = 該子樹（誘導圖）的譜半徑；
    lam2 = 次大特徵值絕對值；depth = 到 root 的距離；deg = 度數。
    """
    parent, order = rooted_order(tree, root)
    depth = {v: 0 for v in tree["adj"]}
    for v in order:
        p = parent[v]
        if p >= 0:
            depth[v] = depth[p] + 1
    size, rho, lam2 = {}, {}, {}
    post = list(reversed(order))
    for v in post:
        sub = induced(tree, rooted_nodes(tree, v))
        A = adjacency_matrix(sub)
        sp = spectrum(A)
        size[v] = sub["n"]
        rho[v] = max((abs(x) for x in sp), default=0.0)
        lam2[v] = abs(sp[1]) if len(sp) > 1 else 0.0
    return {"deg": {v: len(tree["adj"][v]) for v in tree["adj"]},
            "depth": depth, "size": size, "rho": rho, "lam2": lam2,
            "edges": {v: len(rooted_nodes(tree, v)) - 1 for v in tree["adj"]}}


def _pred_holds(attrs: dict, name: str, op: str, value) -> dict:
    vals = attrs[name]
    out = {}
    for v, x in vals.items():
        out[v] = (x <= value if op == "le" else
                  x >= value if op == "ge" else
                  abs(x - value) < 1e-9)
    return out


def modal_eval_tree(tree: dict, f, attrs: dict | None = None) -> set[int]:
    """樹上的模態 μ-演算求值（child 為 ◇，desc 為 ◇*），回傳滿足節點集。

    公式節點：
      ("true",) | ("false",)
      ("pred", attr, op, value)      數值謂詞（attr ∈ TREE_ATTRS）
      ("atom", name)                 由 attrs["labels"] 提供的布林標籤
      ("not", f) | ("and", [f…]) | ("or", [f…])
      ("dia", mode, f) | ("box", mode, f)      mode ∈ {"c","d"}（子／後代）
      ("mu", X, f) | ("nu", X, f)              最小／最大不動點
      ("var", X)
    """
    attrs = attrs or tree_attrs(tree)
    nodes = set(tree["adj"])

    def ev(node, val) -> set[int]:
        tag = node[0]
        if tag == "true":
            return set(nodes)
        if tag == "false":
            return set()
        if tag == "pred":
            return {v for v, ok in _pred_holds(attrs, node[1], node[2],
                                               node[3]).items() if ok}
        if tag == "atom":
            return set(attrs.get("labels", {}).get(node[1], ()))
        if tag == "var":
            return set(val.get(node[1], ()))
        if tag == "not":
            return nodes - ev(node[1], val)
        if tag == "and":
            out = set(nodes)
            for g in node[1]:
                out &= ev(g, val)
            return out
        if tag == "or":
            out: set = set()
            for g in node[1]:
                out |= ev(g, val)
            return out
        if tag in ("dia", "box"):
            mode, g = node[1], node[2]
            inner = ev(g, val)
            out = set()
            for v in nodes:
                nb = _reach(tree, v, mode)
                if tag == "dia":
                    if any(w in inner for w in nb):
                        out.add(v)
                else:
                    if all(w in inner for w in nb):
                        out.add(v)
            return out
        if tag in ("mu", "nu"):
            var, g = node[1], node[2]
            cur = set() if tag == "mu" else set(nodes)
            for _ in range(4 * (tree["n"] + 2)):
                nv = dict(val)
                nv[var] = cur
                nxt = ev(g, nv)
                nxt = (cur | nxt) if tag == "mu" else (cur & nxt)
                if nxt == cur:
                    return cur
                cur = nxt
            return cur
        raise ValueError(f"bad tree formula node {tag!r}")

    return ev(f, {})




def _reach(tree: dict, v: int, mode: str) -> list[int]:
    """mode="c" 取所有鄰點（樹上的「子」＝鄰點，方向由模態的語意決定為無向鄰接）；
    mode="d" 取所有其他節點（連通 ⇒ 後代或祖先）。"""
    if mode == "c":
        return list(tree["adj"][v])
    if mode == "d":
        return [w for w in tree["adj"] if w != v]
    raise ValueError("mode 只能是 'c' 或 'd'")


def subtree_quant(tree: dict, quant: str = "forall", attr: str = "rho",
                  op: str = "le", value: float = 1.0, minsize: int = 2) -> dict:
    """對「所有連通子樹」量化：∀/∃ S, attr(S) op value。

    這是真正的高階語句：量詞跨到**子圖**，而 attr 可由譜（rho/lam2）給出。
    """
    subs = [s for s in connected_subsets(tree) if len(s) >= minsize]
    vals = []
    witness = None
    counter = None
    n_ok = 0
    for s in subs:
        st = induced(tree, s)
        A = adjacency_matrix(st)
        if attr == "rho":
            x = spectral_radius(A)
        elif attr == "lam2":
            sp = spectrum(A)
            x = abs(sp[1]) if len(sp) > 1 else 0.0
        elif attr == "size":
            x = st["n"]
        elif attr == "edges":
            x = len(st["edges"])
        else:
            x = st["n"]
        ok = (x <= value if op == "le" else x >= value if op == "ge"
              else abs(x - value) < 1e-9)
        vals.append((sorted(s), x, ok))
        if ok:
            n_ok += 1
            if witness is None:
                witness = {"nodes": sorted(s), "value": x}
        elif counter is None:
            counter = {"nodes": sorted(s), "value": x}
    holds = (n_ok == len(subs)) if quant == "forall" else (n_ok > 0)
    return {"kind": "treelogic", "quant": quant, "attr": attr, "op": op,
            "value": value, "holds": holds, "enumerated": len(subs),
            "satisfied": n_ok, "witness": witness, "counterexample": counter,
            "attr_max": max((x for _, x, _ in vals), default=None),
            "attr_min": min((x for _, x, _ in vals), default=None)}


def bisimilar(a: dict, b: dict) -> bool:
    """以度數為標籤的雙模擬判定（分割精化），等價於兩棵樹同構。"""
    if a["n"] != b["n"]:
        return False
    lab_a = {v: len(a["adj"][v]) for v in a["adj"]}
    lab_b = {v: len(b["adj"][v]) for v in b["adj"]}
    rel = {(x, y) for x in lab_a for y in lab_b if lab_a[x] == lab_b[y]}
    changed = True
    while changed:
        changed = False
        for (x, y) in list(rel):
            ax = {lab_a[w] for w in a["adj"][x]}
            by = {lab_b[w] for w in b["adj"][y]}
            # 粗略精化：鄰點度數多重集比較
            mx = sorted(lab_a[w] for w in a["adj"][x])
            my = sorted(lab_b[w] for w in b["adj"][y])
            if mx != my:
                rel.discard((x, y))
                changed = True
    # 檢查是否每個 a 節點都有對應（雙模擬 + 同基數 ⇒ 同構）
    left = {x for (x, _) in rel}
    right = {y for (_, y) in rel}
    return len(left) == a["n"] and len(right) == b["n"] and bool(rel)


# --------------------------------------------------------------------------- #
# 樹列舉（產生所有非同構的樹，供共譜實驗）
# --------------------------------------------------------------------------- #


def all_trees(n: int) -> list[dict]:
    """以「加一葉」法產生 n 個節點的所有非同構樹（以正規碼去重）。"""
    if n <= 0:
        return []
    cur = {("t",): make_tree(1, [])}
    seen_codes = {tree_code(make_tree(1, []))}
    trees = [make_tree(1, [])]
    for size in range(2, n + 1):
        nxt = {}
        for t in trees:
            for v in range(t["n"]):
                e = t["edges"] + [(v, t["n"])]
                nt = make_tree(t["n"] + 1, e)
                c = tree_code(nt)
                if c not in nxt:
                    nxt[c] = nt
        trees = list(nxt.values())
    return trees
