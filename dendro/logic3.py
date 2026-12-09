"""第四輪邏輯引擎：Kripke/模態邏輯、μ-演算、CEGAR、依賴型別、相繼式演算、
三階量化（對函數量化）、有限範疇的泛性質。

全部標準庫；`interp` 的六個邏輯形式（kripke / mucalc / depend / sequent / hol3 /
category）直接呼叫此處，`topics_c` 的 Python 軌也共用同一份核心。
"""
from __future__ import annotations

import itertools
import math

from . import num as N

# --------------------------------------------------------------------------- #
# 有限 Kripke 結構與模態公式
# --------------------------------------------------------------------------- #

def lts(nodes: int, edges, labels=None) -> dict:
    """標號轉移系統：edges = [[u, v, label], …]（label 可省略 → 0）。"""
    n = int(nodes)
    succ = {}
    for e in edges:
        u, v = int(e[0]), int(e[1])
        a = e[2] if len(e) > 2 else 0
        succ.setdefault((u, a), set()).add(v)
    return {"nodes": n, "succ": succ,
            "labels": sorted({a for (_, a) in succ})}


def modal_eval(f: dict, lts_: dict, valuation: dict) -> set[int]:
    """回傳公式 f 在 LTS 上為真的節點集合。

    公式節點：("atom", name) | ("box", label, f) | ("dia", label, f) |
             ("not", f) | ("and", [f…]) | ("or", [f…]) | ("imp", f, g)
    """
    tag = f[0]
    if tag == "atom":
        return set(valuation.get(f[1], ()))
    if tag == "not":
        return set(range(lts_["nodes"])) - modal_eval(f[1], lts_, valuation)
    if tag == "and":
        out = set(range(lts_["nodes"]))
        for g in f[1]:
            out &= modal_eval(g, lts_, valuation)
        return out
    if tag == "or":
        out: set = set()
        for g in f[1]:
            out |= modal_eval(g, lts_, valuation)
        return out
    if tag == "imp":
        return (set(range(lts_["nodes"])) - modal_eval(f[1], lts_, valuation)) | \
            modal_eval(f[2], lts_, valuation)
    if tag == "box":
        inner = modal_eval(f[2], lts_, valuation)
        out = set()
        for s in range(lts_["nodes"]):
            if all(t in inner for t in lts_["succ"].get((s, f[1]), ())):
                out.add(s)
        return out
    if tag == "dia":
        inner = modal_eval(f[2], lts_, valuation)
        out = set()
        for s in range(lts_["nodes"]):
            if any(t in inner for t in lts_["succ"].get((s, f[1]), ())):
                out.add(s)
        return out
    raise ValueError(f"bad modal formula node {tag!r}")


def modal_check(f: dict, lts_: dict, valuation: dict, init: int = 0) -> dict:
    sat = modal_eval(f, lts_, valuation)
    return {"kind": "kripke", "holds": init in sat, "models": sorted(sat),
            "size": len(sat), "nodes": lts_["nodes"], "init": init,
            "states": lts_["nodes"]}


# --------------------------------------------------------------------------- #
# μ-演算（最小／最大不動點，含交替深度）
# --------------------------------------------------------------------------- #

def mucalc_eval(f, lts_: dict, valuation: dict) -> set[int]:
    """μ-演算：("mu", X, f) 取最小不動點、("nu", X, f) 取最大不動點。

    不動點以 Kleene 迭代求（單調 ⇒ 有限步收斂），並回報迭代次數。
    """
    tag = f[0]
    if tag in ("mu", "nu"):
        var, body = f[1], f[2]
        allnodes = set(range(lts_["nodes"]))
        cur = set() if tag == "mu" else set(allnodes)
        it = 0
        while True:
            it += 1
            val = dict(valuation)
            val[var] = cur
            nxt = mucalc_eval(body, lts_, val)
            if tag == "mu":
                nxt = cur | nxt
            else:
                nxt = cur & nxt
            if nxt == cur:
                return cur
            cur = nxt
            if it > 4 * (lts_["nodes"] + 2):
                return cur
    if tag in ("atom", "var"):
        return set(valuation.get(f[1], ()))
    if tag == "not":
        return set(range(lts_["nodes"])) - mucalc_eval(f[1], lts_, valuation)
    if tag == "and":
        out = set(range(lts_["nodes"]))
        for g in f[1]:
            out &= mucalc_eval(g, lts_, valuation)
        return out
    if tag == "or":
        out = set()
        for g in f[1]:
            out |= mucalc_eval(g, lts_, valuation)
        return out
    if tag == "imp":
        return (set(range(lts_["nodes"])) - mucalc_eval(f[1], lts_, valuation)) | \
            mucalc_eval(f[2], lts_, valuation)
    if tag == "box":
        inner = mucalc_eval(f[2], lts_, valuation)
        return {s for s in range(lts_["nodes"])
                if all(t in inner for t in lts_["succ"].get((s, f[1]), ()))}
    if tag == "dia":
        inner = mucalc_eval(f[2], lts_, valuation)
        return {s for s in range(lts_["nodes"])
                if any(t in inner for t in lts_["succ"].get((s, f[1]), ()))}
    raise ValueError(f"bad mucalc node {tag!r}")


def mucalc_check(f, lts_: dict, valuation: dict, init: int = 0) -> dict:
    sat = mucalc_eval(f, lts_, valuation)
    # 交替深度（NestedFixpointDepth）：μ/nu 交錯的最大層數
    def alt(node, cur=0, seen=None):
        seen = seen or []
        tag = node[0]
        if tag in ("mu", "nu"):
            is_new = (not seen) or seen[-1] != tag
            return alt(node[2], cur + (1 if is_new else 0), seen + [tag])
        if tag in ("not",):
            return alt(node[1], cur, seen)
        if tag in ("and", "or"):
            return max([alt(g, cur, seen) for g in node[1]] or [cur])
        if tag == "imp":
            return max(alt(node[1], cur, seen), alt(node[2], cur, seen))
        if tag in ("box", "dia"):
            return alt(node[2], cur, seen)
        return cur
    return {"kind": "mucalc", "holds": init in sat, "models": sorted(sat),
            "size": len(sat), "alternation": alt(f), "nodes": lts_["nodes"],
            "init": init}


# --------------------------------------------------------------------------- #
# CEGAR：謂詞抽象 + 反例引導精化
# --------------------------------------------------------------------------- #

def cegar(n_bits: int = 4, bad: int = 13, guard: bool = True, max_iter: int = 20) -> dict:
    """在「受守衛計數器」上跑 CEGAR（反例引導的抽象精化）。

    具體系統：狀態 0 … 2^n−1；x → x+1，但**進入 bad 的那條邊被守衛封鎖**
    （guard=True），故 bad 在具體系統中不可達。
    抽象：以「已加入的位元謂詞」把狀態分塊；抽象邊 B→B' 存在 ⇔ 存在具體邊。

    反例引導：若抽象可達 bad 的塊但具體不可達 ⇒ 加入能最有效切割該塊的位元；
    重複直到 bad 的塊成為單點（此時唯一入邊已被守衛封鎖）⇒ 證得安全。
    這正是「迭代閉環軌道」：抽象可達集隨迭代單調收縮，最終閉合。
    """
    m = 1 << int(n_bits)
    edges = [(x, (x + 1) % m) for x in range(m)]
    if guard:
        edges = [(x, y) for (x, y) in edges if y != bad]
    succ_c = {}
    for (x, y) in edges:
        succ_c.setdefault(x, []).append(y)
    preds: list[int] = []
    history = []
    blocks = {}
    abstract_edges = set()
    reach = set()

    def key(x: int) -> tuple:
        return tuple((x >> b) & 1 for b in preds)

    def build():
        nonlocal blocks, abstract_edges
        blocks = {}
        for x in range(m):
            blocks.setdefault(key(x), []).append(x)
        abstract_edges = set()
        for (x, y) in edges:
            kx, ky = key(x), key(y)
            if kx != ky:
                abstract_edges.add((kx, ky))

    def abstract_reach():
        start = key(0)
        seen = {start}
        frontier = [start]
        while frontier:
            b = frontier.pop()
            for (u, v) in abstract_edges:
                if u == b and v not in seen:
                    seen.add(v)
                    frontier.append(v)
        return seen

    build()
    for it in range(1, max_iter + 1):
        bad_key = key(bad)
        reach = abstract_reach()
        spurious = bad_key in reach and not _bfs_reach_list(succ_c, 0, bad, m)
        conc = set()
        for kb in reach:
            conc.update(blocks[kb])
        history.append({"iter": it, "preds": list(preds), "blocks": len(blocks),
                        "abstract_states": len(reach), "spurious": spurious,
                        "block_of_bad": len(blocks[bad_key]),
                        "_conc": conc})
        if bad_key not in reach:
            break                      # 已證安全（抽象不可達 ⇒ 具體不可達）
        if not spurious:
            break                      # 真反例存在
        # 精化：加入 bad 的最高未追蹤位元（最能分割其等價塊）
        cand = [b for b in range(int(n_bits)) if b not in preds]
        if not cand:
            break
        preds.append(max(cand))
        build()

    bad_key = key(bad)
    reach = abstract_reach()
    concrete = _bfs_reach_list(succ_c, 0, bad, m)
    return {"kind": "cegar", "iterations": len(history), "predicates": list(preds),
            "blocks": len(blocks), "abstract_states": len(reach),
            "abstract_safe": bad_key not in reach,
            "concrete_reachable": concrete,
            "sound": (bad_key not in reach) <= (not concrete),
            "nested": all(history[i + 1]["_conc"] <= history[i]["_conc"]
                          for i in range(len(history) - 1)),
            "conc_sizes": [len(h["_conc"]) for h in history],
            "block_sizes": [h["block_of_bad"] for h in history],
            "history": [{k: v for k, v in h.items() if k != "_conc"} for h in history], "n_bits": int(n_bits), "bad": bad, "guard": guard}


def _bfs_reach_list(succ: dict, start: int, target: int, m: int) -> bool:
    seen = {start}
    stack = [start]
    while stack:
        x = stack.pop()
        if x == target:
            return True
        for y in succ.get(x, ()):
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return False


# --------------------------------------------------------------------------- #
# 依賴型別（λΠ + Nat + natrec）：證明項檢查與正規化
# --------------------------------------------------------------------------- #

class TypeError_(Exception):
    pass


NAT = ("Nat",)
TYPE = ("Type",)


def _is_nat_ty(t) -> bool:
    return t == NAT


def shift(term, d: int, cutoff: int = 0):
    """de Bruijn 位移（用於 β-歸約）。"""
    tag = term[0]
    if tag == "var":
        return ("var", term[1] + d) if term[1] >= cutoff else term
    if tag == "lam":
        return ("lam", term[1], shift(term[2], d, cutoff + 1))
    if tag == "pi":
        return ("pi", term[1], shift(term[2], d, cutoff), shift(term[3], d, cutoff + 1))
    if tag == "app":
        return ("app", shift(term[1], d, cutoff), shift(term[2], d, cutoff))
    if tag == "succ":
        return ("succ", shift(term[1], d, cutoff))
    if tag == "natrec":
        return ("natrec", shift(term[1], d, cutoff), shift(term[2], d, cutoff),
                shift(term[3], d, cutoff))
    return term


def subst(term, j: int, s):
    """term[j := s]（de Bruijn 標準替換）。"""
    tag = term[0]
    if tag == "var":
        return s if term[1] == j else term
    if tag == "lam":
        return ("lam", term[1], subst(term[2], j + 1, shift(s, 1)))
    if tag == "pi":
        return ("pi", term[1], subst(term[2], j, s), subst(term[3], j + 1, shift(s, 1)))
    if tag == "app":
        return ("app", subst(term[1], j, s), subst(term[2], j, s))
    if tag == "succ":
        return ("succ", subst(term[1], j, s))
    if tag == "natrec":
        return ("natrec", subst(term[1], j, s), subst(term[2], j, s), subst(term[3], j, s))
    return term


def normalise(term, steps: int = 200):
    """β-正規化（含 natrec 的 ι-歸約）；回傳 (正規形, 步數)。"""
    for k in range(steps):
        nxt = _step(term)
        if nxt is None:
            return term, k
        term = nxt
    return term, steps


def _step(term):
    tag = term[0]
    if tag == "app":
        f, a = term[1], term[2]
        if f[0] == "lam":
            return subst(f[2], 0, a)
        nf = _step(f)
        if nf is not None:
            return ("app", nf, a)
        na = _step(a)
        return ("app", f, na) if na is not None else None
    if tag == "succ":
        n = _step(term[1])
        return ("succ", n) if n is not None else None
    if tag == "natrec":
        _, base, step_, scrut = term
        if scrut[0] == "zero":
            return base
        if scrut[0] == "succ":
            pred = scrut[1]
            return ("app", ("app", step_, pred), ("natrec", base, step_, pred))
        n = _step(scrut)
        return ("natrec", base, step_, n) if n is not None else None
    if tag == "lam":
        n = _step(term[2])
        return ("lam", term[1], n) if n is not None else None
    if tag == "pi":
        n = _step(term[3])
        return ("pi", term[1], term[2], n) if n is not None else None
    return None


def _ctx_push(ctx, dom):
    """把定義域推入脈絡：既有型別與新定義域都 ↑¹（de Bruijn 慣例）。"""
    return [shift(t, 1) for t in ctx] + [shift(dom, 1)]


def infer(term, ctx=None):
    """型別推導（依賴型別核心）：回傳型別，失敗丟 TypeError_。"""
    ctx = ctx or []
    tag = term[0]
    if tag == "type":
        return TYPE
    if tag == "nat":
        return TYPE
    if tag == "zero":
        return NAT
    if tag == "var":
        try:
            return ctx[len(ctx) - 1 - term[1]]
        except IndexError:
            raise TypeError_(f"unbound de Bruijn index {term[1]}")
    if tag == "succ":
        t = infer(term[1], ctx)
        if not _is_nat_ty(t):
            raise TypeError_("succ 需要 Nat")
        return NAT
    if tag == "lam":
        # 脈絡的 de Bruijn 位移：推入內層綁定時，既有型別與新定義域都要 ↑¹，
        # 如此 Π 的對域可以直接用擴充脈絡的表達式（先前版本的 shift 位置有誤）。
        body_ty = infer(term[2], _ctx_push(ctx, term[1]))
        return ("pi", "_", term[1], body_ty)
    if tag == "pi":
        infer(term[2], ctx)
        infer(term[3], _ctx_push(ctx, term[2]))
        return TYPE
    if tag == "app":
        fty = infer(term[1], ctx)
        if fty[0] != "pi":
            raise TypeError_("應用需要函式型別")
        arg_ty = infer(term[2], ctx)
        if normalise(fty[2])[0] != normalise(arg_ty)[0]:
            raise TypeError_("引數型別不符")
        return normalise(subst(fty[3], 0, term[2]))[0]
    if tag == "natrec":
        # 單純型片段：natrec 的型別取 base 的型別；step : Nat → A → A
        _, base, step_, scrut = term
        if not _is_nat_ty(infer(scrut, ctx)):
            raise TypeError_("natrec 的受算子需要 Nat")
        base_ty = infer(base, ctx)
        step_ty = infer(step_, ctx)
        if step_ty[0] != "pi" or normalise(step_ty[2])[0] != NAT:
            raise TypeError_("natrec 的 step 需要 Nat → (A → A)")
        return base_ty
    raise TypeError_(f"unknown term {tag!r}")


def term_size(t) -> int:
    tag = t[0]
    if tag in ("zero", "var", "nat", "type"):
        return 1
    if tag in ("succ", "lam"):
        return 1 + term_size(t[-1])
    if tag == "pi":
        return 1 + term_size(t[2]) + term_size(t[3])
    if tag == "app":
        return 1 + term_size(t[1]) + term_size(t[2])
    if tag == "natrec":
        return 1 + sum(term_size(x) for x in t[1:4])
    return 1


def term_depth(t) -> int:
    tag = t[0]
    if tag in ("zero", "var", "nat", "type"):
        return 1
    if tag in ("succ", "lam"):
        return 1 + term_depth(t[-1])
    if tag == "pi":
        return 1 + max(term_depth(t[2]), term_depth(t[3]))
    if tag == "app":
        return 1 + max(term_depth(t[1]), term_depth(t[2]))
    if tag == "natrec":
        return 1 + max(term_depth(x) for x in t[1:4])
    return 1


# --------------------------------------------------------------------------- #
# 相繼式演算（命題邏輯 LJ，無切割證明搜尋）
# --------------------------------------------------------------------------- #

def prove(hyps, goal, depth: int = 12) -> dict:
    """命題直覺主義相繼式：hyps/goal 為公式字串的結構化形式。

    公式：("atom", 名) | ("and", a, b) | ("or", a, b) | ("imp", a, b) | ("false",)
    """
    steps = {"n": 0}
    proof = _prove(list(hyps), goal, depth, steps)
    return {"kind": "sequent", "holds": proof is not None, "steps": steps["n"],
            "proof_size": proof if proof else 0, "depth": depth}


def _dedupe(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def _prove(hyps, goal, depth, steps) -> int | None:
    """深度優先的 LJ 搜尋；回傳證明大小（節點數）或 None。"""
    if depth <= 0:
        return None
    steps["n"] += 1
    hyps = _dedupe(hyps)
    if goal in hyps or ("false",) in hyps:
        return 1
    tag = goal[0]
    # 右規則優先
    if tag == "and":
        a = _prove(hyps, goal[1], depth - 1, steps)
        if a is not None:
            b = _prove(hyps, goal[2], depth - 1, steps)
            if b is not None:
                return 1 + a + b
    elif tag == "imp":
        r = _prove(hyps + [goal[1]], goal[2], depth - 1, steps)
        if r is not None:
            return 1 + r
    elif tag == "or":
        a = _prove(hyps, goal[1], depth - 1, steps)
        if a is not None:
            return 1 + a
        b = _prove(hyps, goal[2], depth - 1, steps)
        if b is not None:
            return 1 + b
    # 左規則：拆解假設（右規則失敗後才試，保證搜尋完備於本深度）
    for i, h in enumerate(hyps):
        rest = hyps[:i] + hyps[i + 1:]
        if h[0] == "and":
            r = _prove(rest + [h[1], h[2]], goal, depth - 1, steps)
            if r is not None:
                return 1 + r
        elif h[0] == "imp":
            r = _prove(rest + [h[2]], goal, depth - 1, steps)
            if r is not None:
                r2 = _prove(hyps, h[1], depth - 1, steps)
                if r2 is not None:
                    return 1 + r + r2
        elif h[0] == "or":
            r1 = _prove(rest + [h[1]], goal, depth - 1, steps)
            if r1 is not None:
                r2 = _prove(rest + [h[2]], goal, depth - 1, steps)
                if r2 is not None:
                    return 1 + r1 + r2
    return None


# --------------------------------------------------------------------------- #
# 三階量化：對「函數」量化
# --------------------------------------------------------------------------- #

def functions(n: int, kind: str = "all"):
    """列出函數 f: U→U 的族（kind: all / perm / inj）。"""
    if kind == "perm":
        for p in itertools.permutations(range(n)):
            yield {i: p[i] for i in range(n)}
        return
    for vals in itertools.product(range(n), repeat=n):
        f = {i: vals[i] for i in range(n)}
        if kind == "inj" and len(set(vals)) != n:
            continue
        yield f


def eval3(f, funcs: dict, env: dict) -> bool:
    """三階公式求值：原子 `f(x) = y`、命題 P、等式、量詞（元素與函數）。"""
    tag = f[0]
    if tag == "true":
        return True
    if tag == "false":
        return False
    if tag == "appl":            # f(x) = y
        name, x, y = f[1], f[2], f[3]
        return funcs[name][env[x]] == env[y]
    if tag == "rel":
        return tuple(env[a] for a in f[2]) in f[3]
    if tag == "eq":
        return env[f[1]] == env[f[2]]
    if tag == "neq":
        return env[f[1]] != env[f[2]]
    if tag == "not":
        return not eval3(f[1], funcs, env)
    if tag == "and":
        return all(eval3(g, funcs, env) for g in f[1])
    if tag == "or":
        return any(eval3(g, funcs, env) for g in f[1])
    if tag == "imp":
        return (not eval3(f[1], funcs, env)) or eval3(f[2], funcs, env)
    if tag == "all":
        var, body = f[1], f[2]
        return all(eval3(body, funcs, {**env, var: v}) for v in range(f[3]))
    if tag == "some":
        var, body = f[1], f[2]
        return any(eval3(body, funcs, {**env, var: v}) for v in range(f[3]))
    raise ValueError(f"bad third-order node {tag!r}")


def hol3_query(quant: str, fnames: list[str], size: int, kind: str, formula) -> dict:
    """對函數（而非僅關係）量化：遍歷函數族檢查公式。"""
    fam = list(functions(size, kind))
    checked = 0
    for combo in itertools.product(fam, repeat=len(fnames)):
        funcs = dict(zip(fnames, combo))
        checked += 1
        val = eval3(formula, funcs, {})
        if quant == "forall" and not val:
            return {"kind": "hol3", "holds": False, "checked": checked,
                    "total": len(fam) ** len(fnames), "countermodel": combo[0],
                    "size": size, "base": kind}
        if quant == "exists" and val:
            return {"kind": "hol3", "holds": True, "checked": checked,
                    "total": len(fam) ** len(fnames), "witness": combo[0],
                    "size": size, "base": kind}
    return {"kind": "hol3", "holds": quant == "forall", "checked": checked,
            "total": len(fam) ** len(fnames), "size": size, "base": kind}


# --------------------------------------------------------------------------- #
# 有限範疇與泛性質（乘積／極限）
# --------------------------------------------------------------------------- #

def build_category(objects, gens) -> dict:
    """由「無環生成圖」建立自由範疇：態射 = 路徑，合成 = 串接。

    因為圖無環，路徑集有限；自由範疇的態射是正規形式，路徑相等即態射相等，
    因此唯一性（泛性質的核心）可以精確判定，而非靠字串比對。
    """
    objs = list(objects)
    gtab = {name: (d, c) for name, d, c in gens}
    succ = {}
    for name, (d, c) in gtab.items():
        succ.setdefault(d, []).append(name)
    state = {}

    def _acyclic(u, stack):
        state[u] = 1
        for name in succ.get(u, ()):
            v = gtab[name][1]
            if state.get(v) == 1:
                raise ValueError("build_category 需要無環生成圖（否則路徑集無限）")
            if v not in state:
                _acyclic(v, stack)
        state[u] = 2

    for u in objs:
        if u not in state:
            _acyclic(u, [])

    def walk(u):
        out = [()]
        for name in succ.get(u, ()):
            for tail in walk(gtab[name][1]):
                out.append((name,) + tail)
        return out

    hom = {(a, b): [] for a in objs for b in objs}
    count = 0
    for a in objs:
        for path in walk(a):
            b = gtab[path[-1]][1] if path else a
            hom[(a, b)].append(path)
            count += 1
    return {"objects": objs, "gens": gtab, "hom": hom, "morphism_count": count,
            "morphisms": [(a, b, path) for (a, b), ps in hom.items() for path in ps]}


def compose(path1, path2):
    """自由範疇中的合成：路徑串接（path1: Q→P，path2: P→d）。"""
    return tuple(path1) + tuple(path2)


def product_universal(cat: dict, diagram) -> dict:
    """檢查圖表 diagram 的乘積是否存在，並回傳泛錐。

    錐 = (頂點 P, 投影族 proj_i: P→d_i)；泛錐 = 對每個錐 (Q,q)，
    存在**唯一** g: Q→P 使 proj_i∘g = q_i（以自由範疇的正規形式精確比較）。
    """
    objs = cat["objects"]
    hom = cat["hom"]
    diagram = list(diagram)
    for apex in objs:
        picks = [hom.get((apex, x), []) for x in diagram]
        if any(not p for p in picks):
            continue
        for combo in itertools.product(*picks):
            universal, witnesses = True, 0
            for other in objs:
                oc = [hom.get((other, x), []) for x in diagram]
                if any(not p for p in oc):
                    continue
                for ocombo in itertools.product(*oc):
                    meds = [g for g in hom.get((other, apex), [])
                            if all(compose(g, pj) == q
                                   for pj, q in zip(combo, ocombo))]
                    if len(meds) != 1:
                        universal = False
                        break
                    witnesses += 1
                if not universal:
                    break
            if universal:
                return {"kind": "category", "objects": len(objs),
                        "morphisms": cat["morphism_count"], "product_exists": True,
                        "product": {"apex": apex, "projections": [list(c) for c in combo],
                                    "cones_checked": witnesses},
                        "diagram": diagram}
    return {"kind": "category", "objects": len(objs),
            "morphisms": cat["morphism_count"], "product_exists": False,
            "product": None, "diagram": diagram}
