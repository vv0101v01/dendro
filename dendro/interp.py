"""Dendro interpreter: values, builtins and the twelve statement forms."""
from __future__ import annotations

import cmath
import math
import random
import time
from fractions import Fraction

from . import num as N
from . import dynsys as DS
from . import dyngen as DG
from .dyngen import branch, leaf
from . import power as PW
from . import logic3 as L3
from . import topics4 as T4
from .core import parse, hol_to_sequent
from .exact import det as exact_det

CTX: dict = {"schedule": "naive", "ops": 0, "lanes": 4}


class DendroError(Exception):
    pass


# --------------------------------------------------------------------------- #
# series ring (exact rationals) for `species`
# --------------------------------------------------------------------------- #


def _pad(a, n):
    a = [Fraction(x) for x in a[:n]]
    return a + [Fraction(0)] * (n - len(a))


def _ps_add(a, b, n):
    a, b = _pad(a, n), _pad(b, n)
    return [a[i] + b[i] for i in range(n)]


def _ps_mul(a, b, n):
    a, b = _pad(a, n), _pad(b, n)
    out = [Fraction(0)] * n
    for i, ai in enumerate(a):
        if ai:
            for j in range(n - i):
                if b[j]:
                    out[i + j] += ai * b[j]
    return out


def _ps_inv(a, n):
    a = _pad(a, n)
    if a[0] == 0:
        raise DendroError("series with zero constant term is not invertible")
    inv0 = 1 / a[0]
    b = [inv0] + [Fraction(0)] * (n - 1)
    for k in range(1, n):
        b[k] = -sum(a[i] * b[k - i] for i in range(1, k + 1)) * inv0
    return b


def _ps_exp(a, n, fact=None):
    """exp of a series with zero constant term (exact rationals)."""
    terms = [[Fraction(1)] + [Fraction(0)] * (n - 1)]
    power = [Fraction(1)] + [Fraction(0)] * (n - 1)
    acc = [Fraction(0)] * n
    for k in range(0, n + 1):
        for i in range(n):
            acc[i] += power[i] / math.factorial(k)
        power = _ps_mul(power, a, n)
    return acc


class Species:
    """Symbolic combinatorial species (unlabelled / OGF reading)."""

    def __init__(self, node):
        self.node = node

    # algebra ------------------------------------------------------------
    def __add__(self, other):
        return Species(("add", self.node, _as_species(other).node))

    __radd__ = __add__

    def __mul__(self, other):
        return Species(("mul", self.node, _as_species(other).node))

    __rmul__ = __mul__

    def __repr__(self):
        return f"Species{self.node}"

    # evaluation ---------------------------------------------------------
    def _eval(self, self_series, n):
        return _species_series(self.node, self_series, n)

    def solve(self, n: int) -> list[Fraction]:
        n = int(n) + 1
        cur = [Fraction(0)] * n
        for _ in range(n + 1):
            nxt = self._eval(cur, n)
            if nxt == cur:
                break
            cur = nxt
        return cur

    def coefficients(self, n=None):
        order = 12 if n is None else n
        return self.solve(order)[: int(order) + 1]

    def __getitem__(self, k):
        return self.coefficients(max(12, int(k)))[int(k)]

    # attributes ---------------------------------------------------------
    @property
    def coeffs(self):
        return self.coefficients(12)


def _as_species(x):
    if isinstance(x, Species):
        return x
    if isinstance(x, (int, float, Fraction)):
        return Species(("num", Fraction(x)))
    raise DendroError(f"{x!r} is not a species")


def _species_series(node, self_series, n):
    tag = node[0]
    if tag == "x":
        return [Fraction(0), Fraction(1)] + [Fraction(0)] * (n - 2)
    if tag == "self":
        return list(self_series)
    if tag == "one":
        return [Fraction(1)] + [Fraction(0)] * (n - 1)
    if tag == "num":
        return [Fraction(node[1])] + [Fraction(0)] * (n - 1)
    if tag == "add":
        return _ps_add(_species_series(node[1], self_series, n),
                       _species_series(node[2], self_series, n), n)
    if tag == "mul":
        return _ps_mul(_species_series(node[1], self_series, n),
                       _species_series(node[2], self_series, n), n)
    if tag == "seq":
        s = _species_series(node[1], self_series, n)
        return _ps_inv(_ps_add([Fraction(1)], [-x for x in s], n), n)
    if tag == "set":
        s = _species_series(node[1], self_series, n)
        if s[0] != 0:
            raise DendroError("SET requires a species without constant term")
        return _ps_exp(s, n)
    raise DendroError(f"unknown species node {tag}")


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #


class Env(dict):
    def __init__(self, parent: "Env | None" = None, **kw):
        super().__init__(**kw)
        self.parent = parent

    def lookup(self, name):
        e = self
        while e is not None:
            if name in e:
                return e[name]
            e = e.parent
        raise DendroError(f"unbound name {name!r}")

    def set(self, name, value):
        self[name] = value
        return value


def _attr(obj, name):
    if isinstance(obj, dict) and name in obj:
        return obj[name]
    if isinstance(obj, Species) and name == "coeffs":
        return [float(x) for x in obj.coeffs]
    if hasattr(obj, name):
        return getattr(obj, name)
    raise DendroError(f"no attribute {name!r} on {type(obj).__name__}")


def _index(obj, idx):
    if isinstance(idx, float) and float(idx).is_integer():
        idx = int(idx)
    try:
        return obj[idx]
    except Exception as exc:      # noqa: BLE001
        raise DendroError(f"cannot index {type(obj).__name__} with {idx!r}") from exc


# --------------------------------------------------------------------------- #
# arithmetic
# --------------------------------------------------------------------------- #


def _is_num(x):
    return isinstance(x, (int, float, complex, Fraction)) and not isinstance(x, bool)


def _elemwise(a, b, f):
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise DendroError("shape mismatch")
        return [_elemwise(x, y, f) for x, y in zip(a, b)]
    return f(a, b)


def _add(a, b):
    if isinstance(a, Species) or isinstance(b, Species):
        return _as_species(a) + _as_species(b)
    if isinstance(a, list) or isinstance(b, list):
        return _elemwise(a, b, lambda x, y: x + y)
    return a + b


def _mul(a, b):
    if isinstance(a, Species) or isinstance(b, Species):
        return _as_species(a) * _as_species(b)
    if isinstance(a, list) and _is_num(b):
        return [_mul(x, b) for x in a]
    if isinstance(b, list) and _is_num(a):
        return [_mul(a, y) for y in b]
    if isinstance(a, list) and isinstance(b, list):
        return _elemwise(a, b, lambda x, y: x * y)
    return a * b


def _pow(a, b):
    if isinstance(a, list):                       # matrix power
        if not (_is_num(b) and float(b).is_integer()):
            raise DendroError("matrix power needs an integer exponent")
        out = N.eye(len(a))
        for _ in range(int(b)):
            out = N.mat_mul(out, a)
        return out
    return a ** b


def _truediv(a, b):
    if isinstance(a, list):
        return [_truediv(x, b) for x in a]
    return a / b


def _cmp(op, a, b):
    if op == "==":
        return a == b
    if op == "!=":
        return a != b
    if op == "<":
        return a < b
    if op == "<=":
        return a <= b
    if op == ">":
        return a > b
    if op == ">=":
        return a >= b
    raise DendroError(op)


# --------------------------------------------------------------------------- #
# tree helpers
# --------------------------------------------------------------------------- #


def tree_size(t):
    return 1 + sum(tree_size(k) for k in t["kids"])


def tree_depth(t):
    return 0 if not t["kids"] else 1 + max(tree_depth(k) for k in t["kids"])


def tree_leaves(t):
    if not t["kids"]:
        return [t["label"]]
    out = []
    for k in t["kids"]:
        out.extend(tree_leaves(k))
    return out


def tree_render(t):
    if not t["kids"]:
        return str(t["label"])
    return "{" + " | ".join(tree_render(k) for k in t["kids"]) + "}"


# --------------------------------------------------------------------------- #
# kernels: schedules, op counting, energy model
# --------------------------------------------------------------------------- #

# 能量常數集中在 dendro.power，此處不再重複定義（單一真相來源）
PJ_FP64_FMA = PW.PJ_FP64_FMA
PJ_FP32_FMA = PW.PJ_FP32_FMA
PJ_PER_BYTE_DRAM = PW.PJ_PER_BYTE_DRAM


def _dot(a, b):
    sched = CTX["schedule"]
    if sched == "naive":
        s = 0.0
        for i in range(len(a)):
            CTX["ops"] += 2
            s += a[i] * b[i]
        return s
    lanes = CTX["lanes"]
    acc = [0.0] * lanes
    n = len(a)
    full = n - n % lanes
    for i in range(0, full, lanes):
        CTX["ops"] += 2 * lanes
        for l in range(lanes):
            acc[l] += a[i + l] * b[i + l]
    s = 0.0
    for l in range(lanes):
        s += acc[l]
    for i in range(full, n):
        s += a[i] * b[i]
        CTX["ops"] += 2
    return s


def _matmul(A, B):
    if B and not isinstance(B[0], (list, tuple)):        # matrix times vector
        return [sum(A[i][k] * B[k] for k in range(len(B))) for i in range(len(A))]
    sched = CTX["schedule"]
    n, m, p = len(A), len(B), len(B[0])
    C = [[0.0] * p for _ in range(n)]
    if sched == "naive":
        for i in range(n):
            for j in range(p):
                s = 0.0
                for k in range(m):
                    CTX["ops"] += 2
                    s += A[i][k] * B[k][j]
                C[i][j] = s
    else:
        lanes = CTX["lanes"]
        for i in range(n):
            for j in range(p):
                acc = [0.0] * lanes
                k = 0
                while k + lanes <= m:
                    for l in range(lanes):
                        acc[l] += A[i][k + l] * B[k + l][j]
                    CTX["ops"] += 2 * lanes
                    k += lanes
                s = sum(acc)
                while k < m:
                    s += A[i][k] * B[k][j]
                    CTX["ops"] += 2
                    k += 1
                C[i][j] = s
    return C


# --------------------------------------------------------------------------- #
# expression evaluation
# --------------------------------------------------------------------------- #


FORM_TAGS = ("match", "walk", "lfp", "kernel", "orbit", "uncertain", "consistent",
             "logic", "temporal", "energy", "tile", "evolve", "hyper")


def ev(node, env: Env):
    tag = node[0]
    if tag in FORM_TAGS:
        return exec_stmt(node, env)
    if tag == "num":
        return node[1]
    if tag == "str":
        return node[1]
    if tag == "bool":
        return node[1]
    if tag == "ident":
        return env.lookup(node[1])
    if tag == "list":
        return [ev(x, env) for x in node[1]]
    if tag == "un":
        v = ev(node[2], env)
        if node[1] == "-":
            return [_neg(x) for x in v] if isinstance(v, list) else -v
        return not v
    if tag == "bin":
        op = node[1]
        if op == "&&":
            return bool(ev(node[2], env)) and bool(ev(node[3], env))
        if op == "||":
            return bool(ev(node[2], env)) or bool(ev(node[3], env))
        a, b = ev(node[2], env), ev(node[3], env)
        if op in ("==", "!=", "<", "<=", ">", ">="):
            return _cmp(op, a, b)
        if op == "+":
            return _add(a, b)
        if op == "-":
            return _add(a, [_neg(x) for x in b] if isinstance(b, list) else -b)
        if op == "*":
            return _mul(a, b)
        if op == "/":
            return _truediv(a, b)
        if op == "%":
            return a % b
        if op in ("^", "**"):
            return _pow(a, b)
        raise DendroError(f"unknown operator {op}")
    if tag == "if":
        return ev(node[2], env) if ev(node[1], env) else ev(node[3], env)
    if tag == "lambda":
        params, body = node[1], node[2]
        return lambda *args: ev(body, Env(env, **dict(zip(params, args))))
    if tag == "call":
        f = ev(node[1], env)
        args = [ev(a, env) for a in node[2]]
        if not callable(f):
            raise DendroError(f"{f!r} is not callable")
        if CTX.get("energy_on"):
            CTX["eng_calls"] += 1
            CTX["eng_elems"] += _count_elems(args)
        return f(*args)
    if tag == "index":
        return _index(ev(node[1], env), ev(node[2], env))
    if tag == "attr":
        return _attr(ev(node[1], env), node[2])
    if tag == "pipe":
        right = node[2]
        if right[0] == "ident":
            return ev(right, env)(ev(node[1], env))
        if right[0] == "call":
            f = ev(right[1], env)
            return f(ev(node[1], env), *[ev(a, env) for a in right[2]])
        return ev(right, env)(ev(node[1], env))
    raise DendroError(f"cannot evaluate {tag}")


def _dist(a, b):
    d = _add(a, [_neg(x) for x in b] if isinstance(b, list) else -b)
    if isinstance(d, list):
        return N.norm_fro(d) if d and isinstance(d[0], list) else N.norm2_vec(d)
    return abs(d)


def _neg(x):
    if isinstance(x, list):
        return [_neg(y) for y in x]
    if isinstance(x, Species):
        return Species(("mul", ("num", Fraction(-1)), x.node))
    return -x


# --------------------------------------------------------------------------- #
# statements
# --------------------------------------------------------------------------- #


def run(src: str, env: Env | None = None) -> tuple[dict, Env]:
    """Execute a Dendro program; returns (namespace, env).

    Every structured statement result (claim/forall/cert/orbit/kernel/lfp/...)
    is appended to ``env['_result_log']`` so a caller can audit the proofs.
    """
    env = env or Env(base_env())
    log: list = []
    env["_result_log"] = log
    for st in parse(src):
        r = exec_stmt(st, env)
        if isinstance(r, dict) and "kind" in r:
            log.append(r)
    ns = {k: v for k, v in env.items() if not k.startswith("_")}
    return ns, env


def exec_block(body, env) -> object:
    val = None
    for st in body:
        val = exec_stmt(st, env)
    return val


EXPR_TAGS = ("bin", "un", "ident", "num", "str", "bool", "list", "call",
             "index", "attr", "pipe", "if", "lambda")




# --------------------------------------------------------------------------- #
# 第四輪：15 個新形式（12 高階邏輯 + 3 硬體協作）
# --------------------------------------------------------------------------- #

def _opt_val(opts, key, default, env):
    v = opts.get(key)
    if v is None:
        return default
    kind, val = v
    if kind == "expr":
        return ev(val, env)
    if kind == "word":
        try:
            return env.lookup(val)
        except (KeyError, DendroError):
            try:
                return int(val)
            except ValueError:
                try:
                    return float(val)
                except ValueError:
                    return val
    return val


def _opt_num(opts, key, default, env):
    v = _opt_val(opts, key, default, env)
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _opt_int(opts, key, default, env):
    v = _opt_num(opts, key, default, env)
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _opt_nums(opts, key, default, env):
    """數值（可嵌套）列表選項 → Python 數值列表。"""
    v = opts.get(key)
    if v is None:
        return default
    kind, val = v
    if kind != "nums":
        return default

    def conv(x):
        if isinstance(x, list):
            return [conv(y) for y in x]
        return ev(x[1], env)
    return conv(val)


def _form_orbitgen(st, env):
    _, name, opts = st
    r = T4.t01_orbitgen(eps=float(_opt_num(opts, "eps", 0.05, env)),
                        steps=_opt_int(opts, "steps", 40, env))
    env.set(name, r)
    return r


def _form_cegar(st, env):
    _, name, opts = st
    r = L3.cegar(n_bits=_opt_int(opts, "bits", 4, env),
                 bad=_opt_int(opts, "bad", 13, env),
                 guard=bool(_opt_num(opts, "guard", 1, env)),
                 max_iter=_opt_int(opts, "maxiter", 24, env))
    env.set(name, r)
    return r


def _form_depend(st, env):
    _, name, opts = st
    term = _opt_val(opts, "term", "plus", env)
    r = T4.t03_depend(term=str(term),
                      n=_opt_int(opts, "n", 2, env),
                      m=_opt_int(opts, "m", 1, env),
                      ladder=_opt_int(opts, "ladder", 6, env))
    if "goal" in opts:
        given = opts.get("given")
        gs = given[1] if given else []
        r["sequent"] = T4.t03_sequent(opts["goal"][1], gs,
                                      depth=_opt_int(opts, "depth", 14, env))
    env.set(name, r)
    return r


def _form_tensor(st, env):
    _, name, opts = st
    r = T4.t04_tensor(chi_max=_opt_int(opts, "chimax", 4, env),
                      steps=_opt_int(opts, "steps", 6, env))
    env.set(name, r)
    return r


def _form_prism(st, env):
    _, name, opts = st
    r = T4.t05_prism(p=_opt_int(opts, "p", 2, env),
                     n=_opt_int(opts, "n", 4, env),
                     depth=_opt_int(opts, "depth", 6, env))
    env.set(name, r)
    return r


def _form_spectral(st, env):
    _, name, opts = st
    r = T4.t06_spectral(nwalk=_opt_int(opts, "nwalk", 40, env))
    env.set(name, r)
    return r


def _form_milstein(st, env):
    _, name, opts = st
    levels = _opt_int(opts, "levels", 6, env)
    sizes = [2 ** (3 + i) for i in range(levels)]
    r = T4.t07_milstein(sizes=tuple(sizes),
                        trials=_opt_int(opts, "trials", 200, env))
    env.set(name, r)
    return r


def _form_teich(st, env):
    _, name, opts = st
    r = T4.t08_teich(p=_opt_int(opts, "p", 3, env),
                     prec=_opt_int(opts, "prec", 4, env),
                     twists=_opt_int(opts, "twists", 5, env))
    env.set(name, r)
    return r


def _form_mirror(st, env):
    _, name, opts = st
    r = T4.t09_mirror(order=_opt_int(opts, "order", 10, env))
    env.set(name, r)
    return r


def _form_floer(st, env):
    _, name, opts = st
    r = T4.t10_floer(k=_opt_int(opts, "k", 1, env),
                     steps=_opt_int(opts, "steps", 4000, env))
    env.set(name, r)
    return r


def _form_cstar(st, env):
    _, name, opts = st
    blocks = _opt_nums(opts, "blocks", [2, 2], env)
    inc = _opt_nums(opts, "incidence", [[2, 2]], env)
    r = T4.t11_cstar(blocks=tuple(int(b) for b in blocks),
                     incidence=tuple(tuple(int(x) for x in row) for row in inc))
    env.set(name, r)
    return r


def _form_dendroid(st, env):
    _, name, opts = st
    r = T4.t12_dendroid(maxsize=_opt_int(opts, "size", 4, env))
    env.set(name, r)
    return r


def _form_pipeline(st, env):
    _, name, opts = st
    r = T4.h04_pipeline(k=_opt_int(opts, "stages", 5, env),
                        n=_opt_int(opts, "ops", 40, env),
                        dep_latency=_opt_int(opts, "dep", 1, env))
    env.set(name, r)
    return r


def _form_dvfs(st, env):
    _, name, opts = st
    r = T4.h05_dvfs(vdd=float(_opt_num(opts, "vdd", 1.0, env)),
                    vth=float(_opt_num(opts, "vth", 0.3, env)),
                    alpha=float(_opt_num(opts, "alpha", 1.3, env)),
                    cap=float(_opt_num(opts, "cap", 0.02, env)),
                    leak=float(_opt_num(opts, "leak", 1.0, env)))
    env.set(name, r)
    return r


def _form_sparsity(st, env):
    _, name, opts = st
    r = T4.h06_sparsity(n=_opt_int(opts, "n", 512, env),
                        density=float(_opt_num(opts, "density", 0.25, env)),
                        overhead=float(_opt_num(opts, "overhead", 1.6, env)))
    env.set(name, r)
    return r


# --------------------------------------------------------------------------- #
# 第五輪：六個新形式（treespec / hwpower / evotree / mergetree / dynspec / cospec）
# --------------------------------------------------------------------------- #


def _word(opts, key, default):
    """讀取「字面單詞」選項（不查環境，避免與內建函式同名衝突）。"""
    v = opts.get(key)
    if v is None or v[0] != "word":
        return default
    return str(v[1])


def _build_tree(kind: str, n: int, edges=None):
    """由 `tree=path|star|y|chain` 或顯式 `edges=[[..]]` 建樹。"""
    from . import logic5 as L5
    if edges:
        return L5.make_tree(max(int(v) in (0,) for v in []) + 0 or
                            (max(max(e) for e in edges) + 1), [tuple(e) for e in edges])
    if kind == "path":
        return L5.path_tree(n)
    if kind == "star":
        return L5.star_tree(n)
    if kind == "y":
        return L5.make_tree(n, [(0, 1), (0, 2), (0, 3)] +
                            [(i, i + 1) for i in range(3, n)])
    return L5.path_tree(n)


def _form_treespec(st, env):
    """`treespec NAME mode=subtree|modal|cospec tree=path nodes=N quant=...`"""
    from . import logic5 as L5
    from . import topics5 as T5
    _, name, opts = st
    mode = _word(opts, "mode", "subtree")
    kind = _word(opts, "tree", "path")
    nodes = _opt_int(opts, "nodes", 6, env)
    edges = _opt_nums(opts, "edges", None, env)
    tree = _build_tree(kind, nodes, edges)
    if mode == "modal":
        attr = _word(opts, "attr", "rho")
        value = float(_opt_num(opts, "value", 1.0, env))
        formula = ("mu", "X", ("or", [("pred", attr, "le", value),
                                      ("dia", "c", ("var", "X"))]))
        sat = L5.modal_eval_tree(tree, formula)
        r = {"kind": "treespec", "mode": "modal", "n": tree["n"],
             "satisfied": sorted(sat), "n_satisfied": len(sat),
             "attr": attr, "value": value}
    elif mode == "cospec":
        kind2 = _word(opts, "tree2", "star")
        tree2 = _build_tree(kind2, nodes if kind2 != "y" else nodes)
        r = {"kind": "treespec", "mode": "cospec", "n": tree["n"],
             "cospectral": L5.is_cospectral(tree, tree2),
             "isomorphic": L5.is_isomorphic(tree, tree2),
             "charpoly": [str(x) for x in L5.charpoly_exact(L5.adjacency_matrix(tree))],
             "charpoly2": [str(x) for x in L5.charpoly_exact(L5.adjacency_matrix(tree2))]}
    else:
        quant = _word(opts, "quant", "forall")
        attr = _word(opts, "attr", "rho")
        op = _word(opts, "op", "le")
        value = float(_opt_num(opts, "value", 2.0, env))
        minsize = _opt_int(opts, "minsize", 2, env)
        r = L5.subtree_quant(tree, quant, attr, op, value, minsize=minsize)
        r["kind"] = "treespec"
        r["mode"] = "subtree"
        r["n"] = tree["n"]
        r["tree"] = kind
    env.set(name, r)
    return r


def _form_hwpower(st, env):
    """`hwpower NAME n=N arity=A cx=C payload=B header=H`"""
    from . import topics5 as T5
    _, name, opts = st
    r = T5.h7_powertree(n=_opt_int(opts, "n", 1 << 20, env),
                        arity_max=_opt_int(opts, "arity", 16, env),
                        c_x=float(_opt_num(opts, "cx", 3.0, env)),
                        payload=_opt_int(opts, "payload", 8, env),
                        c_hdr=float(_opt_num(opts, "header", 25.0, env)))
    env.set(name, r)
    return r


def _form_evotree(st, env):
    """`evotree NAME mode=evolution|genes|family steps=N dt=D d=D`"""
    from . import topics5 as T5
    _, name, opts = st
    mode = _word(opts, "mode", "evolution")
    if mode == "genes":
        r = T5.t11_genefactors(p=float(_opt_num(opts, "p", 1 / 3, env)),
                               d=_opt_num(opts, "d", 0, env),
                               threshold=_opt_int(opts, "threshold", 1, env))
    elif mode == "family":
        r = T5.t12_family_generations(gens=_opt_int(opts, "gens", 12, env))
    else:
        r = T5.t01_evolution(steps=_opt_int(opts, "steps", 400, env),
                             dt=float(_opt_num(opts, "dt", 0.01, env)))
    env.set(name, r)
    return r


def _form_mergetree(st, env):
    """`mergetree NAME mode=joint|frag ...`"""
    from . import topics5 as T5
    _, name, opts = st
    mode = _word(opts, "mode", "joint")
    if mode == "frag":
        peaks = _opt_nums(opts, "peaks", [136, 118, 100, 90, 72, 44, 28], env)
        r = T5.t07_fragtree(precursor=_opt_int(opts, "precursor", 136, env),
                            peaks=tuple(int(x) for x in peaks))
    else:
        r = T5.t02_jointree()
    env.set(name, r)
    return r


def _form_dynspec(st, env):
    """`dynspec NAME mode=dynamic|molecular|cluster|graph ...`"""
    from . import topics5 as T5
    _, name, opts = st
    mode = _word(opts, "mode", "dynamic")
    if mode == "molecular":
        r = T5.t05_molecular(n=_opt_int(opts, "n", 6, env))
    elif mode == "cluster":
        r = T5.t08_spectral_cluster(n_clique=_opt_int(opts, "clique", 5, env))
    elif mode == "tensor":
        r = T5.t06_tensor(cut=_opt_int(opts, "cut", 1, env))
    elif mode == "hyper":
        r = T5.t03_hyper()
    elif mode == "graph":
        lens = _opt_nums(opts, "lengths", [1.0, 2.0, 1.5], env)
        r = T5.t04_quantum_graph(tuple(float(x) for x in lens),
                                 kmax=float(_opt_num(opts, "kmax", 20.0, env)))
    else:
        r = T5.t09_dynamic_spectrum(n=_opt_int(opts, "n", 7, env))
    env.set(name, r)
    return r


def _form_cospec(st, env):
    """`cospec NAME mode=search|pair nmax=N graft=G`"""
    from . import logic5 as L5
    from . import topics5 as T5
    _, name, opts = st
    mode = _word(opts, "mode", "search")
    if mode == "pair":
        kind = _word(opts, "tree", "path")
        kind2 = _word(opts, "tree2", "star")
        nodes = _opt_int(opts, "nodes", 6, env)
        t1 = _build_tree(kind, nodes)
        t2 = _build_tree(kind2, nodes)
        r = {"kind": "cospec", "mode": "pair",
             "cospectral": L5.is_cospectral(t1, t2),
             "isomorphic": L5.is_isomorphic(t1, t2),
             "charpoly": [str(x) for x in L5.charpoly_exact(L5.adjacency_matrix(t1))],
             "charpoly2": [str(x) for x in L5.charpoly_exact(L5.adjacency_matrix(t2))]}
    else:
        r = T5.t10_cospectral(nmax=_opt_int(opts, "nmax", 10, env),
                              graft=_opt_int(opts, "graft", 1, env))
    env.set(name, r)
    return r


FORMS5_HANDLERS = {
    "treespec": _form_treespec, "hwpower": _form_hwpower, "evotree": _form_evotree,
    "mergetree": _form_mergetree, "dynspec": _form_dynspec, "cospec": _form_cospec,
}


# --------------------------------------------------------------------------- #
# 第六輪：六個新形式（nf / lever / metaop / metaindex / slaving / coverage）
# --------------------------------------------------------------------------- #

def _nf_of(topic: str):
    """取得（並快取）某一規範形式記錄。"""
    from . import topics6 as T6
    return T6.all_nfs()[topic]


def _form_nf(st, env):
    """`nf NAME topic=T1 mode=build|hash|equal|dedupe|decide case=poly_expand`"""
    from . import logic6 as L6
    from . import topics6 as T6
    _, name, opts = st
    mode = _word(opts, "mode", "build")
    topic = _word(opts, "topic", "T1")
    if mode == "decide":
        case = _word(opts, "case", "poly_expand")
        r = L6.decide_case(case)
        r["case"] = case
    elif mode == "dedupe":
        leg = T6.canon_legacy()
        r = {"kind": "nf", "mode": "dedupe", "numbers": leg["n_numbers"],
             "distinct": leg["n_distinct"], "aliases": leg["aliases"],
             "alias_groups": leg["alias_groups"], "hashes": leg["hashes"]}
    elif mode == "hash":
        nf = _nf_of(topic)
        r = {"kind": "nf", "mode": "hash", "topic": topic, "hash": nf["nf_hash"]}
    elif mode == "equal":
        other = _word(opts, "other", topic)
        a, b = _nf_of(topic), _nf_of(other)
        r = {"kind": "nf", "mode": "equal", "equal": L6.nf_equal(a, b),
             "hash_equal": a["nf_hash"] == b["nf_hash"], "a": topic, "b": other}
    else:
        nf = _nf_of(topic)
        r = {"kind": "nf", "mode": "build", "topic": topic, "nf": nf,
             "hash": nf["nf_hash"], "decide": nf["decide"],
             "stmt": nf["stmt"], "cert": nf["cert"]}
    env.set(name, r)
    return r


def _form_lever(st, env):
    """`lever NAME mode=lever|species|prufer|otter phi=exp order=9 n=6`"""
    from . import categorify6 as CG
    from . import logic6 as L6
    _, name, opts = st
    mode = _word(opts, "mode", "lever")
    if mode == "species":
        r = CG.exponential_formula_check(_opt_int(opts, "order", 8, env))
        r["kind"] = "lever"
        r["mode"] = "species"
    elif mode == "prufer":
        r = L6.cayley_bijection_check(_opt_int(opts, "n", 6, env))
        r["kind"] = "lever"
        r["mode"] = "prufer"
    elif mode == "otter":
        r = L6.otter_check(_opt_int(opts, "order", 12, env))
        r["kind"] = "lever"
        r["mode"] = "otter"
    elif mode == "inverse":
        phi_name = _word(opts, "phi", "exp")
        n = _opt_int(opts, "order", 9, env)
        r = {"kind": "lever", "mode": "inverse", "phi": phi_name,
             "psi": [str(c) for c in CG.inverse_species(CG.LEVER_PHIS[phi_name](n), n)]}
    else:
        phi_name = _word(opts, "phi", "exp")
        r = CG.lever_check(phi_name, _opt_int(opts, "order", 9, env))
        r["kind"] = "lever"
    env.set(name, r)
    return r


def _form_metaop(st, env):
    """`metaop NAME mode=operator|isomorphism|group|functor|jet`"""
    from . import topics6 as T6
    _, name, opts = st
    mode = _word(opts, "mode", "operator")
    if mode == "isomorphism":
        r = T6.t05_hamgeom()
    elif mode == "group":
        r = T6.t09_opgroup()
    elif mode == "functor":
        r = T6.t14_functor()
    elif mode == "jet":
        r = T6.t12_lattice(_opt_int(opts, "depth", 5, env),
                           _opt_int(opts, "order", 6, env))
    else:
        r = T6.t01_metaop()
    env.set(name, r)
    return r


def _form_metaindex(st, env):
    """`metaindex NAME mode=bridge|compress|projection bits=6 k=5 n=48 blocks=4`"""
    from . import topics6 as T6
    _, name, opts = st
    mode = _word(opts, "mode", "bridge")
    if mode == "compress":
        r = T6.t11_mem4x(_opt_int(opts, "n", 48, env), _opt_int(opts, "blocks", 4, env))
    elif mode == "projection":
        r = T6.t13_invariant()
    else:
        r = T6.t02_metaindex(_opt_int(opts, "bits", 6, env), _opt_int(opts, "k", 5, env))
    env.set(name, r)
    return r


def _form_slaving(st, env):
    """`slaving NAME mode=slaving|pulse|distill`"""
    from . import topics6 as T6
    _, name, opts = st
    mode = _word(opts, "mode", "slaving")
    if mode == "pulse":
        r = T6.t08_pulse(_opt_int(opts, "n", 512, env),
                         _opt_num(opts, "length", 40.0, env),
                         _opt_num(opts, "amp", 1.0, env),
                         _opt_num(opts, "g", -1.0, env),
                         _opt_num(opts, "dt", 0.01, env),
                         _opt_int(opts, "steps", 200, env))
    elif mode == "distill":
        r = T6.t10_distill()
    else:
        r = T6.t03_slaving()
    env.set(name, r)
    return r


def _form_coverage(st, env):
    """`coverage NAME mode=env|program|learn d=2 eps=25 p=11`"""
    from . import topics6 as T6
    _, name, opts = st
    mode = _word(opts, "mode", "env")
    if mode == "program":
        r = T6.t06_rulelearn(_opt_int(opts, "p", 11, env))
    elif mode == "learn":
        r = T6.t07_causnf()
    else:
        d = _opt_int(opts, "d", 2, env)
        eps = _opt_int(opts, "eps", 25, env) / 100.0
        r = T6.t04_coverage(d, eps)
    env.set(name, r)
    return r


# --------------------------------------------------------------------------- #
# 第七輪：兩個新形式（theorem / algo）——把「定理 ↔ 演算法」的往復做成語言構件
# --------------------------------------------------------------------------- #

CHAINS7 = {
    "A": [
        "現象：奴役誤差 × γ → 1/2（第六輪 t03）",
        "定理 A1：e = 2λ²v(1−v)/γ + O(γ⁻²)，上確界 λ²/(2γ) @ x = √(λγ/2)",
        "演算法 A1：由律直接預測誤差剖面與上確界（免積分）",
        "定理 A2（演化）：約化場 ẋ = (λx − x³/γ)/(1 − 2x²/γ²)；不動點不變",
        "演算法 A2：以修正後的一維場替代二維（追蹤誤差降 ~γ 倍）",
    ],
    "B": [
        "現象：檢索 recall 隨橋接失真下降（第六輪 t02）",
        "定理 B1：g_k > 2ε ⇒ top-k 不變；故 R̂ = P(g_k > 2ε) ≤ R（單側）",
        "演算法 B1：以間隙分布算出可計算的 recall 下界",
        "定理 B2（演化）：ε(S) = Σ_{j∉S}Δ_j 可加 ⇒ 最優座標集 = 全距最大的 s 個",
        "演算法 B2：封閉解直接給出最小索引維度（免搜尋）；保證區為上區間",
    ],
    "C": [
        "現象：係數槓桿兩條演算法結果一致（第六輪 t15）",
        "定理 C1：L_φ: f ↦ f∘Y 是 Q-代數同構；M 單位下三角、det = 1、Horner O(n²)",
        "演算法 C1：Horner 求 f(Y) + 三角性／環同態檢驗",
        "定理 C2（演化）：C_Y = I + N（N 冪零）⇒ C_Y⁻¹ = Σ_{k<n}(−N)^k（有限等比級數）",
        "演算法 C2：以有限和算逆物種 ψ，與 t/φ(t)、遞推反演三軌比對",
    ],
}


def _form_theorem(st, env):
    """`theorem NAME id=A1 mode=stmt|cert|chain|sweep chain=A`（定理側）"""
    from . import theorems7 as TH
    _, name, opts = st
    mode = _word(opts, "mode", "stmt")
    if mode == "sweep":
        res = TH.all_theorems()
        ok = _theorem_flags(res)
        r = {"kind": "theorem", "mode": "sweep", "ids": sorted(res),
             "flags": ok, "all_hold": all(ok.values())}
    elif mode == "chain":
        chain = _word(opts, "chain", "A").upper()
        steps = CHAINS7[chain]
        r = {"kind": "theorem", "mode": "chain", "chain": chain,
             "steps": steps, "n_steps": len(steps),
             "n_theorems": sum(1 for s in steps if s.startswith("定理")),
             "n_algorithms": sum(1 for s in steps if s.startswith("演算法"))}
    elif mode == "cert":
        tid = _word(opts, "id", "A1").upper()
        res = TH.THEOREM_FNS[tid]()
        r = {"kind": "theorem", "mode": "cert", "id": tid, "cert": res,
             "nf_hash": TH.all_nfs()[tid]["nf_hash"]}
    else:
        tid = _word(opts, "id", "A1").upper()
        nf = TH.all_nfs()[tid]
        r = {"kind": "theorem", "mode": "stmt", "id": tid,
             "stmt": nf["stmt"], "title": nf["title"], "algo": nf["algo"],
             "decide": nf["decide"], "hash": nf["nf_hash"]}
    env.set(name, r)
    return r


def _form_algo(st, env):
    """`algo NAME id=A1 mode=apply`（演算法側：把定理用成可執行的建構／預測）"""
    from . import theorems7 as TH
    _, name, opts = st
    tid = _word(opts, "id", "A1").upper()
    res = TH.THEOREM_FNS[tid]()
    r = {"kind": "algo", "id": tid, "algo": TH._ALGOS[tid]}
    if tid == "A1":
        rows = res["rows"]
        r.update({"sup_times_gamma": [x["e_max_times_gamma"] for x in rows],
                  "located_at": [x["x_at_max"] for x in rows],
                  "theory_location": [x["x_theory"] for x in rows],
                  "sup_matches": res["sup_matches"],
                  "location_matches": res["location_matches"],
                  "residual_order_2": res["residual_order_2"]})
    elif tid == "A2":
        rows = res["rows"]
        r.update({"improvement": [x["improvement_factor"] for x in rows],
                  "fixed_point_unbiased": res["fixed_point_unbiased"],
                  "improves": res["improves"],
                  "x_end": [x["x_end_full"] for x in rows]})
    elif tid == "B1":
        r.update({"epsilon": res["epsilon"], "recall": res["recall_measured"],
                  "recall_lower_bound": res["recall_lower_bound"],
                  "sound": res["sound"], "gap_min": res["gap_min"],
                  "drop_critical_recall": res["drop_critical_recall"]})
    elif tid == "B2":
        r.update({"closed_form_always": res["closed_form_always"],
                  "certified_is_upper_interval": res["certified_is_upper_interval"],
                  "certified_implies_recall_1": res["certified_implies_recall_1"],
                  "min_s_for_full_recall": res["min_s_for_full_recall"],
                  "curve": res["curve"]})
    elif tid == "C1":
        r.update({"unipotent": res["unipotent"], "det_is_one": res["det_is_one"],
                  "ring_homomorphism": res["ring_homomorphism"],
                  "horner_eq_lever": res["horner_eq_lever"],
                  "expY_first_terms": res["expY_first_terms"]})
    elif tid == "C2":
        r.update({"nilpotency_index": res["nilpotency_index"],
                  "geometric_series_inverts": res["geometric_series_inverts"],
                  "three_agree": res["three_agree"],
                  "psi_terms": res["psi_from_matrix"]})
    env.set(name, r)
    return r


def _theorem_flags(res: dict) -> dict:
    """每條定理的「是否成立」旗標（供 sweep 與 DSL claim 使用）。"""
    out = {}
    for tid, r in res.items():
        if tid == "A1":
            out[tid] = bool(r["sup_matches"] and r["location_matches"] and r["residual_order_2"])
        elif tid == "A2":
            out[tid] = bool(r["improves"] and r["fixed_point_unbiased"])
        elif tid == "B1":
            out[tid] = bool(r["sound"])
        elif tid == "B2":
            out[tid] = bool(r["closed_form_always"] and r["certified_implies_recall_1"]
                            and r["certified_is_upper_interval"])
        elif tid == "C1":
            out[tid] = bool(r["unipotent"] and r["det_is_one"] and r["ring_homomorphism"]
                            and r["horner_eq_lever"] and r["identity_holds"])
        elif tid == "C2":
            out[tid] = bool(r["geometric_series_inverts"] and r["three_agree"]
                            and r["nilpotency_index"] <= r["order"])
        else:
            out[tid] = False
    return out


FORMS7_HANDLERS = {"theorem": _form_theorem, "algo": _form_algo}


FORMS6_HANDLERS = {
    "nf": _form_nf, "lever": _form_lever, "metaop": _form_metaop,
    "metaindex": _form_metaindex, "slaving": _form_slaving, "coverage": _form_coverage,
}


FORMS4_HANDLERS = {
    "orbitgen": _form_orbitgen, "cegar": _form_cegar, "depend": _form_depend,
    "tensor": _form_tensor, "prism": _form_prism, "spectral": _form_spectral,
    "milstein": _form_milstein, "teich": _form_teich, "mirror": _form_mirror,
    "floer": _form_floer, "cstar": _form_cstar, "dendroid": _form_dendroid,
    "pipeline": _form_pipeline, "dvfs": _form_dvfs, "sparsity": _form_sparsity,
}


def exec_stmt(st, env):
    if CTX.get("energy_on"):
        CTX["eng_steps"] = CTX.get("eng_steps", 0) + 1
    tag = st[0]
    if tag in EXPR_TAGS:
        return ev(st, env)
    if tag == "let":
        return env.set(st[1], ev(st[2], env))
    if tag == "bind":
        val = exec_stmt(st[2], env)
        env.set(st[1], val)
        return val
    if tag == "expr":
        return ev(st[1], env)
    if tag == "block":
        return exec_block(st[1], Env(env))
    if tag == "claim":
        _, name, expr, hyp = st
        val = ev(expr, env)
        h = ev(hyp, env) if hyp is not None else None
        out = {"kind": "claim", "name": name, "holds": bool(val) and (h is None or bool(h)),
               "value": val, "given": h}
        env.set(name, out)
        return out
    if tag == "forall":
        _, var, coll, body = st
        items = list(ev(coll, env))
        witness = None
        n_true = 0
        for item in items:
            e = Env(env)
            e.set(var, item)
            ok = bool(exec_block(body, e))
            if ok:
                n_true += 1
            elif witness is None:
                witness = item
        out = {"kind": "forall", "holds": n_true == len(items), "n": len(items),
               "witness": witness, "n_true": n_true}
        return out
    if tag == "lfp":
        _, fexpr, x0e, epse, maxe = st
        f = ev(fexpr, env)
        x = ev(x0e, env)
        eps = float(ev(epse, env)) if epse is not None else 1e-12
        maxit = int(ev(maxe, env)) if maxe is not None else 200
        hist = [x]
        rho_hat = None
        for k in range(maxit):
            x_new = f(x)
            d_new = _dist(x_new, x)
            hist.append(x_new)
            if k > 0:
                d_old = _dist(hist[-2], hist[-3])
                if d_old > 0:
                    rho_hat = d_new / d_old
            x = x_new
            if d_new <= eps:
                break
        iters = len(hist) - 1
        d_last = _dist(hist[-1], hist[-2]) if len(hist) > 1 else 0.0
        bound = (rho_hat / (1 - rho_hat) * d_last) if (rho_hat is not None and 0 <= rho_hat < 1) else float("inf")
        return {"kind": "lfp", "x": x, "iters": iters, "contraction": rho_hat,
                "last_step": d_last, "a_posteriori_bound": bound, "orbit": hist}
    if tag == "kernel":
        _, opts, body = st
        threads = int(ev(opts["threads"], env)) if "threads" in opts else 1
        lanes = int(ev(opts["lanes"], env)) if "lanes" in opts else 4
        if "dtype" in opts:
            d = opts["dtype"]
            dtype = d[1] if d[0] == "ident" else ev(d, env)
        else:
            dtype = "f64"
        results = {}
        for sched in ("naive", "lanes"):
            CTX["schedule"], CTX["ops"], CTX["lanes"] = sched, 0, lanes
            t0 = time.perf_counter()
            val = exec_block(body, Env(env))
            dt = time.perf_counter() - t0
            results[sched] = {"value": val, "ops": CTX["ops"], "seconds": dt}
        CTX["schedule"] = "naive"
        pj = PJ_FP32_FMA if str(dtype).lower() in ("f32", "float32") else PJ_FP64_FMA
        bytes_moved = results["lanes"]["ops"] * 8
        energy_pj = PW.switch_energy(results["lanes"]["ops"], bytes_moved, dtype)
        out = {"kind": "kernel", "plan": {"threads": threads, "lanes": lanes, "dtype": dtype},
               "naive": results["naive"], "lanes_run": results["lanes"],
               "speedup": (results["naive"]["seconds"] / results["lanes"]["seconds"]
                           if results["lanes"]["seconds"] > 0 else float("nan")),
               "energy_estimate_nJ": energy_pj / 1000.0,
               "energy_model": f"{pj} pJ/FMA + {PJ_PER_BYTE_DRAM} pJ/byte DRAM (Horowitz 2014)",
               "agree": abs(float(results["naive"]["value"]) - float(results["lanes"]["value"])) < 1e-6
               if _is_num(results["naive"]["value"]) else True}
        return out
    if tag == "tree":
        _, name, lit = st
        return env.set(name, build_tree(lit, env))
    if tag == "walk":
        _, order, srce, var, body = st
        tree = ev(srce, env)
        return walk(tree, order, var, body, env)
    if tag == "match":
        _, e, arms = st
        val = ev(e, env)
        for pat, body in arms:
            if pat[0] == "wild":
                return ev(body, env)
            kind, fname, params = pat[0], pat[1], pat[2]
            if fname == "leaf" and val["kind"] == "leaf":
                e2 = Env(env)
                if params:
                    e2.set(params[0], val["label"])
                return ev(body, e2)
            if fname == "branch" and val["kind"] == "branch":
                e2 = Env(env)
                if params:
                    e2.set(params[0], val["kids"])
                return ev(body, e2)
        raise DendroError("no matching arm")
    if tag == "species":
        _, name, e, order = st
        rhs = _eval_species_expr(e, env, name)
        sp = Species(rhs)
        order_n = int(ev(order, env))
        obj = SpeciesView(sp, order_n)
        env.set(name, obj)
        return obj
    if tag == "orbit":
        _, var, dexpr, x0e, stepse, watche = st
        x = ev(x0e, env)
        steps = int(ev(stepse, env)) if stepse is not None else 40
        watch_f = (lambda v: ev(watche, Env(env, **{var: v}))) if watche is not None else (lambda v: abs(v))
        orbit, watch = [x], []
        for _ in range(steps):
            x = ev(dexpr, Env(env, **{var: x}))
            orbit.append(x)
            watch.append(watch_f(x))
        return {"kind": "orbit", "orbit": orbit, "watch": watch, "final": x,
                "rate": N.fit_growth_rate([float(w) for w in watch]),
                "limit": watch[-1] if watch else None, "steps": steps}
    if tag == "logic":
        return _form_logic(st, env)
    if tag == "temporal":
        return _form_temporal(st, env)
    if tag == "energy":
        return _form_energy(st, env)
    if tag == "tile":
        return _form_tile(st, env)
    if tag == "evolve":
        return _form_evolve(st, env)
    if tag == "hyper":
        return _form_hyper(st, env)
    if tag == "uncertain":
        _, re_, ae, body = st
        r = float(ev(re_, env))
        A = ev(ae, env)
        out = robust_report(A, r)
        exec_block(body, Env(env, DeltaMax=r))
        return out
    if tag == "consistent":
        _, e = st
        return consistency(ev(e, env))
    if tag in FORMS4_HANDLERS:
        return FORMS4_HANDLERS[tag](st, env)
    if tag in FORMS5_HANDLERS:
        return FORMS5_HANDLERS[tag](st, env)
    if tag in FORMS6_HANDLERS:
        return FORMS6_HANDLERS[tag](st, env)

    if tag in FORMS7_HANDLERS:
        return FORMS7_HANDLERS[tag](st, env)
    raise DendroError(f"unknown statement {tag}")


def _eval_species_expr(node, env, self_name):
    """Build a species node tree; NAME refers to the species itself."""
    tag = node[0]
    if tag == "ident":
        name = node[1]
        if name == self_name:
            return ("self",)
        if name == "X":
            return ("x",)
        val = env.lookup(name)
        if isinstance(val, Species):
            return val.node
        if isinstance(val, (int, float)):
            return ("num", Fraction(v))
        raise DendroError(f"{name} is not a species")
    if tag == "num":
        return ("num", Fraction(node[1]))
    if tag == "bin" and node[1] in ("+", "*"):
        return ("add" if node[1] == "+" else "mul",
                _eval_species_expr(node[2], env, self_name),
                _eval_species_expr(node[3], env, self_name))
    if tag == "call" and node[1][0] == "ident":
        fname = node[1][1]
        if fname == "SEQ":
            return ("seq", _eval_species_expr(node[2][0], env, self_name))
        if fname == "SET":
            return ("set", _eval_species_expr(node[2][0], env, self_name))
    raise DendroError("unsupported species expression")


class SpeciesView:
    """A solved species: coefficients, growth rate, singularity."""

    def __init__(self, sp: Species, order: int):
        self.sp = sp
        self.order = order
        self._co = sp.solve(order)

    def __getitem__(self, k):
        return self._co[int(k)]

    @property
    def coeffs(self):
        return [str(c) for c in self._co]

    @property
    def fcoeffs(self):
        return [float(c) for c in self._co]

    @property
    def growth(self):
        """Empirical exponential growth rate of the coefficients."""
        return math.exp(N.fit_growth_rate([float(c) for c in self._co[2:]]))

    def __repr__(self):
        return f"SpeciesView({self.fcoeffs})"


def build_tree(lit, env):
    if lit[0] == "tlea":
        return leaf(ev(lit[1], env))
    kids = [build_tree(x, env) for x in lit[1]]
    return branch(kids)


def walk(tree, order, var, body, env, depth=0):
    if order == "preorder":
        e = Env(env)
        e.set(var, {"kind": tree["kind"], "label": tree["label"],
                    "kids": [], "arity": len(tree["kids"]), "depth": depth,
                    "sub": tree})
        exec_block(body, e)
    results = [walk(k, order, var, body, env, depth + 1) for k in tree["kids"]]
    e = Env(env)
    e.set(var, {"kind": tree["kind"], "label": tree["label"], "kids": results,
                "arity": len(tree["kids"]), "depth": depth, "sub": tree})
    return exec_block(body, e)


# --------------------------------------------------------------------------- #
# robust linearisation (topic 20) and consistency (topic 16)
# --------------------------------------------------------------------------- #


def robust_report(A, r: float) -> dict:
    eig = N.eigvals(A)
    rho = max(abs(z) for z in eig)
    abscissa = max(z.real for z in eig)
    is_normal = N.norm_fro(N.mat_sub(N.mat_mul(A, N.transpose(A)),
                                     N.mat_mul(N.transpose(A), A))) < 1e-9
    return {"kind": "robust", "rho": rho, "abscissa": abscissa,
            "normal": is_normal,
            "certified_bound": rho + r,
            "stability_radius": (-abscissa if abscissa < 0 else 0.0),
            "eigenvalues": [complex(z) for z in eig],
            "uncertainty_radius": r}


def consistency(net) -> dict:
    """Path-product consistency of a branching (reticulate) diagram."""
    mats = net["mats"]
    edges = net["edges"]
    root = net.get("root", 0)
    names = list(range(len(mats)))
    parents = {v: [u for (u, w) in edges if w == v] for v in names}

    from functools import lru_cache

    @lru_cache(maxsize=None)
    def products(v):
        if v == root:
            return (mats[v],)
        out = []
        for u in parents[v]:
            for P in products(u):
                out.append(N.mat_mul(mats[v], P))
        return tuple(out)

    worst = 0.0
    detail = {}
    for v in names:
        ps = products(v)
        if len(ps) > 1:
            res = 0.0
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    res = max(res, N.norm_fro(N.mat_sub(ps[i], ps[j])))
            detail[v] = {"n_paths": len(ps), "residual": res}
            worst = max(worst, res)
    return {"kind": "cert", "max_residual": worst, "consistent": worst < 1e-9,
            "n_nodes": len(names), "detail": detail}


# --------------------------------------------------------------------------- #
# builtins
# --------------------------------------------------------------------------- #


def base_env() -> Env:
    rng = random.Random(20261208)
    b: dict = {}
    b.update({
        "pi": math.pi, "e": math.e, "i": 1j, "inf": float("inf"),
        "true": True, "false": False,
        "X": Species(("x",)),
        "SEQ": lambda s: Species(("seq", _as_species(s).node)),
        "SET": lambda s: Species(("set", _as_species(s).node)),
        # math
        "abs": lambda x: abs(x) if not isinstance(x, list) else N.norm2_vec(x),
        "sqrt": lambda x: cmath.sqrt(x) if isinstance(x, complex) and x.imag else math.sqrt(x),
        "exp": lambda x: cmath.exp(x) if isinstance(x, complex) else math.exp(x),
        "log": lambda x: math.log(x),
        "sin": math.sin, "cos": math.cos, "tanh": math.tanh, "atan": math.atan,
        "real": lambda z: z.real, "imag": lambda z: z.imag, "conj": lambda z: z.conjugate(),
        "complex": lambda a, b=0.0: complex(a, b),
        "floor": math.floor, "ceil": math.ceil, "round": lambda x, k=0: round(x, int(k)),
        "max": max, "min": min, "sum": sum, "prod": lambda xs: math.prod(xs),
        "len": len, "range": lambda *a: list(range(*[int(x) for x in a])),
        "cat": lambda a, b: list(a) + list(b),
        "map": lambda f, xs: [f(x) for x in xs],
        "filter": lambda f, xs: [x for x in xs if f(x)],
        "reduce": lambda f, xs, init=None: _reduce(f, xs, init),
        "zip": lambda a, b: list(zip(a, b)),
        "sort": lambda xs: sorted(xs), "rev": lambda xs: list(reversed(xs)),
        "head": lambda xs: xs[0], "last": lambda xs: xs[-1],
        "take": lambda n, xs: list(xs)[: int(n)],
        "mean": lambda xs: sum(xs) / len(xs),
        "linspace": lambda a, b, n: [a + (b - a) * k / (n - 1) for k in range(int(n))],
        "fit_rate": lambda xs: N.fit_growth_rate([float(x) for x in xs]),
        "str": lambda x: str(x), "float": float, "int": int,
        "print": lambda *a: _show(*a), "show": lambda *a: _show(*a),
        "sample": lambda k: [rng.random() for _ in range(int(k))],
        # linear algebra
        "mm": _matmul, "mv": lambda A, v: N.matvec(A, v),
        "add": _add, "sub": lambda A, B: _add(A, [_neg(x) for x in B]),
        "scale": lambda A, s: _mul(A, s),
        "T": N.transpose, "transpose": N.transpose, "eye": lambda n: N.eye(int(n)),
        "zeros": lambda n: N.zeros(int(n)),
        "diag": lambda xs: [[xs[i] if i == j else 0.0 for j in range(len(xs))]
                            for i in range(len(xs))],
        "trace": N.trace, "det2": exact_det,
        "normfro": N.norm_fro, "norminf": N.norm_inf, "norm1": N.norm_1,
        "specnorm": N.spectral_norm, "norm2": lambda v: N.norm2_vec(v),
        "charpoly": lambda A: [complex(c) for c in N.charpoly(A)],
        "eig": lambda A: N.eigvals(A),
        "rho": N.spectral_radius,
        "abscissa": lambda A: max(z.real for z in N.eigvals(A)),
        "jacobi": lambda A: sorted(N.jacobi_eigen(A)[0], reverse=True),
        "companion": lambda cs: N.companion([float(c) for c in cs]),
        "matpow": lambda A, k: _pow(A, k),
        "randmat": lambda n, s: N.random_mat(int(n), int(n), float(s), rng),
        "blocktri": lambda blocks, coup: N.block_lower_triangular(
            blocks, [tuple(x) for x in coup]),
        "normdiff": lambda A, B: N.norm_fro(N.mat_sub(A, B)),
        "rank1": lambda u: [[u[i] * u[j] for j in range(len(u))] for i in range(len(u))],
        "unit": lambda v: [x / N.norm2_vec(v) for x in v],
        # dot / matmul with schedule (used inside `kernel`)
        "dot": _dot, "matmul": _matmul,
        # trees
        "leaf": leaf, "branch": branch, "size": tree_size, "depth": tree_depth,
        "leaves": tree_leaves, "render": tree_render,
        "pathprod": _pathprod, "netsum": _netsum,
        # pedigree / linear algebra extras used by the topic programs
        "comb": lambda n, k: math.comb(int(n), int(k)),
        "join": lambda a, b: max(a, b),
        "tabular": _tabular, "parentM": _parentM, "mendel": _mendel,
        "nnz": lambda A: sum(1 for row in A for x in row if abs(x) > 1e-12),
        "symm": lambda A: N.norm_fro(N.mat_sub(A, N.transpose(A))) < 1e-12,
        "kappa": _kappa, "dist_inst": _dist_inst, "absc": lambda A: max(z.real for z in N.eigvals(A)),
        "arborescences": _arborescences,
        "net": lambda n, edges, mats: {"kind": "net", "n": int(n),
                                       "edges": [list(e) for e in edges],
                                       "mats": [[list(r) for r in m] for m in mats], "root": 0},
        "inv": N.inv, "cond": _cond,
        # statistics
        "sd": lambda xs: _sd(xs), "var": lambda xs: _sd(xs) ** 2,
        # 第三輪：超圖 / 動態結構 / 功效能 / 演化
        "spec": lambda A: DG.spectrum(A),
        "lap": lambda n, edges: DG.clique_laplacian(int(n), edges),
        "nlap": lambda n, edges: DG.normalized_laplacian(int(n), edges),
        "incid": lambda n, edges: DG.incidence(int(n), edges),
        "hyptree": lambda n, edges: DG.is_hypertree(int(n), edges),
        "comps": lambda n, edges: DG.components(int(n), edges),
        "cheeger": lambda n, edges: DG.cheeger_bounds(int(n), edges)["cheeger"],
        "lambda2": lambda n, edges: DG.cheeger_bounds(int(n), edges)["lambda2"],
        "entropy": _entropy_builtin,
        "secant_res": lambda A, s, y: N.norm2_vec(
            [sum(A[i][j] * s[j] for j in range(len(s))) - y[i] for i in range(len(y))]),
        "newton": lambda F, x0, mode, steps: DS.iterate_linearised(
            F, x0, mode=str(mode), steps=int(steps)),
        "merges": lambda n: DG.count_binary_increments(int(n)),
        "segheight": lambda n: DS.seg_tree_height(int(n)),
        "qnodes": lambda n: DS.max_seg_query_nodes(int(n))["max_nodes"],
        "ucb": lambda q, ni, nt, c: DS.ucb1(float(q), int(ni), int(nt), float(c)),
        "regret": lambda means, budget, seed: DS.bandit_run(
            [float(m) for m in means], int(budget), seed=int(seed)),
        "price": lambda w, z, zc: DS.price_equation(
            [float(x) for x in w], [float(x) for x in z], [float(x) for x in zc]),
        "landauer": lambda bits: PW.landauer_joules(float(bits)),
        "dvfs": lambda: PW.dvfs_optimum(),
        "opsj": lambda ops, e: PW.ops_per_joule(float(ops), float(e)),
        "cache": lambda n, block, model, c: PW.cache_model(
            int(n), int(block), str(model), cache_bytes=float(c)),
        "wf": lambda pop: DS.wf_transition(int(pop)),
        "gap": lambda T: DS.spectral_gap(T)["gap"],
        "chainvar": lambda T, t: DS.chain_moments(T, [0.0] * (len(T) // 2) + [1.0] +
                                                   [0.0] * (len(T) - len(T) // 2 - 1),
                                                   int(t))["var"][-1],
        "cross": lambda a, b, seed: DG.crossover(a, b, random.Random(int(seed)))[0],
        "mutate": lambda a, seed, rate: DG.mutate_subtree(
            a, random.Random(int(seed)), float(rate))[0],
        "randtree": lambda n, seed: DG.rand_tree(int(n), random.Random(int(seed))),
        "canon": lambda t: DG.canonical(t),
        "pathlen": lambda t: len(DG.paths(t)),
    })
    return Env(None, **b)



# --------------------------------------------------------------------------- #
# 第三輪形式：logic / temporal / energy / tile / evolve / hyper
# --------------------------------------------------------------------------- #

def _count_elems(obj, depth: int = 0) -> int:
    """估算運算觸及的純量個數（用於 energy 的抽象機器計數）。"""
    if depth > 4:
        return 1
    if isinstance(obj, (int, float, complex)):
        return 1
    if isinstance(obj, (list, tuple)):
        return sum(_count_elems(x, depth + 1) for x in obj)
    return 1


def _call_of(expr, env, what: str):
    f = ev(expr, env)
    if not callable(f):
        raise DendroError(f"{what} 需要一個函式（例如 \\s -> ...）")
    return f


def _form_logic(st, env):
    _, name, quant, rels, size_e, base, formula = st
    size = int(ev(size_e, env))
    if size > 5:
        raise DendroError("logic 形式的論域大小上限為 5（窮舉代價 2^(n^k)）")
    out = DS.hol_query(quant, rels, size, base, formula)
    out["name"] = name
    env.set(name, out)
    return out


def _form_temporal(st, env):
    _, name, op, steps_e, x0_e, step_e, p_e, q_e = st
    steps = int(ev(steps_e, env))
    if x0_e is None or step_e is None:
        raise DendroError("temporal 需要 `from X0 by STEP`")
    x0 = ev(x0_e, env)
    step = _call_of(step_e, env, "temporal 的 STEP")
    if op == "until":
        if q_e is None:
            raise DendroError("until 需要 `check until P then Q`")
        preds = (_call_of(p_e, env, "until 的 P"), _call_of(q_e, env, "until 的 Q"))
    else:
        preds = _call_of(p_e, env, "temporal 的謂詞")
    out = DS.ltl_check(op, preds, x0, step, steps)
    out["kind"] = "temporal"
    out["name"] = name
    out["op"] = op
    env.set(name, out)
    return out


def _form_energy(st, env):
    _, name, opts, body = st
    cap = float(ev(opts["cap"], env)) if "cap" in opts else float("inf")
    freq = float(ev(opts["freq"], env)) if "freq" in opts else 2.5e9
    volt = float(ev(opts["volt"], env)) if "volt" in opts else 0.8
    alpha = float(ev(opts["alpha"], env)) if "alpha" in opts else 0.1
    leak = float(ev(opts["leak"], env)) if "leak" in opts else 50.0
    cap_ff = float(ev(opts["cap_ff"], env)) if "cap_ff" in opts else 1.0
    prev = dict(CTX)
    CTX.update({"energy_on": True, "eng_calls": 0, "eng_elems": 0, "ops": 0})
    try:
        val = exec_block(body, Env(env))
        calls, elems, ops = CTX["eng_calls"], CTX["eng_elems"], CTX["ops"]
    finally:
        CTX.clear()
        CTX.update(prev)
    ops = ops + 4 * calls + elems
    bytes_moved = 8 * elems
    cm = PW.cmos_energy(ops, cycles=ops, cap_ff=cap_ff, vdd=volt, freq_hz=freq,
                        alpha=alpha, i_leak_ua=leak)
    e = cm["energy_j"]
    lw = PW.landauer_joules(bytes_moved * 8)
    out = {"kind": "energy", "name": name, "value": val, "ops": ops, "calls": calls,
           "bytes": bytes_moved, "energy_j": e, "e_dyn_j": cm["e_dyn_j"],
           "e_static_j": cm["e_static_j"], "seconds": cm["seconds"],
           "power_w": cm["power_w"], "ops_per_joule": PW.ops_per_joule(ops, e),
           "landauer_j": lw, "eta": PW.landauer_efficiency(e, bytes_moved * 8),
           "cap_j": cap, "cap_ok": e <= cap, "vdd": volt, "freq_hz": freq}
    env.set(name, out)
    return out


def _form_tile(st, env):
    _, name, opts, body = st
    n = int(ev(opts["n"], env)) if "n" in opts else 64
    block = int(ev(opts["block"], env)) if "block" in opts else 16
    cache = float(ev(opts["cache"], env)) if "cache" in opts else 32768.0
    elem = float(ev(opts["elem"], env)) if "elem" in opts else 8.0
    model = opts.get("model", ("word", "matmul"))
    model = model[1] if isinstance(model, tuple) else str(ev(model, env))
    m = PW.cache_model(n, block, model, elem=elem, cache_bytes=cache)
    m.update({"kind": "tile", "name": name,
              "best_block": PW.best_block(n, cache, elem, model)["block"] if n <= 4096 else block})
    if body:
        exec_block(body, env)
    env.set(name, m)
    return m


def _form_evolve(st, env):
    _, name, opts, fields = st
    pop = int(ev(opts["pop"], env)) if "pop" in opts else 20
    gens = int(ev(opts["gens"], env)) if "gens" in opts else 10
    seed = int(ev(opts["seed"], env)) if "seed" in opts else 0
    rate = float(ev(opts["rate"], env)) if "rate" in opts else 0.3
    elite = int(ev(opts["elite"], env)) if "elite" in opts else 1
    init = int(ev(opts["init"], env)) if "init" in opts else 7
    sel = opts.get("select", ("word", "tournament"))[1]
    mut = opts.get("mutate", ("word", "subtree"))[1]
    cro = opts.get("cross", ("word", "subtree"))[1]
    if "fitness" not in fields:
        raise DendroError("evolve 需要 `fitness = \\t -> ...`")
    fit = _call_of(fields["fitness"], env, "evolve 的 fitness")
    if "init" in fields:
        init = int(ev(fields["init"], env))
    out = DG.evolve(pop, gens, fit, seed=seed, selector=sel, mutator=mut,
                    crossover_kind=cro, rate=rate, elite=elite, init_size=init)
    out["name"] = name
    env.set(name, out)
    return out


def _form_hyper(st, env):
    _, name, opts, body = st
    n = int(ev(opts["nodes"], env)) if "nodes" in opts else 4
    edges = [[int(v) for v in e] for e in ev(opts["edges"], env)] if "edges" in opts else []
    order = int(ev(opts["order"], env)) if "order" in opts else 2
    ranks = sorted({len(e) for e in edges})
    L = DG.clique_laplacian(n, edges)
    Ln = DG.normalized_laplacian(n, edges)
    out = {"kind": "hyper", "name": name, "n": n, "edges": edges, "order": order,
           "ranks": ranks, "H": DG.incidence(n, edges), "L": L, "Ln": Ln,
           "spectrum": DG.spectrum(L), "spectrum_norm": DG.spectrum(Ln),
           "components": DG.components(n, edges),
           "zero_eigenvalues": sum(1 for v in DG.spectrum(L) if abs(v) < 1e-9),
           "cheeger": DG.cheeger_bounds(n, edges),
           "is_hypertree": DG.is_hypertree(n, edges),
           "lambda2": DG.spectrum(Ln)[-2] if n > 1 else 0.0}
    env.set(name, out)
    exec_block(body, env)      # 在同一個作用域執行，區塊內可輸出 out_* 給外層
    return out


def _entropy_builtin(xs):
    """多樣性熵：全為非負數時視為權重（−Σ p ln p），否則視為標籤（頻率熵）。"""
    xs = list(xs)
    if xs and all(isinstance(x, (int, float)) and x >= 0 for x in xs) and sum(xs) > 0:
        return N.entropy([float(x) for x in xs])
    return DG.entropy_of(xs)


def _show(*a):
    print(*[f"{x:.10g}" if isinstance(x, float) else x for x in a])
    return a[0] if len(a) == 1 else list(a)


def _reduce(f, xs, init=None):
    xs = list(xs)
    if init is None:
        acc = xs[0]
        xs = xs[1:]
    else:
        acc = init
    for x in xs:
        acc = f(acc, x)
    return acc


def _arborescences(r):
    from pedigree_algebra.recomb_network import make_network, arborescence_count
    n, edges, _labels = make_network(int(r))
    return arborescence_count(n, edges, 0)


def _tabular(parents):
    from pedigree_algebra.pedigree import tabular
    ped = [(None if p[0] < 0 else int(p[0]), None if p[1] < 0 else int(p[1]))
           for p in parents]
    return [[float(x) for x in row] for row in tabular(ped)]


def _parentM(parents):
    from pedigree_algebra.pedigree import parent_matrix
    ped = [(None if p[0] < 0 else int(p[0]), None if p[1] < 0 else int(p[1]))
           for p in parents]
    return [[float(x) for x in row] for row in parent_matrix(ped)]


def _mendel(parents, A):
    out = []
    for i, p in enumerate(parents):
        ss = A[p[0]][p[0]] if p[0] >= 0 else 0.0
        dd = A[p[1]][p[1]] if p[1] >= 0 else 0.0
        out.append(1.0 - (ss + dd) / 4.0)
    return out


def _kappa(A, lam):
    return N.kappa_eig(A, complex(lam))


def _dist_inst(A):
    return N.dist_to_instability(A)


def _cond(A):
    return N.norm_fro(A) * N.norm_fro(N.inv(A))


def _sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _pathprod(tree):
    """Product of node matrices along every root-leaf path (labels are matrices)."""
    out = []

    def rec(node, acc):
        acc2 = N.mat_mul(node["label"], acc) if node["label"] is not None else acc
        if not node["kids"]:
            out.append(acc2)
            return
        for k in node["kids"]:
            rec(k, acc2)
    rec(tree, N.eye(len(tree["label"])))
    return out


def _netsum(tree):
    """Sum of the node operators over the whole tree (aggregate branching operator)."""
    total = None
    stack = [tree]
    while stack:
        nd = stack.pop()
        if nd["label"] is not None:
            total = nd["label"] if total is None else N.mat_add(total, nd["label"])
        stack.extend(nd["kids"])
    return total
