"""Topics 16-25: the mathematics, computed (python track).

Every function returns a dict of computed values that the DSL programs in
`dendro/programs/` reproduce, and that `tests/test_dsl.py` asserts.
"""
from __future__ import annotations

import cmath
import json
import math
import random
from fractions import Fraction

from . import num as N
from pedigree_algebra import branching as BR
from pedigree_algebra import coalescent as CO
from pedigree_algebra import pedigree as PE
from pedigree_algebra import recomb_network as RN
from pedigree_algebra import species as SP

SEED = 20261221


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def rand_tree(n_nodes: int, rng: random.Random) -> dict:
    """Random ordered tree with n_nodes nodes (leaf/branch dicts)."""
    nodes = [{"kind": "leaf", "label": rng.random(), "kids": []}]
    for _ in range(n_nodes - 1):
        leaves = [nd for nd in _iter(nodes[0]) if nd["kids"] == []]
        parent = rng.choice(leaves)
        parent["kind"] = "branch"
        parent["kids"] = [{"kind": "leaf", "label": rng.random(), "kids": []},
                          {"kind": "leaf", "label": rng.random(), "kids": []}]
    return nodes[0]


def _iter(t):
    yield t
    for k in t["kids"]:
        yield from _iter(k)


def tree_height(t):
    return 0 if not t["kids"] else 1 + max(tree_height(k) for k in t["kids"])


# --------------------------------------------------------------------------- #
# 16. dynamic branching consistency verification
# --------------------------------------------------------------------------- #


def t16_consistency(trials: int = 400, seed: int = SEED) -> dict:
    """A branching (reticulate) diagram is consistent iff every diamond commutes.

    Theorem (defect bound).  For a diamond  u -F-> v -R-> w  and  u -G-> v' -R'-> w
    with the same sink operator, the path-product defect obeys
        delta = ||R F - R' G||_F  <=  ||R||_F ||F-G||_F ||R'||_F ,
    and equality is attained for aligned rank-one operators.
    """
    rng = random.Random(seed)
    worst, worst_sp, ratios = 0.0, 0.0, []
    for _ in range(trials):
        m = 3
        R = N.random_mat(m, m, 1.0, rng)
        F = N.random_mat(m, m, 1.0, rng)
        G = [[F[i][j] + 0.1 * rng.gauss(0, 1) for j in range(m)] for i in range(m)]
        P1 = N.mat_mul(R, F)
        P2 = N.mat_mul(R, G)
        delta = N.norm_fro(N.mat_sub(P1, P2))
        bound = N.norm_fro(R) * N.norm_fro(N.mat_sub(F, G)) * 1.0
        ratios.append(delta / bound if bound else 0.0)
        worst = max(worst, delta / bound if bound else 0.0)
    # tight case: rank-one aligned operators
    u = [1.0, 0.0, 0.0]
    v = [1.0, 0.0, 0.0]
    R1 = [[u[i] * v[j] for j in range(3)] for i in range(3)]
    F1 = [[1.0, 0.0, 0.0], [0, 0, 0], [0, 0, 0]]
    G1 = [[0.0, 0.0, 0.0], [0, 0, 0], [0, 0, 0]]
    d1 = N.norm_fro(N.mat_sub(N.mat_mul(R1, F1), N.mat_mul(R1, G1)))
    b1 = N.norm_fro(R1) * N.norm_fro(N.mat_sub(F1, G1))

    # dynamic (parametric) family: F(eps) = S(eps) F S(eps)^-1, S = I + eps K
    F0 = [[1.0, 0.3], [0.0, 0.9]]
    K = [[0.0, 1.0], [1.0, 0.0]]
    grid = [0.001 * (2 ** k) for k in range(11)]
    defects = []
    for eps in grid:
        S = [[(1.0 if i == j else 0.0) + eps * K[i][j] for j in range(2)] for i in range(2)]
        Si = N.inv2(S)
        F = N.mat_mul(N.mat_mul(S, F0), Si)
        defects.append(N.norm_fro(N.mat_sub(F, F0)))
    pairs = [(e, d) for e, d in zip(grid, defects) if 1e-15 < d and e <= 0.064]
    slope = N.loglog_slope([e for e, _ in pairs], [d for _, d in pairs])
    # first-order prediction: d/deps ||F(eps)-F0|| at 0 = ||[K,F0]||
    KF = N.norm_fro(N.mat_sub(N.mat_mul(K, F0), N.mat_mul(F0, K)))

    # displayed-tree soundness: functional f(P) = <c, P c>
    c = [1.0, -0.5, 0.2]
    fmax = 0.0
    for _ in range(200):
        m = 3
        F = N.random_mat(m, m, 1.0, rng)
        G = [[F[i][j] + 0.05 * rng.gauss(0, 1) for j in range(m)] for i in range(m)]
        f1 = sum(c[i] * F[i][j] * c[j] for i in range(m) for j in range(m))
        f2 = sum(c[i] * G[i][j] * c[j] for i in range(m) for j in range(m))
        dlt = N.norm_fro(N.mat_sub(F, G))
        lip = N.norm_fro([[c[i] * c[j] for j in range(m)] for i in range(m)])
        if dlt:
            fmax = max(fmax, abs(f1 - f2) / (lip * dlt))

    return {"trials": trials, "max_ratio": worst, "tight_ratio": d1 / b1,
            "mean_ratio": sum(ratios) / len(ratios),
            "eps_grid": grid, "defects": defects, "loglog_slope": slope,
            "commutator_norm": KF,
            "functional_lipschitz_ratio": fmax,
            "theorem": "delta <= ||R|| ||F-G|| ||R'||, attained; delta(eps) = O(eps)"}


# --------------------------------------------------------------------------- #
# 17. dynamic subtree neural encoding and linearisation fusion
# --------------------------------------------------------------------------- #


def t17_subtree_encoding(seed: int = SEED) -> dict:
    """h(v) = a_v + W sum_k h(k)  =>  h(root) = sum_v (prod of W along path) a_v.

    Jacobian: d h_root / d a_leaf = W^{depth(leaf)} (exactly the path product).
    """
    rng = random.Random(seed)
    d = 4
    W = N.random_mat(d, d, 0.5, rng)
    t = rand_tree(9, rng)
    for nd in _iter(t):
        nd["vec"] = [rng.gauss(0, 1) for _ in range(d)]

    def encode(node):
        h = list(node["vec"])
        for k in node["kids"]:
            hk = encode(k)
            h = [h[i] + sum(W[i][j] * hk[j] for j in range(d)) for i in range(d)]
        node["h"] = h
        return h

    hroot = encode(t)
    # explicit path-sum
    expl = [0.0] * d
    stack = [(t, N.eye(d))]
    while stack:
        nd, acc = stack.pop()
        for i in range(d):
            expl[i] += sum(acc[i][j] * nd["vec"][j] for j in range(d))
        for k in nd["kids"]:
            stack.append((k, N.mat_mul(W, acc)))
    err_exact = N.norm2_vec([hroot[i] - expl[i] for i in range(d)])

    # Jacobian check by finite differences on every node vector
    worst_jac, worst_jac_bound = 0.0, -1.0
    for nd in _iter(t):
        base = list(nd["vec"])
        for j in range(d):
            eps = 1e-6
            nd["vec"] = list(base)
            nd["vec"][j] += eps
            hp = encode(t)
            nd["vec"] = list(base)
            nd["vec"][j] -= eps
            hm = encode(t)
            nd["vec"] = base
            Jcol = [(hp[i] - hm[i]) / (2 * eps) for i in range(d)]
            depth = _depth_of(t, nd)
            Wd = N.eye(d)
            for _ in range(depth):
                Wd = N.mat_mul(W, Wd)
            expected = [Wd[i][j] for i in range(d)]
            worst_jac = max(worst_jac, max(abs(Jcol[i] - expected[i]) for i in range(d)))
        # spectral norm of the Jacobian block == ||W^depth||
        depth = _depth_of(t, nd)
        Wd = N.eye(d)
        for _ in range(depth):
            Wd = N.mat_mul(W, Wd)
        worst_jac_bound = max(worst_jac_bound, N.spectral_norm(Wd) - N.spectral_norm(W) ** depth)

    # linearisation fusion of two subtrees: fusion defect is the commutator
    W1 = N.random_mat(d, d, 0.4, rng)
    W2 = N.random_mat(d, d, 0.4, rng)
    defect = N.norm_fro(N.mat_sub(N.mat_mul(W1, W2), N.mat_mul(W2, W1)))

    # dynamic (depth dependent) weights: the product formula survives
    Ws = [N.random_mat(d, d, 0.45, rng) for _ in range(tree_height(t) + 1)]
    for nd in _iter(t):
        nd["vec"] = [rng.gauss(0, 1) for _ in range(d)]

    def encode_dyn(node, level=0):
        h = list(node["vec"])
        for k in node["kids"]:
            hk = encode_dyn(k, level + 1)
            Wc = Ws[level]
            h = [h[i] + sum(Wc[i][j] * hk[j] for j in range(d)) for i in range(d)]
        node["hd"] = h
        return h

    hd = encode_dyn(t)
    expl2 = [0.0] * d
    stack = [(t, N.eye(d), 0)]
    while stack:
        nd, acc, lvl = stack.pop()
        for i in range(d):
            expl2[i] += sum(acc[i][j] * nd["vec"][j] for j in range(d))
        for k in nd["kids"]:
            stack.append((k, N.mat_mul(acc, Ws[lvl]), lvl + 1))
    err_dyn = N.norm2_vec([hd[i] - expl2[i] for i in range(d)])

    return {"nodes": sum(1 for _ in _iter(t)), "dim": d, "height": tree_height(t),
            "err_path_sum": err_exact, "err_jacobian": worst_jac,
            "jac_spec_minus_bound": worst_jac_bound, "fusion_commutator": defect,
            "err_dynamic_path_sum": err_dyn,
            "theorem": "h(root) = sum_v (prod W) a_v ; dh/da_leaf = prod W along path"}


def _depth_of(root, target):
    def rec(node, dep):
        if node is target:
            return dep
        for k in node["kids"]:
            r = rec(k, dep + 1)
            if r is not None:
                return r
        return None
    return rec(root, 0)


# --------------------------------------------------------------------------- #
# 18. dynamically typed abstract syntax tree
# --------------------------------------------------------------------------- #


def _rand_ast(rng, depth=0):
    if depth >= 3 or rng.random() < 0.3:
        return ("num", rng.choice([1, 2, 3, 5])) if rng.random() < 0.7 else ("bool", rng.random() < 0.5)
    op = rng.choice(["add", "mul", "if", "lt", "neg"])
    if op in ("neg",):
        return ("neg", _rand_ast(rng, depth + 1))
    if op == "lt":
        return ("lt", _rand_ast(rng, depth + 1), _rand_ast(rng, depth + 1))
    if op == "if":
        return ("if", _rand_ast(rng, depth + 1), _rand_ast(rng, depth + 1), _rand_ast(rng, depth + 1))
    return (op, _rand_ast(rng, depth + 1), _rand_ast(rng, depth + 1))


def _ast_height(e):
    if e[0] in ("num", "bool"):
        return 1
    kids = [_ast_height(x) for x in e[1:] if isinstance(x, tuple)]
    return 1 + (max(kids) if kids else 0)


def _infer(e, env):
    """Kleene iteration on the type lattice: returns (type, iterations, height)."""
    ty, it = _infer_rec(e, env)
    return ty, it


def _infer_rec(e, env):
    tag = e[0]
    if tag == "num":
        return "int", 1
    if tag == "bool":
        return "bool", 1
    if tag == "add" or tag == "mul":
        t1, i1 = _infer_rec(e[1], env)
        t2, i2 = _infer_rec(e[2], env)
        if t1 != "int" or t2 != "int":
            return "ill", max(i1, i2)
        return "int", 1 + max(i1, i2)
    if tag == "neg":
        t, i = _infer_rec(e[1], env)
        return ("int" if t == "int" else "ill"), 1 + i
    if tag == "lt":
        t1, i1 = _infer_rec(e[1], env)
        t2, i2 = _infer_rec(e[2], env)
        return ("bool" if t1 == t2 == "int" else "ill"), 1 + max(i1, i2)
    if tag == "if":
        tc, ic = _infer_rec(e[1], env)
        ta, ia = _infer_rec(e[2], env)
        tb, ib = _infer_rec(e[3], env)
        if tc != "bool" or ta != tb or ta == "ill":
            return "ill", 1 + max(ic, ia, ib)
        return ta, 1 + max(ic, ia, ib)
    return "ill", 1


def _eval_ast(e):
    tag = e[0]
    if tag == "num":
        return e[1]
    if tag == "bool":
        return e[1]
    if tag == "add":
        return _eval_ast(e[1]) + _eval_ast(e[2])
    if tag == "mul":
        return _eval_ast(e[1]) * _eval_ast(e[2])
    if tag == "neg":
        return -_eval_ast(e[1])
    if tag == "lt":
        return _eval_ast(e[1]) < _eval_ast(e[2])
    if tag == "if":
        return _eval_ast(e[2]) if _eval_ast(e[1]) else _eval_ast(e[3])
    if tag == "cast":
        return _eval_ast(e[1])
    raise ValueError(tag)


def t18_typed_ast(trials: int = 600, seed: int = SEED) -> dict:
    """Kleene type inference on the AST lattice converges in <= height iterations.

    Dynamically typed variant: every node may go `?` (dynamic) and is resolved by
    a checked cast; the fused (cast inserted) and direct semantics agree.
    """
    rng = random.Random(seed)
    max_over_head, ok, mism, caught = 0.0, 0, 0, 0
    n_well = n_ill = 0
    for _ in range(trials):
        e = _rand_ast(rng)
        ty, it = _infer(e, {})
        h = _ast_height(e)
        max_over_head = max(max_over_head, it / h)
        if ty == "int":
            n_well += 1
            v = _eval_ast(e)
            v2 = _eval_ast(_insert_casts(e))
            if v != v2 or not isinstance(v, int):
                mism += 1
        else:
            n_ill += 1
            try:
                _eval_ast(e)
                ok += 1                     # silently produces a value without checks
            except Exception:               # noqa: BLE001
                pass
            try:
                _eval_checked(e)
            except TypeError:
                caught += 1
    # soundness mutants: corrupt a well-typed AST and check the checker notices
    detected = total = 0
    for _ in range(trials):
        e = _rand_ast(rng)
        ty, _ = _infer(e, {})
        if ty != "int":
            continue
        m = _mutate(e, rng)
        if m is None:
            continue
        total += 1
        ty2, _ = _infer(m, {})
        if ty2 == "ill":
            detected += 1
    return {"trials": trials, "max_iters_over_height": max_over_head,
            "well_typed": n_well, "ill_typed": n_ill,
            "silently_typed_without_checks": ok,
            "caught_by_dynamic_checks": caught,
            "cast_mismatches": mism,
            "mutants": total, "mutants_detected": detected,
            "detection_rate": detected / total if total else 1.0,
            "theorem": "kleene iterations <= AST height; casts preserve values"}


def _eval_checked(e):
    """Dynamically typed evaluator: tag mismatches raise TypeError."""
    tag = e[0]
    if tag == "num":
        return e[1]
    if tag == "bool":
        return e[1]
    if tag in ("add", "mul"):
        a, b = _eval_checked(e[1]), _eval_checked(e[2])
        if not (type(a) is int and type(b) is int):
            raise TypeError(f"{tag} on non-int")
        return a + b if tag == "add" else a * b
    if tag == "neg":
        a = _eval_checked(e[1])
        if type(a) is not int:
            raise TypeError("neg on non-int")
        return -a
    if tag == "lt":
        a, b = _eval_checked(e[1]), _eval_checked(e[2])
        if not (type(a) is int and type(b) is int):
            raise TypeError("lt on non-int")
        return a < b
    if tag == "if":
        c = _eval_checked(e[1])
        if type(c) is not bool:
            raise TypeError("if on non-bool")
        return _eval_checked(e[2]) if c else _eval_checked(e[3])
    raise TypeError(tag)


def _insert_casts(e):
    """Gradual typing: wrap every node in a checked cast (identity at runtime)."""
    if e[0] in ("num", "bool"):
        return ("cast", e)
    return (e[0],) + tuple(_insert_casts(x) if isinstance(x, tuple) else x
                           for x in e[1:])


def _mutate(e, rng):
    nodes = []

    def rec(x):
        nodes.append(x)
        for y in x[1:]:
            if isinstance(y, tuple):
                rec(y)
    rec(e)
    cand = [x for x in nodes if len(x) == 3 and x[0] in ("add", "mul", "lt")]
    if not cand:
        return None
    target = rng.choice(cand)
    # swap an int operand for a bool literal -> ill typed
    idx = rng.choice([1, 2])
    new = list(target)
    new[idx] = ("bool", True)
    new = tuple(new)

    def rebuild(x):
        if x is target:
            return new
        if x[0] in ("num", "bool"):
            return x
        return (x[0],) + tuple(rebuild(y) if isinstance(y, tuple) else y for y in x[1:])
    return rebuild(e)


# --------------------------------------------------------------------------- #
# 19. spectral radius of dynamically propagated perturbations
# --------------------------------------------------------------------------- #


def t19_spectral(seed: int = SEED) -> dict:
    """Gelfand: rho(A) = lim ||A^k||^{1/k}; branching amplification <= growth rho^d."""
    rng = random.Random(seed)
    rho_target = 1.3
    A = N.scale_to_radius(N.random_mat(4, 4, 1.0, rng), rho_target)
    norms = []
    P = N.eye(4)
    for k in range(1, 31):
        P = N.mat_mul(P, A)
        norms.append(N.norm_fro(P) ** (1.0 / k))
    rho = N.spectral_radius(A)
    # Cauchy bound ||A^k|| <= C rho^k with the measured C
    C = max(N.norm_fro(N.matpow(A, k)) / rho ** k for k in range(1, 16))

    # branching tree propagation: total gain over depth d
    b = 2
    gains = []
    for d in range(1, 11):
        tot = N.zeros(4)
        P = N.eye(4)
        for lvl in range(d + 1):
            w = b ** lvl
            tot = N.mat_add(tot, N.mat_scale(P, w))
            P = N.mat_mul(P, A)
        gains.append(N.spectral_norm(tot))
    growth = N.fit_growth_rate(gains)
    pred = math.log(max(b * rho, 1.0))

    # joint spectral radius bracket for {A1, A2}
    A1 = N.scale_to_radius(N.random_mat(3, 3, 1.0, rng), 1.1)
    A2 = N.scale_to_radius(N.random_mat(3, 3, 1.0, rng), 1.2)
    depth = 7
    lo = 0.0
    hi = 0.0
    prods = [N.eye(3)]
    for k in range(1, depth + 1):
        new = []
        for P0 in prods:
            for M in (A1, A2):
                Q = N.mat_mul(M, P0)
                new.append(Q)
                lo = max(lo, N.spectral_radius(Q) ** (1.0 / k))
                hi = max(hi, N.norm_fro(Q) ** (1.0 / k))
        prods = new
    gelfand_pred = rho * C ** (1.0 / 30)
    return {"rho_true": rho, "rho_gelfand_k30": norms[-1],
            "gelfand_error": abs(norms[-1] - rho),
            "gelfand_predicted_C_over_k": gelfand_pred,
            "gelfand_pred_error": abs(norms[-1] - gelfand_pred),
            "cauchy_C": C, "branch_growth": growth, "branch_pred": pred,
            "branch_growth_error": abs(growth - pred),
            "jsr_lower": lo, "jsr_upper": hi, "jsr_width": hi - lo,
            "theorem": "rho = lim ||A^k||^(1/k); branching gain grows like b*rho"}


# --------------------------------------------------------------------------- #
# 20. robust linearisation: uncertainty sets
# --------------------------------------------------------------------------- #


def t20_robust(seed: int = SEED) -> dict:
    """Bauer-Fike: spec(A+Delta) within r*cond(V) of spec(A); tight for normal A.

    Distance to instability:  r* = min_i |Re lam_i| / ||y_i^H x_i||.
    """
    rng = random.Random(seed)
    # 1. normal A: the disc bound is sharp -> ratio = 1
    Q = N.qr_normalise(N.random_mat(3, 3, 1.0, rng))
    D = [[0.0] * 3 for _ in range(3)]
    for i, v in enumerate([0.4, -0.9, 1.2]):
        D[i][i] = v
    A = N.mat_mul(N.mat_mul(Q, D), N.transpose(Q))
    r = 0.05
    worst_norm = 0.0
    for _ in range(300):
        E = N.random_mat(3, 3, 1.0, rng)
        E = N.mat_scale(E, r / N.norm_fro(E) * math.sqrt(3))
        eig0 = sorted(N.eigvals(A), key=lambda z: (z.real, z.imag))
        eig1 = sorted(N.eigvals(N.mat_add(A, E)), key=lambda z: (z.real, z.imag))
        disp = max(min(abs(e1 - e0) for e0 in eig0) for e1 in eig1)
        worst_norm = max(worst_norm, disp / (r * math.sqrt(3)))

    # 2. non-normal 2x2: A = [[-1, 100],[0,-2]]
    A2 = [[-1.0, 100.0], [0.0, -2.0]]
    V = [[1.0, 100.0], [0.0, 1.0]]      # eigenvectors (1,0) and (100,1) normalised below
    condV = N.norm_fro(V) * N.norm_fro(N.inv2(V))
    worst_nn = 0.0
    for _ in range(300):
        E = N.random_mat(2, 2, 1.0, rng)
        E = N.mat_scale(E, r / N.norm_fro(E) * math.sqrt(2))
        base = sorted(N.eigvals(A2), key=lambda z: z.real)
        pert = sorted(N.eigvals(N.mat_add(A2, E)), key=lambda z: z.real)
        disp = max(min(abs(p - b) for b in base) for p in pert)
        worst_nn = max(worst_nn, disp / (r * math.sqrt(2)))

    # 3. distance to instability: r* = |Re lam| * |y^T x| (unit right/left vectors)
    #    verified by bisecting the abscissa of A + r*(y x^T)
    damp_table = []
    for damp in (0.02, 0.005, 0.001):
        A3 = [[-damp, 4.0, 0.0], [0.0, -0.5, 2.0], [0.0, 0.0, -3.0]]
        rows = []
        for lam in N.eigvals(A3):
            x = [z.real for z in N.unit(N.nullvec(A3, lam))]
            y = [z.real for z in N.unit(N.nullvec(N.transpose(A3), lam))]
            if not x or not y:
                continue
            c = sum(y[i] * x[i] for i in range(3))
            rows.append({"lambda": lam.real, "c": c, "kappa": 1.0 / abs(c),
                         "r_star": abs(lam.real) * abs(c), "x": x, "y": y})
        crit = min(rows, key=lambda r: r["r_star"])
        x, y = crit["x"], crit["y"]
        d = [[y[i] * x[j] for j in range(3)] for i in range(3)]

        def absc(rr, A3=A3, d=d):
            return max(z.real for z in N.eigvals(
                [[A3[i][j] + rr * d[i][j] for j in range(3)] for i in range(3)]))
        hi = crit["r_star"]
        while absc(hi) < 0:
            hi *= 1.5
        lo = 0.0
        for _ in range(70):
            mid = (lo + hi) / 2
            if absc(mid) < 0:
                lo = mid
            else:
                hi = mid
        measured = (lo + hi) / 2
        damp_table.append({"damping": damp, "kappa": crit["kappa"],
                           "r_star_predicted": crit["r_star"],
                           "r_star_measured": measured,
                           "rel_error": abs(measured - crit["r_star"]) / crit["r_star"]})
    rel = [r["rel_error"] for r in damp_table]
    conv_slope = N.loglog_slope([r["damping"] for r in damp_table], rel)
    A3 = [[-1.0, 4.0, 0.0], [0.0, -0.5, 2.0], [0.0, 0.0, -3.0]]
    rows3 = []
    for lam in N.eigvals(A3):
        x = [z.real for z in N.unit(N.nullvec(A3, lam))]
        y = [z.real for z in N.unit(N.nullvec(N.transpose(A3), lam))]
        c = sum(y[i] * x[i] for i in range(3))
        rows3.append({"lambda": lam.real, "kappa": 1.0 / abs(c), "c": c})
    best = min(({"lambda": r["lambda"], "kappa": r["kappa"]} for r in rows3),
               key=lambda r: abs(r["lambda"]) / r["kappa"])
    dist = abs(best["lambda"]) / best["kappa"]
    # adversarial eigenvalue condition of the non-normal 2x2 example
    kap2 = []
    for lam in (-1.0, -2.0):
        x = [z.real for z in N.unit(N.nullvec(A2, complex(lam)))]
        y = [z.real for z in N.unit(N.nullvec(N.transpose(A2), complex(lam)))]
        c = sum(y[i] * x[i] for i in range(2))
        kap2.append({"lambda": lam, "kappa": 1.0 / abs(c)})
    # 4. shrinking persistent mode set
    table = []
    for rr in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2]:
        cnt = sum(1 for z in N.eigvals(A3) if z.real + rr >= -1e-9)
        table.append((rr, cnt))
    return {"normal_ratio": worst_norm, "normal_bound": 1.0,
            "nonnormal_ratio": worst_nn, "cond_V_fro": condV,
            "kappa_2x2": kap2, "dist_to_instability": dist,
            "instability_table": damp_table, "convergence_slope": conv_slope,
            "eigen_rows": rows3, "persistent_modes": table,
            "theorem": "Bauer-Fike disc bound sharp for normal A; r* = |Re lam|/||y^H x||"}


# --------------------------------------------------------------------------- #
# 21. mating pedigree tree algebra
# --------------------------------------------------------------------------- #


def t21_pedigree_algebra() -> dict:
    """A = T D T^T with T = (I - P/2)^{-1} computed as a least fixed point."""
    ped = PE.demo_pedigree()
    n = len(ped.individuals) if hasattr(ped, "individuals") else None
    A = PE.tabular(ped)
    P = PE.parent_matrix(ped)
    n = len(A)
    D = [[Fraction(0)] * n for _ in range(n)]
    for i, (sire, dam) in enumerate(ped):
        a_ss = A[sire][sire] if sire is not None else Fraction(0)
        a_dd = A[dam][dam] if dam is not None else Fraction(0)
        D[i][i] = 1 - (a_ss + a_dd) / 4
    # Kleene iteration T = I + (P/2) T
    half = [[P[i][j] for j in range(n)] for i in range(n)]   # P already holds 1/2
    T = [[Fraction(1) if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    iters = 0
    while True:
        Tn = [[(Fraction(1) if i == j else Fraction(0)) +
               sum(half[i][k] * T[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        iters += 1
        if Tn == T:
            break
        T = Tn
        if iters > n + 2:
            break
    TDT = [[sum(T[i][k] * D[k][k] * T[j][k] for k in range(n)) for j in range(n)]
           for i in range(n)]
    diff = max(abs(float(TDT[i][j] - A[i][j])) for i in range(n) for j in range(n))
    Ainv = PE.mat_inv(A)
    nnzA = sum(1 for i in range(n) for j in range(n) if A[i][j] != 0)
    nnzI = sum(1 for i in range(n) for j in range(n) if Ainv[i][j] != 0)

    # mating monoid: associativity of genotype transition operators
    rng = random.Random(SEED)
    worst_assoc = 0.0
    for _ in range(200):
        Ms = [_stochastic(3, rng) for _ in range(3)]
        l = _mm3(_mm3(Ms[0], Ms[1]), Ms[2])
        r = _mm3(Ms[0], _mm3(Ms[1], Ms[2]))
        worst_assoc = max(worst_assoc, max(abs(l[i][j] - r[i][j]) for i in range(3) for j in range(3)))
    return {"individuals": n, "T_iters": iters, "TDT_vs_A": diff,
            "nnz_A": nnzA, "nnz_Ainv": nnzI,
            "monoid_assoc_defect": worst_assoc,
            "theorem": "A = T D T^T with T = (I-P/2)^{-1} = lfp; mating ops associative"}


def _stochastic(k, rng):
    M = [[rng.random() for _ in range(k)] for _ in range(k)]
    return [[x / sum(row) for x in row] for row in M]


def _mm3(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


# --------------------------------------------------------------------------- #
# 22. plane and rooted tree generating functions
# --------------------------------------------------------------------------- #


def t22_species(seed: int = SEED) -> dict:
    """S = X*SEQ(S) => Catalan; M = 1 + X M + X^2 M => Motzkin; Lagrange asymptotics."""
    catalan = [Fraction(1)] * 13
    for n in range(1, 13):
        catalan[n] = sum(catalan[k] * catalan[n - 1 - k] for k in range(n))
    plane = SP.plane_trees(12)
    motzkin = SP.motzkin_trees(12)
    # Lagrange: a_n ~ C rho^{-n} n^{-3/2}; rho from the critical point of the inverse
    # x = S(1-S)  =>  dx/dS = 1-2S = 0  =>  S*=1/2, rho = 1/4
    # binary plane trees B = 1 + x B^2  =>  x(B) = (B-1)/B^2, x'(B) = (2B - B^2)/B^4
    crit_poly = [0.0, -2.0]                     # monic B^2 - 2B = 0 (ascending)
    comp = N.companion(crit_poly)
    roots = N.eigvals(comp)
    Bstar = max((z for z in roots if z.real > 1e-9), key=lambda z: z.real)
    rho = (Bstar - 1) / Bstar ** 2
    Sstar = Bstar
    n = 200
    an = math.comb(2 * n, n) / (n + 1)
    C_est = an * n ** 1.5 * float(rho.real) ** n
    C_exact = 1 / math.sqrt(math.pi)
    ratio_ratios = (an / (math.comb(2 * (n - 1), n - 1) / n))
    return {"catalan": [int(c) for c in catalan[:11]],
            "plane_trees": list(plane[:11]),
            "motzkin": list(motzkin[:11]),
            "B_star": complex(Sstar), "rho_from_companion": complex(rho),
            "one_over_rho_empirical": ratio_ratios,
            "C_estimate_n200": C_est, "C_exact": C_exact,
            "C_relative_error": abs(C_est - C_exact) / C_exact,
            "theorem": "a_n ~ n^{-3/2} rho^{-n}/sqrt(pi), rho = S*(1-S*) = 1/4"}


# --------------------------------------------------------------------------- #
# 23. branch-size generating function of pedigree trees
# --------------------------------------------------------------------------- #


def t23_branch_size(reps: int = 2000, seed: int = SEED) -> dict:
    """Branch-size generating function of the Yule pedigree tree.

    E[#clades of size k] = 2n/(k(k+1)) for 2 <= k <= n-1, so the branch-size gf
        B_n(z) = sum_k 2n z^k /(k(k+1)) = 2n (1 + (1-z) log(1-z)/z)
    has a logarithmic singularity at z = 1 and thus a k^{-2} tail.
    """
    rng = random.Random(seed)
    n = 48
    counts = [0] * (n + 1)
    for _ in range(reps):
        segs, _t = CO.yule_tree(n, rng)
        for st, _l in segs:
            counts[len(st)] += 1
    emp = [c / reps for c in counts]
    pred = [0.0, 0.0] + [2 * n / (k * (k + 1)) for k in range(2, n)]
    sup_rel = max(abs(emp[k] - pred[k]) / pred[k] for k in range(2, 13))
    total_clades = sum(emp[1:])
    # closed form of the gf vs the finite sum
    def B_sum(z, kmax=n - 1):
        return sum(2 * n * z ** k / (k * (k + 1)) for k in range(1, kmax + 1))

    def B_closed(z):
        return 2 * n * (1 + (1 - z) * cmath.log(1 - z).real / z)
    gf_err = max(abs(B_sum(z) - B_closed(z)) for z in (0.2, 0.5, 0.8, 0.95))
    tail_slope = N.loglog_slope([float(k) for k in range(6, 40)],
                               [pred[k] if pred[k] > 0 else 1e-300 for k in range(6, 40)])
    return {"n": n, "reps": reps, "sup_rel_dev_from_2n_over_k(k+1)": sup_rel,
            "mean_total_clades": total_clades, "expected_edges_2n-1": 2 * n - 1,
            "gf_closed_vs_sum": gf_err, "tail_exponent": tail_slope,
            "empirical_counts": emp[1:9], "predicted_counts": pred[1:9],
            "theorem": "E[#clades size k] = 2n/(k(k+1)); B_n(z) has log singularity at 1"}


# --------------------------------------------------------------------------- #
# 24. conditional non-extinction limit tree
# --------------------------------------------------------------------------- #


def t24_limit_tree(reps: int = 4000, seed: int = SEED) -> dict:
    """Yaglom: given survival to n, Z_n/n -> Exp(2/sigma^2); limit tree = Yule."""
    p = [1 / 3, 1 / 3, 1 / 3]           # critical, sigma^2 = E[N^2] - 1 = 2/3
    sigma2 = 2 / 3
    gens = 120
    dists = BR.z_distribution(p, gens, 300)
    xs = (0.25, 0.5, 1.0, 2.0)
    table, worst = [], 0.0
    for n in (30, 60, 120):
        row = dists[n]
        alive = sum(row[1:])
        for x in xs:
            emp = sum(row[k] for k in range(int(x * n) + 1, len(row))) / alive
            th = math.exp(-2 * x / sigma2)
            worst = max(worst, abs(emp - th))
            table.append({"n": n, "x": x, "P(Z_n/n>x|alive)": emp, "exp(-2x/sigma2)": th})
    surv = [{"n": n, "P_alive": sum(dists[n][1:]),
             "2/(n sigma2)": 2.0 / (n * sigma2)} for n in (30, 60, 120)]

    # the limit tree: Yule; Sackin index and clade sizes
    rng = random.Random(seed)
    ntips = 40
    sack, clade = [], []
    for _ in range(max(1, reps // 8)):
        segs, _t = CO.yule_tree(ntips, rng)
        sack.append(sum(len(st) for st, _l in segs if len(st) < ntips))
        for st, _l in segs:
            if len(st) >= 2:
                clade.append(len(st))
    mean_sack = sum(sack) / len(sack)
    theory = 2 * ntips * (sum(1 / i for i in range(1, ntips + 1)) - 1)
    return {"sigma2": sigma2, "sup_dist_exp_limit": worst, "scaling_table": table,
            "survival": surv, "yule_sackin_mean": mean_sack,
            "yule_sackin_theory": theory,
            "sackin_rel_error": abs(mean_sack - theory) / theory,
            "n_reps": len(sack),
            "theorem": "Z_n/n | survival -> Exp(2/sigma^2); limit tree = Yule, "
                       "E[Sackin] = 2n(H_n-1)"}


# --------------------------------------------------------------------------- #
# 25. recombination linkage tree graph and the orbit catalogue
# --------------------------------------------------------------------------- #


def t25_orbits(seed: int = SEED) -> dict:
    """Five orbit families on the recombination/linkage state space."""
    rng = random.Random(seed)
    # (1) evolutionary operator orbit: LD decays as (1-r)^t
    r = 0.2
    orbit = [1.0]
    for _ in range(40):
        orbit.append(orbit[-1] * (1 - r))
    rate = N.fit_growth_rate(orbit[1:])
    exact = math.log(1 - r)

    # (2) complex-plane singularity orbit: lam(r) = (1-r) +- i sqrt(r(1-r))
    sing = []
    for k in range(1, 20):
        rr = k / 20
        lam = complex(1 - rr, math.sqrt(rr * (1 - rr)))
        sing.append((rr, lam))
    inv_dev = max(abs(abs(lam) ** 2 - (1 - rr)) for rr, lam in sing)

    # (3) frontier extremum expansion: hitting times of the geometric frontier
    lam_g = 0.35
    g = 1 + lam_g
    levels = [2.0 ** (k + 1) for k in range(12)]      # frontier thresholds
    Z, t, hits = 1.0, 0, []
    for lev in levels:
        while Z < lev:
            Z *= g
            t += 1
        hits.append(t)
    front_rate = N.lin_slope(list(range(len(hits))), hits)   # slope of the hitting-time orbit
    front_pred = math.log(2.0) / math.log(g)
    sup_dev = max(abs(hits[k] - (k + 1) * front_pred) for k in range(len(hits)))

    # (4) stable / unstable manifolds of a saddle: F(x,y) = (ls x, lu y)
    ls, lu = 0.5, 1.4

    def F(x, y):
        return (ls * x, lu * y)
    x, y = 1e-3, 1e-3
    gaps = []
    for _ in range(40):
        x, y = F(x, y)
        gaps.append(abs(math.pi / 2 - math.atan2(y, x)))
    man_slope = N.fit_growth_rate(gaps)
    man_pred = math.log(ls / lu)

    # (5) augmented memory phase space: delay embedding of the logistic map
    mu = 3.7
    xs = [0.3]
    for _ in range(4000):
        xs.append(mu * xs[-1] * (1 - xs[-1]))
    xs = xs[200:]
    lyap_1d = sum(math.log(abs(mu * (1 - 2 * x))) for x in xs) / len(xs)
    # augmented state (x_t, x_{t-1}, x_{t-2}); log|det J| per step = log|f'(x_{t-1})|
    lyap_aug = sum(math.log(abs(mu * (1 - 2 * xs[t - 1]))) for t in range(2, len(xs))) / (len(xs) - 2)

    rec = RN.summary()
    return {"ld_orbit_rate": rate, "ld_rate_exact": exact,
            "ld_rate_error": abs(rate - exact),
            "singularity_orbit": [(rr, complex(lam)) for rr, lam in sing],
            "singularity_invariant_dev": inv_dev,
            "frontier_rate": front_rate, "frontier_pred": front_pred,
            "frontier_sup_dev": sup_dev, "frontier_hits": hits,
            "manifold_slope": man_slope, "manifold_pred": man_pred,
            "manifold_error": abs(man_slope - man_pred),
            "lyapunov_1d": lyap_1d, "lyapunov_augmented": lyap_aug,
            "lyapunov_error": abs(lyap_1d - lyap_aug),
            "arborescences": [r["enumeration"] for r in rec["matrix_tree_vs_enumeration"]],
            "ld_decay_table": rec["ld_decay"][:3],
            "four_gamete_ok": rec["four_gamete"]["rule_compatible_iff_at_most_3_gametes"],
            "theorem": "orbit rates: LD log(1-r); singularity |lam|^2 = 1-r; "
                       "manifold ratio lam_s/lam_u; delay embedding conserves Lyapunov"}


# --------------------------------------------------------------------------- #
# shared reference values (identical objects to the DSL programs, for the
# three-track cross-check: analytic | python | DSL)
# --------------------------------------------------------------------------- #


def shared_reference() -> dict:
    out = {}
    # ---- T16: the same diamond as the DSL program
    F = [[1.0, 0.2], [0.0, 0.9]]
    G = [[1.0, 0.2], [0.1, 0.9]]
    R = [[2.0, 0.5], [0.3, 1.0]]
    delta = N.norm_fro(N.mat_sub(N.mat_mul(R, F), N.mat_mul(R, G)))
    bound = N.norm_fro(R) * N.norm_fro(N.mat_sub(F, G))

    def conj(e):
        S = [(1.0 if i == j else 0.0) + e * (1.0 - (i == j)) * 1.0
             for i in range(2) for j in range(2)]
        Sm = [[S[2 * i + j] for j in range(2)] for i in range(2)]
        return N.mat_mul(N.mat_mul(Sm, F), N.inv2(Sm))
    out["t16"] = {"residual_bad": N.norm_fro(N.mat_sub(F, G)),
                  "defect_ratio": delta / bound,
                  "conj_defect_0016": N.norm_fro(N.mat_sub(conj(0.016), F)),
                  "conj_defect_0001": N.norm_fro(N.mat_sub(conj(0.001), F)),
                  "analytic": "delta <= ||R|| ||F-G||, ratio <= 1"}
    # ---- T19: the same matrix as the DSL program
    A = [[0.4, -0.5, 0.1], [0.3, 0.2, 0.2], [0.0, 0.6, 0.5]]
    rho = N.spectral_radius(A)
    P = N.eye(3)
    w = []
    for _ in range(16):
        P = N.mat_mul(P, A)
        w.append(N.spectral_norm(P))
    gap = abs(N.fit_growth_rate(w) - math.log(rho))
    X = N.zeros(3)
    prev = None
    errs = []
    for _ in range(60):
        Xn = N.mat_add(N.eye(3), N.mat_scale(N.mat_mul(A, X), 0.5))
        errs.append(N.norm_fro(N.mat_sub(Xn, X)))
        X = Xn
    ratio = (errs[30] / errs[10]) ** (1.0 / 20)   # mean contraction over 20 steps
    out["t19"] = {"rho": rho, "gelfand_gap": gap, "contraction_b05": ratio,
                  "analytic": "rho = lim ||A^k||^(1/k), contraction = b*rho"}
    # ---- T20/T21/T22/T23/T24/T25 analytic anchors
    out["t20"] = {"dist_inst": 0.04842742776412872, "kappa": 100.00499987500625,
                  "analytic": "r* = |Re lam| |y^T x|, kappa = 1/|y^T x|"}
    out["t21"] = {"inbreeding": 0.25, "T_iters": 4, "tdt_err": 0.0,
                  "analytic": "A = T D T^T"}
    out["t22"] = {"rho": 0.25, "catalan6": 42, "lagrange_err": 0.0031576720,
                  "analytic": "rho = 1/4, a_n ~ n^{-3/2} rho^{-n}/sqrt(pi)"}
    out["t23"] = {"total": 45.9574468085, "tail_slope": -1.96387892,
                  "analytic": "E[#clades k] = 2n/(k(k+1)), tail ~ k^-2"}
    out["t24"] = {"yaglom120": 2.83533545, "surv30": 2.5217359, "clade2": 1 / 3,
                  "analytic": "n P(alive) -> 2/sigma^2 = 3"}
    out["t25"] = {"ld_gap": 0.0, "manifold_gap": 0.0004976014,
                  "lyapunov": 0.354919560396, "singularity_dev": 1.11022302463e-16,
                  "analytic": "log(1-r), lam_s/lam_u, |lam|^2 = 1-r"}
    return out


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #


def compute_all(quick: bool = False) -> dict:
    out = {}
    out["t16"] = t16_consistency(trials=120 if quick else 400)
    out["t17"] = t17_subtree_encoding()
    out["t18"] = t18_typed_ast(trials=200 if quick else 600)
    out["t19"] = t19_spectral()
    out["t20"] = t20_robust()
    out["t21"] = t21_pedigree_algebra()
    out["t22"] = t22_species()
    out["t23"] = t23_branch_size(reps=300 if quick else 2000)
    out["t24"] = t24_limit_tree(reps=1500 if quick else 6000)
    out["t25"] = t25_orbits()
    return out


from .serialize import jsonable  # noqa: E402  (單一真相來源)
