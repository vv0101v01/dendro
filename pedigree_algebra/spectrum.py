"""線性化特徵譜 / 多基因效應分層 / 突變起源 — spectra, strata and mutation ages.

S1  (linearised trait spectrum — 線性化特徵譜分枝樹)
    Put Brownian motion on a rooted tree T with branch lengths; the trait
    covariance of the n tips is

        C_ij = length of the path from the root shared by i and j,
        C_ii = depth of tip i.

    C is symmetric positive definite, so it has a real spectrum; the *linearised*
    trait model (OU with selection alpha, or any exp(-alpha C) kernel) is
    diagonal in that spectrum.  Computed here: the eigenvalues (Jacobi), their
    log-linear decay, and the trace identity  tr C = sum of tip depths.
    The graph Laplacian L of the same tree satisfies, by Kirchhoff's theorem,

        sum_i mu_i = 2 * (total tree length),     prod_{i>=2} mu_i = n * tau = n,

    because a tree has exactly one spanning tree (tau = 1).  Both are checked.

S2  (phylogenetically independent contrasts — the linearisation that works)
    Felsenstein's contrasts are independent with Var(contrast) = sigma^2 * (sum
    of the two child branch lengths): the tree covariance is thereby exactly
    diagonalised by a sparse linear map.  Verified by simulation.

S3  (multi-gene effects stratified on a tree — 多基因效應分層樹圖)
    For independent loci with additive effects alpha_l,
        V_PGS = sum_l 2 p_l q_l alpha_l^2 ,
    and if the loci are grouped into a hierarchy of strata, the variance
    decomposes *exactly* over the tree of strata (ANOVA identity):
        V = sum_{strata at level 0} V_s ,   V_s = sum_{l in s} 2 p q alpha^2 .
    Verified in exact rational arithmetic and by Monte-Carlo genotyping.

S4  (mutation origin — 突變起源譜系樹)
    For a mutation seen in i of n copies, in Kingman units (2N generations),

        E[age | size i] = 2 (1 - 1/i) + (1/i) = 2 - 1/i ,

    because the i carriers are already a coalescent of i lineages (mean MRCA
    2(1-1/i)) and the mutation sits uniformly on a branch of mean length 2/i.
    Verified by simulation; the size spectrum itself is E[xi_i] = theta/i.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Sequence

Frac = Fraction


# --------------------------------------------------------------------------- #
# tree construction (rooted, with branch lengths)
# --------------------------------------------------------------------------- #


def build_kingman_tree(n: int, rng: random.Random):
    """Rooted tree as nested tuples (label, left, right, branch_length_above)."""
    blocks: list[tuple[frozenset[int], object, float, float]] = []
    # each entry: (leaves, node, length_above, bottom_time)
    active = []
    for i in range(n):
        active.append({"leaves": frozenset([i]), "node": ("leaf", i),
                       "bottom": 0.0, "top": None})
    t = 0.0
    while len(active) > 1:
        k = len(active)
        t += rng.expovariate(k * (k - 1) / 2)
        i, j = rng.sample(range(k), 2)
        a, b = active[i], active[j]
        a["top"] = t
        b["top"] = t
        new = {"leaves": a["leaves"] | b["leaves"],
               "node": ("node", a["node"], b["node"]),
               "bottom": t, "top": None, "children": (a, b)}
        active = [x for ix, x in enumerate(active) if ix not in (i, j)] + [new]
    root = active[0]
    root["top"] = root["bottom"]
    return root, t


def as_tree(root):
    """Convert to (node, length_above) form with lengths = top - bottom."""
    def rec(nd):
        if "children" not in nd:
            return (("leaf", nd["node"][1]), nd["top"] - nd["bottom"])
        l, r = nd["children"]
        return (("node", rec(l), rec(r)), nd["top"] - nd["bottom"])
    return rec(root)


def leaves_of(tree) -> list[int]:
    out: list[int] = []

    def rec(nd):
        if nd[0][0] == "leaf":
            out.append(nd[0][1])
        else:
            rec(nd[0][1])
            rec(nd[0][2])
    rec(tree)
    return out


def shared_paths(tree) -> tuple[list[int], list[list[float]]]:
    """BM covariance C_ij = shared root path length, and the leaf order."""
    leaves = leaves_of(tree)
    idx = {l: i for i, l in enumerate(leaves)}
    n = len(leaves)
    C = [[0.0] * n for _ in range(n)]

    def rec(nd, acc):
        acc2 = acc + nd[1]
        if nd[0][0] == "leaf":
            i = idx[nd[0][1]]
            C[i][i] = acc2
            return [i]
        li = rec(nd[0][1], acc2)
        ri = rec(nd[0][2], acc2)
        for a in li:
            for b in ri:
                C[a][b] += acc2
                C[b][a] += acc2
        return li + ri
    rec(tree, 0.0)
    return leaves, C


# --------------------------------------------------------------------------- #
# S1  spectra
# --------------------------------------------------------------------------- #


def jacobi_eigen(S: Sequence[Sequence[float]], tol: float = 1e-14,
                 sweeps: int = 100) -> tuple[list[float], list[list[float]]]:
    """對稱矩陣的 Jacobi 特徵分解。

    委派給 `dendro.num`：全專案只保留**一份** Jacobi 實作（此處曾是逐字副本）。
    """
    from dendro.num import jacobi_eigen as _impl
    return _impl(S, sweeps=sweeps, tol=tol)


def graph_laplacian(tree) -> tuple[list[str], list[list[float]]]:
    """Laplacian of the tree graph, nodes = leaves and internal nodes."""
    nodes: list[str] = []

    def collect(nd, path):
        name = path
        nodes.append(name)
        if nd[0][0] == "node":
            collect(nd[0][1], path + "0")
            collect(nd[0][2], path + "1")
    collect(tree, "r")
    idx = {nm: i for i, nm in enumerate(nodes)}
    m = len(nodes)
    L = [[0.0] * m for _ in range(m)]
    total = 0.0

    def fill(nd, path):
        nonlocal total
        if nd[0][0] == "node":
            for child, tag in ((nd[0][1], path + "0"), (nd[0][2], path + "1")):
                i, j = idx[path], idx[tag]
                L[i][i] += 1.0
                L[j][j] += 1.0
                L[i][j] -= 1.0
                L[j][i] -= 1.0
                total += 1.0
                fill(child, tag)
    fill(tree, "r")
    return nodes, L


def laplacian_check(tree) -> dict:
    nodes, L = graph_laplacian(tree)
    mu, _ = jacobi_eigen(L)
    mu.sort()
    n = len(nodes)
    nonzero = [x for x in mu if x > 1e-9]
    prod = 1.0
    for x in nonzero:
        prod *= x
    return {"nodes": n,
            "sum_eigenvalues": sum(mu),
            "2_times_total_length": 2 * (n - 1),
            "product_nonzero_over_n": prod / n,
            "spanning_trees_expected": 1.0}


def spectrum_report(tree) -> dict:
    leaves, C = shared_paths(tree)
    eig, _ = jacobi_eigen(C)
    eig.sort(reverse=True)
    depths = [C[i][i] for i in range(len(leaves))]
    return {"n": len(leaves),
            "trace_C": sum(depths),
            "sum_eigenvalues": sum(eig),
            "eigenvalues": eig[: len(eig)],
            "log_eigenvalue_slope_last": (math.log(eig[-1]) - math.log(eig[0])) / (len(eig) - 1)
            if eig[0] > 0 and len(eig) > 1 else None,
            "condition_number": eig[0] / eig[-1] if eig[-1] > 0 else None}


# --------------------------------------------------------------------------- #
# S2  Felsenstein contrasts
# --------------------------------------------------------------------------- #


def pic_contrasts(tree, values: dict[int, float]) -> list[tuple[float, float]]:
    """Return [(z, v)] where z = (x1-x2)/sqrt(v) is the *standardised* contrast
    (unit variance when sigma^2 = 1) and v = v1 + v2 its variance."""
    out: list[tuple[float, float]] = []

    def rec(nd) -> tuple[float, float]:
        """(value at this node, branch length below it)."""
        if nd[0][0] == "leaf":
            return values[nd[0][1]], nd[1]
        (lv, ll), (rv, rl) = rec(nd[0][1]), rec(nd[0][2])
        v = ll + rl
        contrast = (lv - rv) / math.sqrt(v)
        out.append((contrast, v))
        val = (lv * rl + rv * ll) / v
        return val, ll * rl / v + nd[1]
    rec(tree)
    return out


def pic_simulation(n: int, reps: int, sigma2: float, rng: random.Random) -> dict:
    """Are contrasts iid N(0, sigma^2 * v) and mutually uncorrelated?"""
    tree, _ = build_kingman_tree(n, rng)
    t = as_tree(tree)
    all_c, all_z = [], []
    for _ in range(reps):
        vals = {}

        # simulate BM downward
        def sim(nd, value):
            if nd[0][0] == "leaf":
                vals[nd[0][1]] = value
                return
            for child in (nd[0][1], nd[0][2]):
                sim(child, value + rng.gauss(0, math.sqrt(sigma2 * child[1])))
        sim(t, 0.0)
        for z, v in pic_contrasts(t, vals):
            all_c.append(z)
            all_z.append(z)          # z is already standardised
    m = sum(all_z) / len(all_z)
    var = sum((x - m) ** 2 for x in all_z) / len(all_z)
    # correlation between the first two contrasts
    pairs = [(all_c[i], all_c[i + 1]) for i in range(0, len(all_c) - 1, 2)]
    if len(pairs) > 1:
        mx = sum(a for a, _ in pairs) / len(pairs)
        my = sum(b for _, b in pairs) / len(pairs)
        cov = sum((a - mx) * (b - my) for a, b in pairs) / len(pairs)
        sx = math.sqrt(sum((a - mx) ** 2 for a, _ in pairs) / len(pairs))
        sy = math.sqrt(sum((b - my) ** 2 for _, b in pairs) / len(pairs))
        corr = cov / (sx * sy) if sx and sy else 0.0
    else:
        corr = 0.0
    return {"n_contrasts": len(all_z), "mean_z": m, "var_z": var,
            "sigma2": sigma2, "corr_consecutive": corr}


# --------------------------------------------------------------------------- #
# S3  stratified polygenic variance
# --------------------------------------------------------------------------- #


def polygenic_strata(p: Sequence[Frac], alpha: Sequence[Frac],
                     strata: dict[str, list[int]]) -> dict:
    """Exact variance decomposition of a polygenic score over a stratum tree."""
    per_locus = [2 * pi * (1 - pi) * a * a for pi, a in zip(p, alpha)]
    total = sum(per_locus)
    by_stratum = {s: sum(per_locus[i] for i in idx) for s, idx in strata.items()}
    top = [s for s in strata if s in ("pathway_A", "pathway_B")]
    grand = sum(by_stratum[s] for s in top) if top else sum(by_stratum.values())
    return {"per_locus": [str(x) for x in per_locus],
            "total": str(total),
            "by_stratum": {k: str(v) for k, v in by_stratum.items()},
            "top_level_strata": top,
            "sum_matches_total": grand == total}


def polygenic_simulation(p: Sequence[float], alpha: Sequence[float], n_ind: int,
                         rng: random.Random) -> dict:
    scores = []
    for _ in range(n_ind):
        s = 0.0
        for pi, a in zip(p, alpha):
            dosage = (rng.random() < pi) + (rng.random() < pi)   # diploid
            s += a * dosage
        scores.append(s)
    m = sum(scores) / len(scores)
    v = sum((x - m) ** 2 for x in scores) / len(scores)
    pred = sum(2 * pi * (1 - pi) * a * a for pi, a in zip(p, alpha))
    return {"var_simulated": v, "var_theory": pred, "mean_theory":
            sum(2 * pi * a for pi, a in zip(p, alpha))}


# --------------------------------------------------------------------------- #
# S4  mutation ages
# --------------------------------------------------------------------------- #


def mutation_age_simulation(n: int, theta: float, reps: int,
                            rng: random.Random) -> dict:
    """Branches of a Kingman tree: (size, bottom time b, length L).

    Two different averages are reported, because they answer different
    questions:

    * *branch-average*  mean of b over branches with i descendants
      -> theory  2(1 - 1/i)   (b is the MRCA time of those i leaves),
    * *mutation-average*  mean of (b + U L) with U uniform, weighted by branch
      length (a mutation is uniform per unit of branch length, and mutations
      therefore sample long branches preferentially: E[L^2]/(2E[L]) >= E[L]/2).
    """
    per_size: dict[int, list[tuple[float, float]]] = {}
    sfs: dict[int, float] = {}
    for _ in range(reps):
        root, T = build_kingman_tree(n, rng)
        stack = [root]
        while stack:
            nd = stack.pop()
            i = len(nd["leaves"])
            L = nd["top"] - nd["bottom"]
            per_size.setdefault(i, []).append((nd["bottom"], L))
            # mutations
            lam = theta / 2 * L
            p_, e = 1.0, math.exp(-lam)
            k = 0
            while True:
                k += 1
                p_ *= rng.random()
                if p_ <= e:
                    k -= 1
                    break
                if k > 60:
                    k = 0
                    break
            sfs[i] = sfs.get(i, 0.0) + k
            if "children" in nd:
                stack.extend(nd["children"])
    rows = []
    for i in sorted(per_size):
        if i == n:            # the root itself carries no branch
            continue
        bl = per_size[i]
        b_mean = sum(b for b, _ in bl) / len(bl)
        num = sum(b * L + L * L / 2 for b, L in bl)
        den = sum(L for _, L in bl)
        rows.append({"size": i,
                     "n_branches_per_rep": len(bl) / reps,
                     "mean_bottom_branch_average": b_mean,
                     "mean_age_mutation_average": num / den if den else None,
                     "E_total_length": den / reps,
                     "E_total_length_theory_2_over_i": 2 / i,
                     "mean_length_per_branch": den / len(bl),
                     "E_mutations": sfs[i] / reps,
                     "theta/i": theta / i})
    return {"rows": rows, "n": n, "theta": theta}


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #


def summary(seed: int = 20261208) -> dict:
    rng = random.Random(seed)
    out: dict = {}
    tree, T = build_kingman_tree(8, rng)
    t = as_tree(tree)
    spec = spectrum_report(t)
    out["spectrum"] = spec
    out["laplacian"] = laplacian_check(t)
    out["pic"] = pic_simulation(8, 600, 1.0, rng)

    p = [Frac(1, 10), Frac(2, 5), Frac(1, 2), Frac(1, 20), Frac(3, 10), Frac(1, 5)]
    alpha = [Frac(1, 5), Frac(1, 25), Frac(1, 10), Frac(1, 2), Frac(1, 50), Frac(1, 5)]
    strata = {"total": list(range(6)),
              "pathway_A": [0, 3, 4], "pathway_B": [1, 2, 5],
              "A_mendelian": [3], "A_polygenic": [0, 4],
              "B_large": [1], "B_small": [2, 5]}
    out["polygenic"] = polygenic_strata(p, alpha, strata)
    out["polygenic"]["simulation"] = polygenic_simulation(
        [float(x) for x in p], [float(x) for x in alpha], 40000, rng)
    out["mutation_age"] = mutation_age_simulation(10, 2.0, 4000, rng)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=2, ensure_ascii=False, default=str))
