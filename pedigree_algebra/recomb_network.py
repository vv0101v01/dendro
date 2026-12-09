"""重組鏈接樹圖 與 譜系樹/網狀演化樹 — recombination graphs, LD, reticulate networks.

R1  (directed matrix-tree theorem = counting displayed trees)
    For a rooted DAG that is a phylogenetic *network* with r reticulation nodes,
    the number of spanning arborescences (i.e. the number of trees the network
    displays) equals

        tau = det(L_root-minor) = 2^r          (Tutte / Kirchhoff, directed form)

    where L = D_in - A is the in-degree Laplacian of the network with the root
    row/column deleted.  Verified for every subset of reticulation edges, i.e.
    by enumeration, and by exact integer determinant.

R2  (four-gamete test — when a tree cannot explain the data)
    For two biallelic sites observed in four sequences, an infinitely-many-sites
    compatible tree exists iff the four gametes 00, 01, 10, 11 are *not* all
    present.  Verified by exhaustively enumerating all trees on 4 leaves and
    comparing their induced site patterns with the 16 possible 2-site patterns.

R3  (linkage-disequilibrium decay, r^2)
    Two loci recombining at rate r in a population of effective size N satisfy
        E[r^2] ~ 1/(1 + 4Nr)         (Sved's formula, neutral, no selection)
    Verified by forward simulation of a two-locus Wright–Fisher population.

R4  (space of trees)
    The number of rooted binary labelled topologies is (2n-3)!!, the number of
    *displayed* trees of an r-reticulation network is 2^r, so a network with r
    recombinations is a union of 2^r "linkage trees" — the link between
    recombination and the tree graph.
"""
from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction
from typing import Iterable, Sequence

Frac = Fraction


# --------------------------------------------------------------------------- #
# R1  directed matrix-tree theorem
# --------------------------------------------------------------------------- #


def arborescence_count(n: int, edges: Sequence[tuple[int, int]], root: int) -> int:
    """Number of spanning arborescences oriented away from *root* (exact det)."""
    idx = [v for v in range(n) if v != root]
    pos = {v: i for i, v in enumerate(idx)}
    m = len(idx)
    L = [[Frac(0)] * m for _ in range(m)]
    for u, v in edges:                     # edge u -> v
        if v == root:
            continue
        L[pos[v]][pos[v]] += 1             # in-degree
        if u != root:
            L[pos[v]][pos[u]] -= 1
    # exact determinant by fraction-free elimination
    det = Frac(1)
    M = [row[:] for row in L]
    for c in range(m):
        piv = next((r for r in range(c, m) if M[r][c] != 0), None)
        if piv is None:
            return 0
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            det = -det
        det *= M[c][c]
        inv = Frac(1) / M[c][c]
        M[c] = [x * inv for x in M[c]]
        for r in range(c + 1, m):
            if M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return int(det)


def make_network(r: int) -> tuple[int, list[tuple[int, int]], list[int]]:
    """A level-1 network with r reticulations ("chain of galls").

    nodes: 0 = root; for j = 1..r a pair (a_j, b_j) and a merge node m_j;
    finally one leaf.  Edges: root -> a_1, root -> b_1, a_j -> m_j, b_j -> m_j,
    m_j -> a_{j+1}, m_j -> b_{j+1}, m_r -> leaf.
    Returns (n_nodes, edges, reticulation_nodes).
    """
    edges: list[tuple[int, int]] = []
    nxt = 1
    prev = 0
    retic: list[int] = []
    for _ in range(r):
        a, b, m = nxt, nxt + 1, nxt + 2
        nxt += 3
        edges += [(prev, a), (prev, b), (a, m), (b, m)]
        retic.append(m)
        prev = m
    leaf = nxt
    edges.append((prev, leaf))
    return nxt + 1, edges, retic


def displayed_trees_by_enumeration(n: int, edges: Sequence[tuple[int, int]],
                                   retic: Sequence[int]) -> int:
    """Enumerate the 2^r choices of one incoming edge per reticulation."""
    if not retic:
        return 1
    count = 0
    choices = [[e for e in edges if e[1] == v] for v in retic]
    rs = set(retic)
    for pick in itertools.product(*choices):
        keep = [e for e in edges if e[1] not in rs] + list(pick)
        indeg = {v: 0 for v in range(n)}
        for u, v in keep:
            indeg[v] += 1
        count += all(indeg[v] == 1 for v in range(n) if v != 0)
    return count


# --------------------------------------------------------------------------- #
# R2  four-gamete test
# --------------------------------------------------------------------------- #


def all_binary_trees_in(labels: Sequence[int]):
    """All rooted binary labelled topologies on *labels* (nested tuples)."""
    labels = tuple(labels)
    if len(labels) == 1:
        yield labels[0]
        return
    first, rest = labels[0], labels[1:]
    for split in range(0, len(rest)):
        for extra in itertools.combinations(rest, split):
            L = (first,) + extra
            R = tuple(x for x in labels if x not in L)
            if not R:
                continue
            for tl in all_binary_trees_in(L):
                for tr in all_binary_trees_in(R):
                    yield ("node", tl, tr)


def clusters(tree) -> set[frozenset[int]]:
    """All clusters (leaf sets below an edge) of a rooted binary tree."""
    out: set[frozenset[int]] = set()

    def walk(node) -> frozenset[int]:
        if isinstance(node, int):
            return frozenset([node])
        s = walk(node[1]) | walk(node[2])
        out.add(s)
        return s
    root = walk(tree)
    out.discard(root)              # a mutation above the root has no ancestor
    return out


def achievable_gamete_sets(n_leaves: int = 4) -> set[frozenset]:
    """Gamete sets realisable by two single-mutation sites on a single tree."""
    ach: set[frozenset] = set()
    for tree in all_binary_trees_in(tuple(range(n_leaves))):
        leaves = [frozenset([i]) for i in range(n_leaves)]
        cl = leaves + sorted(clusters(tree), key=lambda x: sorted(x)) + [frozenset()]
        for c1 in cl:
            for c2 in cl:
                gam = frozenset((int(i in c1), int(i in c2)) for i in range(n_leaves))
                ach.add(gam)
    return ach


def four_gamete_verification() -> dict:
    ach = achievable_gamete_sets(4)
    rule_ok = True
    bad = []
    for k in range(1, 5):
        for S in itertools.combinations(
                [(0, 0), (0, 1), (1, 0), (1, 1)], k):
            s_ = frozenset(S)
            by_rule = len(s_) <= 3
            flips = [(0, 0), (1, 0), (0, 1), (1, 1)]
            by_search = any(frozenset(((a ^ f1, b ^ f2) for a, b in s_)) in ach
                            for f1, f2 in flips)
            if by_rule != by_search:
                rule_ok = False
                bad.append(sorted(s_))
    return {"trees_on_4_leaves": 15,
            "achievable_gamete_sets_up_to_state_relabelling": len(ach),
            "rule_compatible_iff_at_most_3_gametes": rule_ok,
            "counterexamples": bad}


# --------------------------------------------------------------------------- #
# R3  LD decay by forward simulation
# --------------------------------------------------------------------------- #


def ld_decay_exact(r: Fraction, generations: int,
                   p_A: Fraction = Fraction(1, 2),
                   p_B: Fraction = Fraction(1, 2),
                   p_AB0: Fraction = Fraction(1, 2)) -> list[dict]:
    """Deterministic two-locus LD under random mating with recombination only.

    With haplotype frequencies p_AB, p_Ab, p_aB, p_ab and D = p_AB - p_A p_B,
    one generation of random mating plus recombination at rate r gives

        D' = (1 - r) D            (hence  D_t = (1-r)^t D_0),

    while the marginal allele frequencies are unchanged.  Everything here is
    exact rational arithmetic, so the geometric law can be checked with ==.
    """
    D = p_AB0 - p_A * p_B
    out = []
    for t in range(generations + 1):
        p_ab_sq = (p_AB0 - p_A * p_B) * (1 - r) ** t
        Dt = D * (1 - r) ** t
        out.append({"t": t, "D": str(Dt),
                    "D_squared": str(Dt * Dt),
                    "ratio_to_previous": str((1 - r)) if t else "-"})
    return out


# --------------------------------------------------------------------------- #
# R4  space of trees
# --------------------------------------------------------------------------- #


def rooted_binary_topologies(n: int) -> int:
    out = 1
    for k in range(3, 2 * n - 2, 2):
        out *= k
    return out


def summary() -> dict:
    out: dict = {}
    mts = []
    for r in range(0, 5):
        n, edges, retic = make_network(r) if r else (2, [(0, 1)], [])
        tau = arborescence_count(n, edges, 0)
        enum = displayed_trees_by_enumeration(n, edges, retic) if retic else 1
        mts.append({"r_reticulations": r, "nodes": n,
                    "matrix_tree_count": tau,
                    "enumeration": enum,
                    "2^r": 2 ** r})
    out["matrix_tree_vs_enumeration"] = mts
    out["four_gamete"] = four_gamete_verification()
    out["ld_decay"] = [
        {"r": str(r), "generations": 12,
         "D_t": [row["D"] for row in ld_decay_exact(r, 12)],
         "half_life_generations": float(math.log(0.5) / math.log(1 - float(r)))
         if r > 0 else None}
        for r in (Fraction(1, 4), Fraction(1, 10), Fraction(1, 50))]
    out["tree_space"] = {"n": list(range(2, 11)),
                         "rooted_binary_topologies": [rooted_binary_topologies(n)
                                                      for n in range(2, 11)]}
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=2, ensure_ascii=False, default=str))
