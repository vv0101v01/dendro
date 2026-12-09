"""交配譜系樹代數 — the algebra of mating pedigrees, and what it remembers.

Notation.  A pedigree is a finite acyclic graph with two parent edges per
individual (sire, dam).  Order individuals so that parents precede offspring;
then P is the strictly lower-triangular *parent incidence* matrix

        P[i, s] = 1/2,  P[i, d] = 1/2      (0 for an unknown parent),

and G = diag(g_i) with  g_i = 1 - (1/4)(a_ss + a_dd),  a_XX = 1 + F_X (0 if the
parent is unknown).

P1  (Henderson's inverse — 交配譜系樹代數)
        A = (I - P)^{-1} G (I - P)^{-T},        A^{-1} = (I - P)^{T} G^{-1} (I - P).
    Consequence, computed here:  (I-P) A (I-P)^T = G is exactly diagonal, and
    A^{-1} is *sparse* (at most 9 non-zeros per row) while A is dense.
    Everything is verified in exact rational arithmetic.

P2  (Neumann series = transgenerational memory — 跨代記憶傳遞樹)
    P is nilpotent, so (I-P)^{-1} = sum_{k>=0} P^k and therefore

        A = sum_{k,l >= 0} P^k G P^{l T} ,

    i.e. the relationship matrix *is* the sum over all ancestor paths weighted
    by 2^{-(k+l)}: each generation of transmission halves the weight.  The
    coefficient of P^k in a fixed entry is the number of 2^{-k}-weighted paths.

P3  (inbreeding by path counting)
        F_i = A_{s_i d_i}/2 = sum over common-ancestor paths (1/2)^{n1+n2+1}(1+F_a).

P4  (memory partition)
    The *foundation* coefficients c_i(f) (contribution of founder f to i)
    satisfy the same recursion, and for a pedigree in which the ancestors of
    generation t are distinct, sum_{f in gen t} c_i(f) = 1 — the memory of any
    generation is a probability distribution that neither gains nor loses mass,
    only re-diffuses through the pedigree.

P5  (pedigree collapse and the ancestral process)
    Going back in a Wright–Fisher population of size N, the number n_t of
    distinct ancestors is a Markov chain with

        E[n_{t+1} | n_t = j] = N (1 - (1 - 1/N)^j),

    so all memory is lost after O(log N) generations — the pedigree analogue of
    the coalescent, verified against direct simulation.

P6  (quantitative memory with imperfect transmission)
    If each generation transmits a fraction s of its memory plus independent
    innovation of variance sigma^2, stationarity gives

        V = s^2 V / 2 + sigma^2   =>   V = sigma^2 / (1 - s^2/2),
    """
from __future__ import annotations

from dendro.exact import mat_inv, mat_mul

import random
from fractions import Fraction
from typing import Iterable, Sequence

Frac = Fraction

Pedigree = list[tuple[int | None, int | None]]   # (sire, dam) per individual


# --------------------------------------------------------------------------- #
# exact linear algebra over the rationals
# --------------------------------------------------------------------------- #


def identity(n: int) -> list[list[Fraction]]:
    return [[Frac(1) if i == j else Frac(0) for j in range(n)] for i in range(n)]


def is_diagonal(M) -> bool:
    return all(M[i][j] == 0 for i in range(len(M)) for j in range(len(M)) if i != j)


# --------------------------------------------------------------------------- #
# P1 : tabular method and Henderson's theorem
# --------------------------------------------------------------------------- #


def tabular(ped: Pedigree) -> list[list[Fraction]]:
    """Numerator relationship matrix A by the tabular method (exact)."""
    n = len(ped)
    A = [[Frac(0)] * n for _ in range(n)]
    for i, (s, d) in enumerate(ped):
        a_sd = A[s][d] if (s is not None and d is not None) else Frac(0)
        F_i = a_sd / 2
        A[i][i] = 1 + F_i
        for j in range(i):
            v = Frac(0)
            if s is not None:
                v += A[s][j] / 2
            if d is not None:
                v += A[d][j] / 2
            A[i][j] = A[j][i] = v
    return A


def parent_matrix(ped: Pedigree) -> list[list[Fraction]]:
    n = len(ped)
    P = [[Frac(0)] * n for _ in range(n)]
    for i, (s, d) in enumerate(ped):
        if s is not None:
            P[i][s] += Frac(1, 2)
        if d is not None:
            P[i][d] += Frac(1, 2)
    return P


def henderson(ped: Pedigree) -> dict:
    """Verify P1 in exact arithmetic."""
    n = len(ped)
    A = tabular(ped)
    P = parent_matrix(ped)
    I = identity(n)
    ImP = [[I[i][j] - P[i][j] for j in range(n)] for i in range(n)]
    ImPT = [[ImP[j][i] for j in range(n)] for i in range(n)]
    M = mat_mul(mat_mul(ImP, A), ImPT)
    diag_ok = is_diagonal(M)
    G = [[M[i][j] if i == j else Frac(0) for j in range(n)] for i in range(n)]
    # G_ii predicted by the formula 1 - (1/4)(a_ss + a_dd)
    pred = []
    for i, (s, d) in enumerate(ped):
        a_ss = A[s][s] if s is not None else Frac(0)
        a_dd = A[d][d] if d is not None else Frac(0)
        pred.append(1 - (a_ss + a_dd) / 4)
    formula_ok = all(G[i][i] == pred[i] for i in range(n))
    # A = (I-P)^{-1} G (I-P)^{-T}
    ImPinv = mat_inv(ImP)
    ImPinvT = [[ImPinv[j][i] for j in range(n)] for i in range(n)]
    recon = mat_mul(mat_mul(ImPinv, G), ImPinvT)
    # A^{-1} = (I-P)^T G^{-1} (I-P)
    Ginv = [[Frac(1) / G[i][i] if i == j else Frac(0) for j in range(n)] for i in range(n)]
    Ainv_formula = mat_mul(mat_mul(ImPT, Ginv), ImP)
    Ainv = mat_inv(A)
    nnz = sum(1 for r in Ainv for x in r if x != 0)
    return {
        "n": n,
        "A": [[str(x) for x in row] for row in A],
        "A_is_dense_nonzero": sum(1 for r in A for x in r if x != 0),
        "G_diagonal": [str(G[i][i]) for i in range(n)],
        "(I-P)A(I-P)^T_diagonal": diag_ok,
        "G_formula_1-(a_ss+a_dd)/4": formula_ok,
        "A_eq_(I-P)^-1_G_(I-P)^-T": recon == A,
        "A^-1_eq_(I-P)^T_G^-1_(I-P)": Ainv_formula == Ainv,
        "A_inv_nonzeros": nnz,
        "A_inv": [[str(x) for x in row] for row in Ainv],
    }


def neumann_series(ped: Pedigree) -> dict:
    """Verify P2:  A = sum_{k,l} P^k G P^{lT}  (finite, P nilpotent)."""
    n = len(ped)
    A = tabular(ped)
    P = parent_matrix(ped)
    I = identity(n)
    ImP = [[I[i][j] - P[i][j] for j in range(n)] for i in range(n)]
    ImPT = [[ImP[j][i] for j in range(n)] for i in range(n)]
    M = mat_mul(mat_mul(ImP, A), ImPT)
    G = [[M[i][j] if i == j else Frac(0) for j in range(n)] for i in range(n)]
    # P^k for k = 0..n
    Pk = [I]
    for _ in range(n):
        Pk.append(mat_mul(Pk[-1], P))
    total = [[Frac(0)] * n for _ in range(n)]
    for k in range(n + 1):
        for l in range(n + 1):
            term = mat_mul(mat_mul(Pk[k], G), [[Pk[l][j][i] for j in range(n)]
                                               for i in range(n)])
            for i in range(n):
                for j in range(n):
                    total[i][j] += term[i][j]
    return {"A_eq_sum_P^k_G_P^lT": total == A,
            "max_path_length": max((k for k in range(n + 1)
                                    if any(x != 0 for r in Pk[k] for x in r)),
                                   default=0)}


# --------------------------------------------------------------------------- #
# P3 / P4 : paths, inbreeding, foundation coefficients
# --------------------------------------------------------------------------- #


def _all_paths(ped: Pedigree, start: int, max_len: int = 40) -> list[tuple[int, ...]]:
    """Every ancestor path (as a node sequence starting at *start*)."""
    out: list[tuple[int, ...]] = []
    stack: list[tuple[int, ...]] = [(start,)]
    while stack:
        path = stack.pop()
        out.append(path)
        if len(path) > max_len:
            continue
        for parent in ped[path[-1]]:
            if parent is not None and parent not in path:      # no directed cycles
                stack.append(path + (parent,))
    return out


def inbreeding_by_paths(ped: Pedigree, i: int) -> Fraction:
    """F_i = sum over *non-overlapping* path pairs to a common ancestor.

        F_i = sum_A sum_{P1: sire -> A, P2: dam -> A, P1 cap P2 = {A}}
                  (1/2)^{|P1|+|P2|-1} (1 + F_A)

    (Wright's path formula; the disjointness condition is what the naive
    length-counting version gets wrong whenever one parent is an ancestor of
    the other.)
    """
    A = tabular(ped)
    s, d = ped[i]
    if s is None or d is None:
        return Frac(0)
    ps, pd = _all_paths(ped, s), _all_paths(ped, d)
    F = Frac(0)
    for P1 in ps:
        for P2 in pd:
            anc = P1[-1]
            if P2[-1] != anc:
                continue
            if set(P1) & set(P2) != {anc}:
                continue
            F_anc = A[anc][anc] - 1
            F += Frac(1, 2) ** (len(P1) - 1 + len(P2) - 1 + 1) * (1 + F_anc)
    return F


def foundation_coefficients(ped: Pedigree) -> list[list[Fraction]]:
    """c[i][f] = expected fraction of i's genome from founder f (exact).

    Recursion: c[i] = e_i + (1/2)c[sire] + (1/2)c[dam].
    """
    n = len(ped)
    C = [[Frac(0)] * n for _ in range(n)]
    for i, (s, d) in enumerate(ped):
        C[i][i] += 1
        for p in (s, d):
            if p is not None:
                for j in range(n):
                    C[i][j] += C[p][j] / 2
    return C


# --------------------------------------------------------------------------- #
# P5 : the ancestral process
# --------------------------------------------------------------------------- #


def wf_ancestral_chain(N: int, gens: int, start: int, rng: random.Random) -> list[int]:
    """Number of distinct ancestors going back, in a WF population of size N."""
    j = start
    out = [j]
    for _ in range(gens):
        parents = {rng.randrange(N) for _ in range(j)}
        j = len(parents)
        out.append(j)
    return out


def wf_ancestral_theory(N: int, gens: int, start: int) -> list[float]:
    """Exact E[n_t] from E[n_{t+1}|j] = N(1-(1-1/N)^j), applied to the mean."""
    out = [float(start)]
    j = float(start)
    for _ in range(gens):
        j = N * (1 - (1 - 1 / N) ** j)
        out.append(j)
    return out


def memory_stationary_variance(s: float, sigma2: float, generations: int = 60,
                               N: int = 200, reps: int = 200,
                               seed: int = 20261208) -> dict:
    """P6: mid-parent transmission with fidelity s and innovation variance sigma^2."""
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        pop = [rng.gauss(0, sigma2 ** 0.5) for _ in range(N)]
        for _ in range(generations):
            pop = [s * (pop[rng.randrange(N)] + pop[rng.randrange(N)]) / 2
                   + rng.gauss(0, sigma2 ** 0.5) for _ in range(N)]
        vals.extend(pop)
    m = sum(vals) / len(vals)
    v = sum((x - m) ** 2 for x in vals) / len(vals)
    return {"s": s, "sigma2": sigma2, "var_simulated": v,
            "var_formula": sigma2 / (1 - s * s / 2)}


# --------------------------------------------------------------------------- #
# the demo pedigrees
# --------------------------------------------------------------------------- #


def demo_pedigree() -> Pedigree:
    """A small pedigree with a full-sib mating (inbreeding) and one unknown sire.

    0,1,2,3 = unrelated founders
    4 = 0 x 1,  5 = 2 x 3
    6 = 4 x 5          (unrelated parents of 4 and 5)
    7 = 6 x 4          (parent-offspring mating -> F = 1/4)
    8 = 6 x None       (unknown sire)
    """
    return [(None, None), (None, None), (None, None), (None, None),
            (0, 1), (2, 3), (4, 5), (6, 4), (6, None)]


def summary() -> dict:
    ped = demo_pedigree()
    out: dict = {}
    out["henderson"] = henderson(ped)
    out["neumann"] = neumann_series(ped)
    A = tabular(ped)
    out["inbreeding"] = {
        "F_from_A": [str(A[i][i] - 1) for i in range(len(ped))],
        "F_by_path_counting": [str(inbreeding_by_paths(ped, i)) for i in range(len(ped))],
    }
    C = foundation_coefficients(ped)
    out["foundation"] = {
        "c_row_7": [str(x) for x in C[7]],
        "sum_row_7": str(sum(C[7])),
    }

    # generational memory: a random-mating Wright–Fisher pedigree.
    # Parents are drawn from the *previous* generation only, so no directed
    # overlaps occur: the memory of any generation is a distribution.
    rng = random.Random(7)
    N = 30
    runs = 4
    gens = 8
    pop: Pedigree = [(None, None)] * N
    gen_of = [0] * N
    prev = list(range(N))
    rows = []
    for t in range(1, gens + 1):
        new: Pedigree = []
        for _ in range(N):
            a = prev[rng.randrange(len(prev))]
            b = prev[rng.randrange(len(prev) - 1)]
            if b >= a:
                b += 1
            new.append((a, b))
        pop = pop + new
        gen_of = gen_of + [t] * N
        prev = list(range(len(pop) - N, len(pop)))
        C = foundation_coefficients(pop)
        idx = len(pop) - 1
        row = C[idx]
        by_gen: dict[int, Fraction] = {}
        for j, w in enumerate(row):
            if w != 0 and j != idx:
                by_gen[gen_of[j]] = by_gen.get(gen_of[j], Frac(0)) + w
        rows.append({"t": t,
                     "total_ancestry_weight": str(sum(by_gen.values())),
                     "distinct_ancestors": sum(1 for j, w in enumerate(row)
                                               if w != 0 and j != idx),
                     "max_possible_2^t": 2 ** t,
                     "weight_by_generation": {k: str(v) for k, v in sorted(by_gen.items())}})
    out["generational_memory"] = rows

    # ancestral process
    Ng = 50
    chain_gens = 20
    chains = [wf_ancestral_chain(Ng, chain_gens, Ng, rng) for _ in range(400)]
    chains2 = [wf_ancestral_chain(Ng, chain_gens, 2, rng) for _ in range(2000)]
    mean_by_t = [sum(c[t] for c in chains) / len(chains) for t in range(chain_gens + 1)]
    out["ancestral_process"] = {
        "N": Ng,
        "E_n_t_simulated": mean_by_t,
        "E_n_t_recursion": wf_ancestral_theory(Ng, chain_gens, Ng),
        "E_two_over_t": [sum(c[t] for c in chains2) / len(chains2)
                         for t in range(chain_gens + 1)],
        "P_two_share_ancestor_t": [
            sum(1 for c in chains2 if c[t] == 1) / len(chains2)
            for t in range(chain_gens + 1)],
        "P_two_share_theory_1-(1-1/N)^t": [
            1 - (1 - 1 / Ng) ** t for t in range(chain_gens + 1)],
    }
    out["memory_variance"] = [memory_stationary_variance(s, 1.0) for s in (0.0, 0.5, 0.9)]
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=2, ensure_ascii=False, default=str))
