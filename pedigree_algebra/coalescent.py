"""溯祖樹 — Kingman, 金曼溯祖樹 / Yule (pure-birth) / Λ-多合併 / 漂變分支長度.

Everything is in exact closed form *and* simulated, so each row of the report is
a three-way check (formula | recursion | Monte Carlo).

K1  Kingman block-counting process  (金曼溯祖樹)
        rate(k -> k-1) = C(k,2),      t_k ~ Exp(C(k,2)),
        E[t_k] = 2/(k(k-1)),          E[T_MRCA] = 2(1 - 1/n),
        E[total tree length] = 2 H_{n-1}.

K2  Branch lengths by descendant count  (漂變分支長度分佈樹, 譜系樹分支大小)
        E[L_i] = 2/i        (total length of branches subtending i leaves)
    hence, with mutations at rate theta/2 per unit branch length,
        E[xi_i] = theta/i   (the unfolded site-frequency spectrum),
        E[S] = theta a_{n-1},  E[pi] = theta.
    The *distribution* behind the mean is exponential: the branch carrying i
    leaves is the sum of independent Exp(C(k,2)) blocks.

K3  Yule tree  (訓練根譜分枝樹 / 純生分枝)
        rate(k -> k-1) = k,  E[T_MRCA] = H_n - 1,  E[total length] = n - 1,
        law = uniform on the n!(n-1)!/2^{n-1} ranked labelled histories.
    Contrast: drift-free exponential growth makes the tree O(n) long, Kingman
    is O(log n) — the same "log" that appears in the Yule/Sackin index.

K4  Wright–Fisher drift limit  (漂變)
        P(two lineages coalesce in one generation) = 1/N
        => T_2 ~ Geometric(1/N), E[T_2] = N,  and rescaling t -> t/(2N) recovers
        Exp(1) of Kingman.  The *drift branch length* of a branch with i leaves
        is 2N * 2/i generations: drift inflates every branch by a known factor.

K5  Λ-coalescent with multiple mergers  (多合併溯祖樹)
        lambda_{b,k} = ∫ x^{k-2}(1-x)^{b-k} Λ(dx),
        g_b = sum_k C(b,k) lambda_{b,k},   E[T_MRCA] = sum_{b=2}^n 1/g_b.
    For the Beta(2-alpha, alpha) family lambda_{b,k} = B(k-a, b-k+a)/B(2-a, a);
    alpha -> 2 degenerates to Kingman, and for alpha < 2
        sup_n E[T_MRCA] < infinity,
    i.e. multiple mergers destroy the log n growth of Kingman's tree.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Callable, Sequence

from .species import Frac

# --------------------------------------------------------------------------- #
# generic coalescent simulator
# --------------------------------------------------------------------------- #


Event = tuple[float, list[tuple[frozenset[int], float]]]


def _simulate(n: int, rate: Callable[[int], float], rng: random.Random
              ) -> tuple[list[tuple[frozenset[int], float]], float]:
    """Backward coalescent.

    Returns ([(set_of_leaves, branch_length), ...], T_MRCA).
    """
    active = [frozenset([i]) for i in range(n)]
    lens = {s: 0.0 for s in active}
    out: list[tuple[frozenset[int], float]] = []
    t_total = 0.0
    while len(active) > 1:
        k = len(active)
        t = rng.expovariate(rate(k))
        t_total += t
        for s in active:
            lens[s] += t
        i, j = rng.sample(range(k), 2)
        s1, s2 = active[i], active[j]
        out.append((s1, lens.pop(s1)))
        out.append((s2, lens.pop(s2)))
        new = s1 | s2
        active = [s for ix, s in enumerate(active) if ix not in (i, j)] + [new]
        lens[new] = 0.0
    out.append((active[0], lens[active[0]]))
    return out, t_total


def kingman_tree(n: int, rng: random.Random):
    return _simulate(n, lambda k: k * (k - 1) / 2, rng)


def yule_tree(n: int, rng: random.Random):
    return _simulate(n, lambda k: float(k), rng)


def tree_statistics(segs: Sequence[tuple[frozenset[int], float]]) -> dict:
    """Aggregate a simulated tree: total length and length by descendant count."""
    L: dict[int, float] = {}
    for s, l in segs:
        L[len(s)] = L.get(len(s), 0.0) + l
    return {"total_length": sum(l for _, l in segs), "L_i": L}


def yule_sackin_enumeration(n: int) -> dict:
    """Sackin index (number of edges on root-to-leaf paths) averaged over *all*
    ranked labelled histories, by exhaustive enumeration.

    Backwards, at block count k there are C(k,2) choices of the pair to merge,
    so there are prod_{k=2..n} C(k,2) = n!(n-1)!/2^{n-1} histories in total.
    Each call returns (number of histories, mean Sackin index).
    """
    from functools import lru_cache
    # dynamic programming instead of enumeration: state = tuple of leaf counts
    # of the current blocks; we track (count of histories, total Sackin sum).
    import itertools

    @lru_cache(maxsize=None)
    def rec(blocks: tuple[int, ...]) -> tuple[int, int, int]:
        """(histories, sum over histories of Sackin, sum over histories of n)."""
        m = len(blocks)
        if m == 1:
            b = blocks[0]
            return 1, 0, b
        tot_h = tot_s = 0
        for i in range(m):
            for j in range(i + 1, m):
                new = [blocks[t] for t in range(m) if t not in (i, j)]
                new.append(blocks[i] + blocks[j])
                h, s_, _ = rec(tuple(sorted(new)))
                tot_h += h
                # every leaf of the merged block gains one edge
                tot_s += s_ + h * (blocks[i] + blocks[j])
        return tot_h, tot_s, 0

    h, s_, _ = rec(tuple([1] * n))
    return {"n": n, "histories": h,
            "mean_Sackin": s_ / h,
            "E_Sackin_formula_2n(Hn-1)": 2 * n * (sum(1 / k for k in range(1, n + 1)) - 1),
            "E_Sackin_formula_n(Hn-1)": n * (sum(1 / k for k in range(1, n + 1)) - 1)}


def exact_kingman(n: int) -> dict:
    return {
        "E_TMRCA": 2 * (1 - 1 / n),
        "E_total_length": 2 * sum(1 / k for k in range(1, n)),
        "E_L_i": {i: 2 / i for i in range(1, n)},
        "E_t_k": {k: 2 / (k * (k - 1)) for k in range(2, n + 1)},
    }


def exact_yule(n: int) -> dict:
    Hn = sum(1 / k for k in range(1, n + 1))
    return {
        "E_TMRCA": Hn - 1,
        "E_total_length": float(n - 1),
        "E_Sackin": 2 * n * (Hn - 1),
        "n_histories": math.factorial(n) * math.factorial(n - 1) // 2 ** (n - 1),
    }


# --------------------------------------------------------------------------- #
# K2  site frequency spectrum
# --------------------------------------------------------------------------- #


def simulate_sfs(n: int, theta: float, reps: int, rng: random.Random,
                 kind: str = "kingman") -> list[float]:
    """Put Poisson(theta/2 * length) mutations on every branch; tally sizes."""
    acc = [0.0] * (n + 1)
    for _ in range(reps):
        segs, _ = kingman_tree(n, rng) if kind == "kingman" else yule_tree(n, rng)
        for s, l in segs:
            lam = theta / 2 * l
            # Poisson draw (Knuth, lam small)
            L, p, k = math.exp(-lam), 1.0, 0
            while True:
                k += 1
                p *= rng.random()
                if p <= L:
                    break
                if k > 60:
                    break
            acc[len(s)] += (k - 1)
    return [a / reps for a in acc]


# --------------------------------------------------------------------------- #
# K4  Wright–Fisher drift limit
# --------------------------------------------------------------------------- #


def wf_two_lineage_theory(N: int) -> dict:
    """Two lineages in a haploid WF population of size N."""
    return {"E_T2_generations": float(N),
            "P_T2_gt_t": {t: (1 - 1 / N) ** t for t in (N // 2, N, 2 * N, 4 * N)}}


def wf_two_lineage_sim(N: int, reps: int, rng: random.Random) -> dict:
    ks = (N // 2, N, 2 * N, 4 * N)
    surv = {k: 0 for k in ks}
    tot = 0
    for _ in range(reps):
        t = 0
        while True:
            t += 1
            if rng.random() < 1 / N:
                break
        tot += t
        for k in surv:
            if t > k:
                surv[k] += 1
    return {"E_T2": tot / reps,
            "P_T2_gt_t": {k: v / reps for k, v in surv.items()}}


def wf_drift_variance(N: int, gens: int, reps: int, rng: random.Random) -> list[dict]:
    """Allele-frequency variance under pure drift, vs the diffusion prediction."""
    out = []
    for g in (1, 2, 5, 10, 20):
        if g > gens:
            continue
        vs = []
        for _ in range(reps):
            p = 0.5
            for _ in range(g):
                p = sum(1 for _ in range(N) if rng.random() < p) / N
            vs.append((p - 0.5) ** 2)
        out.append({"generation": g,
                    "var_simulated": sum(vs) / len(vs),
                    "var_diffusion": 0.25 * (1 - (1 - 1 / N) ** g)})
    return out


# --------------------------------------------------------------------------- #
# K5  Λ-coalescent with multiple mergers
# --------------------------------------------------------------------------- #


def beta_beta(a: float, b: float) -> float:
    return math.exp(math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))


def lambda_beta(alpha: float, b: int, k: int) -> float:
    """lambda_{b,k} for Beta(2-alpha, alpha): B(k-a, b-k+a) / B(2-a, a)."""
    if k < 2 or k > b:
        return 0.0
    if k == b:
        # needs an atom at 1, which Beta(2-a, a) has only in the limit a -> 2
        num = beta_beta(b - alpha, alpha) if b - alpha > 0 else 0.0
    num = beta_beta(k - alpha, b - k + alpha)
    return num / beta_beta(2 - alpha, alpha)


def lambda_beta_numeric(alpha: float, b: int, k: int, panels: int = 20000) -> float:
    """Same quantity by numerical integration of the defining integral,

        lambda_{b,k} = int_0^1 x^{k-2}(1-x)^{b-k} * x^{1-a}(1-x)^{a-1}/B(2-a,a) dx,

    with the substitution x = u^m, m = ceil(1/(k-a)), which removes the
    integrable singularity at x = 0 (m(k-a) >= 1 keeps the integrand bounded).
    """
    m = max(1, (math.ceil(2 / (k - alpha)) + 1) if k - alpha > 0 else 1)
    norm = beta_beta(2 - alpha, alpha)

    def f(u: float) -> float:
        x = u ** m
        if x <= 0.0:
            return 0.0
        val = (x ** (k - alpha - 1)) * ((1 - x) ** (b - k + alpha - 1)) / norm
        return val * m * u ** (m - 1)

    h = 1.0 / panels
    tot = f(0.0) + f(1.0)
    for i in range(1, panels):
        tot += (4 if i % 2 else 2) * f(i * h)
    return tot * h / 3


def _log_term(alpha: float, b: int, k: int) -> float:
    """log( C(b,k) * lambda_{b,k} )  for the Beta(2-a, a) family, stable for huge b."""
    lg = math.lgamma
    return (lg(b + 1) - lg(k + 1) - lg(b - k + 1)
            + lg(k - alpha) + lg(b - k + alpha) - lg(b)
            - lg(2 - alpha) - lg(alpha))


def coalescent_g_b(alpha: float, b: int) -> tuple[float, list[float]]:
    """Total merger rate g_b = sum_k C(b,k) lambda_{b,k} and p_{b,k} (log-space)."""
    logs = [(-math.inf) if k < 2 else _log_term(alpha, b, k) for k in range(b + 1)]
    mx = max(logs)
    w = [0.0 if v == -math.inf else math.exp(v - mx) for v in logs]
    tot = sum(w)
    g = math.exp(mx) * tot
    return g, [wi / tot for wi in w]


def expected_tmrca_beta_series(alpha: float, n_max: int) -> list[float]:
    """Solve  t_b = 1/g_b + sum_k p_{b,k} t_{b-k+1},  t_1 = 0,  b <= n_max.

    (For Kingman p_{b,b-1} = 1 and this collapses to sum_b 1/g_b = 2(1-1/n).)
    """
    t = [0.0] * (n_max + 1)
    for b in range(2, n_max + 1):
        g, p = coalescent_g_b(alpha, b)
        t[b] = 1 / g + sum(p[k] * t[b - k + 1] for k in range(2, b + 1))
    return t


def expected_tmrca_beta(alpha: float, n: int) -> float:
    return expected_tmrca_beta_series(alpha, n)[n]


def simulate_beta_coalescent(alpha: float, n: int, rng: random.Random) -> dict:
    """Jump chain of the Beta(2-alpha, alpha) coalescent."""
    blocks = [frozenset([i]) for i in range(n)]
    t = 0.0
    mergers = []
    while len(blocks) > 1:
        b = len(blocks)
        g, p = coalescent_g_b(alpha, b)
        t += rng.expovariate(g)
        u, k = rng.random(), 2
        acc = 0.0
        for j in range(2, b + 1):
            acc += p[j]
            if u <= acc:
                k = j
                break
        idx = rng.sample(range(b), k)
        chosen = [blocks[i] for i in idx]
        new = frozenset().union(*chosen)
        blocks = [s for i, s in enumerate(blocks) if i not in idx] + [new]
        mergers.append(k)
    return {"tmrca": t, "merger_sizes": mergers}


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #


def summary(n: int = 12, reps: int = 3000, seed: int = 20261208) -> dict:
    rng = random.Random(seed)
    out: dict = {}

    # ---- K1 / K2 --------------------------------------------------------
    ex = exact_kingman(n)
    tot, tmrca, Li = 0.0, 0.0, {}
    sack = []
    for _ in range(reps):
        segs, t_mrca = kingman_tree(n, rng)
        st = tree_statistics(segs)
        tot += st["total_length"]
        tmrca += t_mrca
        for i, v in st["L_i"].items():
            Li[i] = Li.get(i, 0.0) + v
    out["kingman"] = {
        "n": n,
        "E_TMRCA_formula": ex["E_TMRCA"],
        "E_TMRCA_simulated": tmrca / reps,
        "E_total_length_formula": ex["E_total_length"],
        "E_total_length_simulated": tot / reps,
        "E_L_i_formula": ex["E_L_i"],
        "E_L_i_simulated": {i: Li.get(i, 0.0) / reps for i in range(1, n)},
    }
    theta = 3.0
    sfs = simulate_sfs(n, theta, 1500, rng)
    out["sfs"] = {
        "theta": theta,
        "E_xi_i_formula": {i: theta / i for i in range(1, n)},
        "E_xi_i_simulated": {i: sfs[i] for i in range(1, n)},
        "E_S_formula": theta * sum(1 / k for k in range(1, n)),
        "E_S_simulated": sum(sfs[1:n]),
        "E_pi_formula": theta,
        "E_pi_simulated": sum(i * (n - i) * sfs[i] for i in range(1, n))
                          / (n * (n - 1) / 2),
    }

    # ---- K3 : Yule ------------------------------------------------------
    ey = exact_yule(n)
    tot_y, tmrca_y, depth_sum = 0.0, 0.0, 0.0
    for _ in range(reps):
        segs, t_mrca = yule_tree(n, rng)
        tot_y += sum(l for _, l in segs)
        tmrca_y += t_mrca
    out["yule"] = {
        "n": n,
        "E_TMRCA_formula": ey["E_TMRCA"],
        "E_TMRCA_simulated": tmrca_y / reps,
        "E_total_length_formula": ey["E_total_length"],
        "E_total_length_simulated": tot_y / reps,
        "n_ranked_histories": ey["n_histories"],
        "sackin_enumerated": [yule_sackin_enumeration(m) for m in (3, 4, 5, 6)],
    }

    # ---- K4 : Wright–Fisher drift --------------------------------------
    N = 25
    out["wright_fisher"] = {
        "N": N,
        "theory": wf_two_lineage_theory(N),
        "simulated": wf_two_lineage_sim(N, 20000, rng),
        "drift_variance": wf_drift_variance(N, 20, 2000, rng),
    }

    # ---- K5 : Lambda-coalescents ---------------------------------------
    alpha = 1.5
    lam_check = [{"b": b, "k": k,
                  "closed_form": lambda_beta(alpha, b, k),
                  "numeric_integral": lambda_beta_numeric(alpha, b, k)}
                 for b, k in ((5, 2), (5, 3), (6, 4), (8, 2))]
    kingman_limit = [{"alpha": a,
                      "E_TMRCA_n12": expected_tmrca_beta(a, 12),
                      "E_TMRCA_n12_kingman": 2 * (1 - 1 / 12)}
                     for a in (1.1, 1.3, 1.5, 1.7, 1.9, 1.99, 1.999)]
    series = expected_tmrca_beta_series(alpha, 2000)
    king_series = [0.0, 0.0]
    for b in range(2, 2001):
        king_series.append(king_series[-1] + 2 / (b * (b - 1)))
    growth = [{"n": m, "E_TMRCA_beta": series[m], "E_TMRCA_kingman": king_series[m],
               "log_log_n": math.log(math.log(max(m, 3)))}
              for m in (10, 50, 200, 800, 2000)]
    sims = [simulate_beta_coalescent(alpha, 12, rng) for _ in range(2000)]
    out["lambda_coalescent"] = {
        "alpha": alpha,
        "lambda_closed_vs_integral": lam_check,
        "g_b": {b: coalescent_g_b(alpha, b)[0] for b in range(2, 13)},
        "merger_size_law_b12": coalescent_g_b(alpha, 12)[1],
        "E_TMRCA_n12_formula": expected_tmrca_beta(alpha, 12),
        "E_TMRCA_n12_simulated": sum(s["tmrca"] for s in sims) / len(sims),
        "mean_merger_size_simulated": sum(sum(s["merger_sizes"]) for s in sims)
                                      / sum(len(s["merger_sizes"]) for s in sims),
        "alpha_to_kingman": kingman_limit,
        "growth_vs_kingman": growth,
    }
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=2, ensure_ascii=False, default=str))
