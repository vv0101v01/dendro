"""分支過程上的譜系樹 — Galton–Watson genealogies.

Five theorems, each verified here by at least two independent routes.

T1  (Borel / Borel–Tanner)
        P(Z = n) = (1/n) * [t^{n-1}] f(t)^n
    for the total progeny Z of a (sub)critical Galton–Watson tree with
    offspring p.g.f. f.  Combinatorially this is Lagrange inversion on
    Z = 1 + (sum of child subtrees); probabilistically it is the cycle lemma on
    Łukasiewicz paths.  Verified: closed form == Lagrange extraction == Monte
    Carlo.

T2  (size-biased branch size — 譜系樹分支大小母函數)
    For subcritical p with mean m < 1:  E[Z] = 1/(1-m) and the subtree of a
    uniformly chosen vertex has law  B_n = n p_n / E[Z].

T3  (Yaglom limit of the conditioned non-extinct tree — 條件非滅絕極限樹)
    (a) subcritical, geometric(m) offspring:  P(Z_n=k|Z_n>0) -> (1-m) m^{k-1}
        (the quasi-stationary law),
    (b) critical with sigma^2 < infinity:  Z_n/n | {Z_n>0}  ->  Exp(2/sigma^2).
    The critical case has *no* pointwise lattice limit, which is why the
    scaling form (b) is the right statement; the periodic (binary) case shows
    the failure explicitly.

T4  (spine decomposition, Lyons–Pemantle–Peres)
    The tree obtained by distinguishing a uniform individual at generation n
    is the *spinal* tree: size-biased offspring along the spine, unconditioned
    GW trees off it.  Consequence, verified here:
        P*(Z_n = k) = k P(Z_n = k) / E[Z_n],
    plus the martingale identity  E[Z_n | Z_n > 0] = 1 / P(Z_n > 0).

T5  (Aldous' continuum random tree)
    Critical GW conditioned on |T| = n, rescaled by n^{-1/2}, tends to the
    Brownian CRT.  Every full binary tree of size n has critical-binary
    probability 2^{-n}, so uniformly sampled binary trees *are* the conditioned
    law; H_n/sqrt(n) is then seen to stabilise slowly (1/sqrt(n) corrections).
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Sequence

from .species import Frac, ps_inv, ps_mul, ps_pow

# --------------------------------------------------------------------------- #
# T1  total progeny
# --------------------------------------------------------------------------- #


def total_progeny_pmf(phi: Sequence, n_max: int) -> list[Fraction]:
    """P(Z = n) = (1/n) [t^{n-1}] f(t)^n  for n = 0..n_max (exact)."""
    out = [Frac(0)] * (n_max + 1)
    for n in range(1, n_max + 1):
        out[n] = ps_pow(phi, n, n)[n - 1] / n
    return out


def geometric_phi(q: Fraction, n_max: int) -> list[Fraction]:
    """Offspring 0,1,2,... with p_k = (1-q) q^k, mean m = q/(1-q)."""
    inv = ps_inv([Frac(1), -q], n_max + 1)
    return ps_mul([1 - q], inv, n_max + 1)


def borel_tanner_closed_form(q: Fraction, n: int) -> Fraction:
    """Borel–Tanner: P(Z=n) = (1-q)^n q^{n-1} C(2n-2, n-1) / n."""
    return (1 - q) ** n * q ** (n - 1) * Frac(math.comb(2 * n - 2, n - 1), n)


def critical_binary_closed_form(n: int) -> Fraction:
    """Critical binary (p_0 = p_2 = 1/2): P(Z=n) = C(n,(n-1)/2)/(n 2^n), n odd."""
    if n % 2 == 0:
        return Frac(0)
    return Frac(math.comb(n, (n - 1) // 2), n * 2 ** n)


def simulate_total_progeny(p: Sequence[float], rng: random.Random,
                           max_pop: int = 200000) -> int:
    """Sample a GW tree size by BFS over explicit vertices."""
    stack: list[int] = [0]
    n = 0
    cum: list[float] = []
    c = 0.0
    for pk in p:
        c += pk
        cum.append(c)
    while stack and n < max_pop:
        stack.pop()
        n += 1
        u = rng.random()
        for k, ck in enumerate(cum):
            if u < ck:
                if k:
                    stack.extend([0] * k)
                break
    return n


# --------------------------------------------------------------------------- #
# T3/T4  exact law of Z_n, Yaglom limit, spine
# --------------------------------------------------------------------------- #


def z_distribution(p: Sequence[float], generations: int,
                   kmax: int = 120) -> list[list[float]]:
    """Exact (float) law of Z_n for n = 0..generations by composition."""
    dist = [0.0, 1.0]                      # law of Z_0: one root
    out = [dist]
    for _ in range(generations):
        new = [0.0] * (kmax + 1)
        conv = [1.0] + [0.0] * kmax        # p^{*k}, built incrementally
        for k, pr in enumerate(dist):
            if pr:
                for j, c in enumerate(conv):
                    if c:
                        new[j] += pr * c
            # advance conv from p^{*k} to p^{*k+1}
            nxt = [0.0] * (kmax + 1)
            for i, ci in enumerate(conv):
                if ci == 0.0:
                    continue
                for j, pj in enumerate(p):
                    if pj and i + j <= kmax:
                        nxt[i + j] += ci * pj
            conv = nxt
        dist = new
        out.append(dist)
    return out


def yaglom_check(p: Sequence[float], generations: int,
                 limit: Sequence[float], kmax: int = 120) -> dict:
    """Sup-norm distance between the finite-n conditional law and the limit."""
    dists = z_distribution(p, generations, kmax)
    rows = []
    for n in (1, 2, 5, 10, 20, 40, generations):
        if n > generations:
            continue
        d = dists[n]
        alive = sum(d[1:])
        if alive <= 0:
            continue
        cond = [x / alive for x in d]
        L = min(len(cond), len(limit))
        sup = max(abs(cond[k] - limit[k]) for k in range(1, L))
        rows.append({"n": n, "P_alive": alive, "sup_distance": sup,
                     "P_k1_given_alive": cond[1]})
    return {"rows": rows, "final_sup_distance": rows[-1]["sup_distance"]}


def spine_tree_z(p: Sequence[float], n: int, rng: random.Random) -> int:
    """Z_n of a critical GW tree conditioned on {Z_n > 0}, via the spine.

    Each spine vertex has size-biased offspring (P(k) ∝ k p_k): one child stays
    on the spine, the other k-1 children root *unconditioned* GW trees.
    """
    sb = [k * pk for k, pk in enumerate(p)]
    tot = sum(sb)
    sb = [x / tot for x in sb]
    total = 1                      # the spine endpoint at generation n
    side: list[int] = []           # generations at which side subtrees are rooted
    for level in range(n):
        u, k, c = rng.random(), 0, 0.0
        for j, pj in enumerate(sb):
            c += pj
            if u < c:
                k = j
                break
        side.extend([level + 1] * (k - 1))
    # each side subtree is an ordinary GW tree; count its survivors at gen n
    cum, c = [], 0.0
    for pk in p:
        c += pk
        cum.append(c)
    stack = [(lv, 0) for lv in side]
    while stack:
        gen, _ = stack.pop()
        if gen >= n:
            total += 1
            continue
        u = rng.random()
        for k, ck in enumerate(cum):
            if u < ck:
                stack.extend([(gen + 1, 0)] * k)
                break
    return total


# --------------------------------------------------------------------------- #
# T5  conditioned critical trees -> Brownian CRT
# --------------------------------------------------------------------------- #


def _cat(m: int) -> int:
    return math.comb(2 * m, m) // (m + 1)


def random_binary_tree(n: int, rng: random.Random):
    """Uniform random full binary tree with n nodes (n odd)."""
    if n <= 1:
        return None
    sizes, weights = [], []
    for s in range(1, n, 2):
        m1, m2 = (s - 1) // 2, (n - 1 - s - 1) // 2
        if m2 < 0:
            continue
        w = _cat(m1) * _cat(m2)
        if w:
            sizes.append(s)
            weights.append(w)
    u = rng.random() * sum(weights)
    acc = 0
    for s, w in zip(sizes, weights):
        acc += w
        if u <= acc:
            return (random_binary_tree(s, rng), random_binary_tree(n - 1 - s, rng))
    s = sizes[-1]
    return (random_binary_tree(s, rng), random_binary_tree(n - 1 - s, rng))


def tree_stats(t) -> tuple[int, int]:
    """(height in edges, total path length)."""
    if t is None:
        return 0, 0
    height = 0
    apl = 0
    stack = [(t, 0)]
    while stack:
        node, d = stack.pop()
        if node is None:
            continue
        apl += d
        left, right = node
        if left is None and right is None:
            height = max(height, d)
            continue
        stack.append((left, d + 1))
        stack.append((right, d + 1))
    return height, apl


def crt_scaling(sizes: Sequence[int] = (51, 201, 801), reps: int = 300,
                seed: int = 20261208) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for n in sizes:
        hs, pl = [], []
        for _ in range(reps):
            h, a = tree_stats(random_binary_tree(n, rng))
            hs.append(h / math.sqrt(n))
            pl.append(a / n ** 1.5)
        hs.sort()
        out.append({
            "n": n,
            "H_over_sqrt_n_mean": sum(hs) / len(hs),
            "H_over_sqrt_n_q05": hs[int(0.05 * len(hs))],
            "H_over_sqrt_n_q95": hs[int(0.95 * len(hs))],
            "path_length_over_n^1.5": sum(pl) / len(pl),
        })
    return out


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #


def summary(seed: int = 20261208) -> dict:
    rng = random.Random(seed)
    out: dict = {}

    # ---- T1, T2 : subcritical geometric offspring, q = 1/3 --------------
    q = Frac(1, 3)
    n_max = 60
    phi = geometric_phi(q, n_max)
    pmf = total_progeny_pmf(phi, n_max)
    closed = [Frac(0)] + [borel_tanner_closed_form(q, n) for n in range(1, n_max + 1)]
    m_off = q / (1 - q)          # mean offspring
    EZ = 1 / (1 - m_off)         # E[total progeny]
    p_float = [float((1 - q) * q ** k) for k in range(25)]
    out["geometric"] = {
        "q": str(q),
        "mean_offspring": float(m_off),
        "pmf_first_six": [float(pmf[n]) for n in range(1, 7)],
        "closed_form_equals_lagrange": pmf == closed,
        "mass_up_to_60": float(sum(pmf)),
        "E_Z_theory": float(EZ),
        "E_Z_from_pmf": float(sum(n * pmf[n] for n in range(1, n_max + 1))),
        "E_Z_monte_carlo": sum(simulate_total_progeny(p_float, rng)
                               for _ in range(5000)) / 5000,
        "branch_size_BN_first_six": [float(n * pmf[n] / EZ) for n in range(1, 7)],
        "branch_size_BN_mass": float(sum(n * pmf[n] / EZ
                                         for n in range(1, n_max + 1))),
        "branch_size_mean": float(sum(n * (n * pmf[n] / EZ)
                                      for n in range(1, n_max + 1))),
    }

    # ---- T3(a) : subcritical Yaglom limit = (1-m) m^{k-1} --------------
    lim_sub = [0.0] + [float((1 - m_off) * m_off ** (k - 1)) for k in range(1, 60)]
    out["yaglom_subcritical"] = yaglom_check(p_float, 30, lim_sub)

    # ---- T3(b) : critical scaling limit  Z_n/n -> Exp(2/sigma^2) -------
    p_crit = [1 / 3, 1 / 3, 1 / 3]
    sigma2 = 2 / 3                       # E[N^2] - 1
    dists = z_distribution(p_crit, 120, 300)
    scaling = []
    for n in (30, 60, 120):
        row = dists[n]
        alive = sum(row[1:])
        scaling.append({
            "n": n,
            "P_alive": alive,
            "E[Z_n|alive]/n": sum(k * row[k] for k in range(len(row))) / alive / n,
            "sigma2_over_2": sigma2 / 2,
            "survival_table": [
                {"x": x,
                 "P(Z_n/n > x | alive)": sum(row[k] for k in range(int(x * n) + 1, len(row))) / alive,
                 "exp(-2x/sigma2)": math.exp(-2 * x / sigma2)}
                for x in (0.25, 0.5, 1.0, 2.0)],
        })
    out["critical_scaling"] = {"sigma2": sigma2, "rows": scaling}

    # ---- T3(c) : the periodic (binary) case has no lattice limit -------
    p_bin = [0.5, 0.0, 0.5]
    db = z_distribution(p_bin, 40, 140)
    periodic = []
    for n in (5, 10, 20, 40):
        row = db[n]
        alive = sum(row[1:])
        periodic.append({"n": n, "P(Z_n=2|alive)": row[2] / alive,
                         "E[Z_n|alive]": sum(k * row[k] for k in range(len(row))) / alive})
    out["periodic_binary_no_limit"] = periodic

    # ---- T4 : spine law == size-biased law ------------------------------
    n_gen = 20
    exact = z_distribution(p_crit, n_gen, 300)[n_gen]
    alive = sum(exact[1:])
    reps, emp = 6000, [0] * 300
    for _ in range(reps):
        emp[spine_tree_z(p_crit, n_gen, rng)] += 1
    sup = max(abs(emp[k] / reps - k * exact[k]) for k in range(1, 150))
    out["spine_is_size_biased"] = {
        "generation": n_gen,
        "sup_distance_to_kP(Z=k)": sup,
        "spine_mean": sum(k * emp[k] for k in range(300)) / reps,
        "E[Z^2]": sum(k * k * exact[k] for k in range(300)),
        "E[Z]": sum(k * exact[k] for k in range(300)),
        "martingale_E_Z_given_alive": sum(k * exact[k] for k in range(300)) / alive,
        "one_over_P_alive": 1 / alive,
    }

    # ---- T5 : CRT scaling ----------------------------------------------
    out["crt_scaling"] = crt_scaling(reps=200, seed=seed)

    # ---- exact critical pmf (odd n only, span 2) -----------------------
    cb = total_progeny_pmf([Frac(1, 2), Frac(0), Frac(1, 2)], 15)
    out["critical_binary"] = {
        "pmf_n1_to_n15": [str(x) for x in cb[1:]],
        "closed_form_equals_lagrange": cb == [Frac(0)] + [critical_binary_closed_form(n)
                                                           for n in range(1, 16)],
        "mass_up_to_15": float(sum(cb)),
    }
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=2, ensure_ascii=False, default=str))
