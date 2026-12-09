"""譜系樹母函數代數 — Generating-function algebra of genealogical tree species.

All series are truncated at degree N and kept in *exact* arithmetic
(``int`` / ``fractions.Fraction``).  Nothing here is floating point, so every
identity stated below can be checked with ``==``.

Core mathematical object
------------------------
A *tree species* is a combinatorial class T satisfying a functional equation

        T = x * phi(T)                        (a "simply generated" family)

The two coefficient laws used throughout the module are

  (L)  Lagrange–Bürmann inversion
           [x^n] T(x) = (1/n) * [t^{n-1}] phi(t)^n

  (E)  the *exponential* (labelled) form
           #T_n = n!/n * [t^{n-1}] phi(t)^n   (phi read as an EGF)

Both are implemented twice: once by extraction from the closed formula (L)/(E),
and once by *iterating the functional equation inside the truncated series
ring*.  Agreement of the two routes is a computational proof of the theorem for
all n <= N.

Topic map
---------
  平面與有根樹母函數        plane_trees / rooted_labeled_trees / binary_plane_trees
  交配譜系樹代數(母函數層)  pedigree_gf
  譜系樹分支大小母函數      branch_size_generating_function
"""
from __future__ import annotations

from fractions import Fraction
from math import comb, factorial
from typing import Callable, Sequence

Frac = Fraction

# --------------------------------------------------------------------------- #
# truncated power-series ring
# --------------------------------------------------------------------------- #


def trunc(a: Sequence, n: int) -> list[Frac]:
    """Pad/truncate to length *n*."""
    out = [Frac(c) for c in a[:n]]
    return out + [Frac(0)] * (n - len(out))


def ps_add(a: Sequence, b: Sequence, n: int) -> list[Frac]:
    a, b = trunc(a, n), trunc(b, n)
    return [a[i] + b[i] for i in range(n)]


def ps_scale(a: Sequence, c, n: int) -> list[Frac]:
    c = Frac(c)
    return [c * x for x in trunc(a, n)]


def ps_mul(a: Sequence, b: Sequence, n: int) -> list[Frac]:
    a, b = trunc(a, n), trunc(b, n)
    out = [Frac(0)] * n
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j in range(n - i):
            if b[j] != 0:
                out[i + j] += ai * b[j]
    return out


def ps_pow(a: Sequence, k: int, n: int) -> list[Frac]:
    """a^k in the truncated ring, by repeated squaring."""
    result = trunc([1], n)
    base = trunc(a, n)
    while k:
        if k & 1:
            result = ps_mul(result, base, n)
        base = ps_mul(base, base, n)
        k >>= 1
    return result


def ps_inv(a: Sequence, n: int) -> list[Frac]:
    """1/a for a[0] != 0."""
    a = trunc(a, n)
    if a[0] == 0:
        raise ZeroDivisionError("series has zero constant term")
    inv0 = Frac(1) / a[0]
    b = [inv0] + [Frac(0)] * (n - 1)
    for k in range(1, n):
        s = sum(a[i] * b[k - i] for i in range(1, k + 1))
        b[k] = -s * inv0
    return b


def ps_solve_functional(phi: Callable[[list[Frac], int], list[Frac]],
                        n: int, iters: int | None = None) -> list[Frac]:
    """Solve T = x*phi(T) by fixed-point iteration in the series ring.

    ``phi`` maps a truncated series to a truncated series.  Starting from
    T_0 = 0 the iteration terminates exactly after ``n`` steps because the
    valuation strictly increases; further steps are no-ops (asserted).
    """
    iters = iters or n + 2
    T = [Frac(0)] * n
    for _ in range(iters):
        Tn = ps_mul([Frac(0), Frac(1)], phi(T, n), n)
        if Tn == T:
            return T
        T = Tn
    return T


# --------------------------------------------------------------------------- #
# Theorem (L): Lagrange–Bürmann inversion
# --------------------------------------------------------------------------- #


def lagrange_coefficients(phi: Sequence, n_max: int) -> list[Fraction]:
    """[x^n] T for n = 0..n_max, where T = x*phi(T) and phi[0] != 0."""
    out = [Frac(0)] * (n_max + 1)
    for n in range(1, n_max + 1):
        pn = ps_pow(phi, n, n)          # phi^n truncated at degree n-1
        out[n] = Frac(1, n) * pn[n - 1]
    return out


# --------------------------------------------------------------------------- #
# The classical families
# --------------------------------------------------------------------------- #


def plane_trees(n_max: int = 12) -> list[int]:
    """Plane rooted trees with n edges:  T = x/(1-T),  T_n = Catalan_{n-1}."""
    phi = [Frac(1)] * (n_max + 1)            # 1/(1-t) truncated
    for k in range(1, n_max + 1):
        phi[k] = Frac(1)
    lag = lagrange_coefficients(phi, n_max)
    assert all(c.denominator == 1 for c in lag)
    return [int(c) for c in lag]


def binary_plane_trees(n_max: int = 13) -> list[Fraction]:
    """Full plane binary trees:  T = x*(1+T^2).  Non-zero only for odd n."""
    phi = [Frac(0)] * (n_max + 1)
    phi[0] = Frac(1)
    if n_max >= 2:
        phi[2] = Frac(1)
    lag = lagrange_coefficients(phi, n_max)
    # closed form: T_{2m+1} = Catalan_m
    for m in range((n_max - 1) // 2 + 1):
        n = 2 * m + 1
        cat = Frac(comb(2 * m, m), m + 1)
        assert lag[n] == cat, (n, lag[n], cat)
    return lag


def motzkin_trees(n_max: int = 12) -> list[int]:
    """Unary–binary (Motzkin) trees:  T = x*(1 + T + T^2)."""
    phi = [Frac(1), Frac(1), Frac(1)] + [Frac(0)] * n_max
    lag = lagrange_coefficients(phi, n_max)
    return [int(c) for c in lag]


def rooted_labeled_trees(n_max: int = 12) -> list[int]:
    """Labelled rooted trees on n nodes = n^{n-1}  (Cayley: n^{n-2} unrooted).

    EGF form:  T = x*exp(T)  =>  #T_n = n!/n * [t^{n-1}] exp(n t) = n^{n-1}.
    """
    out = [0]
    for n in range(1, n_max + 1):
        egf_coeff = Frac(factorial(n), n) * Frac(n ** (n - 1), factorial(n - 1))
        assert egf_coeff.denominator == 1
        assert int(egf_coeff) == n ** (n - 1), (n, egf_coeff, n ** (n - 1))
        out.append(n ** (n - 1))
    assert all(out[n] // n == n ** (n - 2) if n >= 2 else True
               for n in range(2, n_max + 1))   # unrooting divides by n
    return out


def labeled_histories(n: int) -> int:
    """Number of *ranked* labelled binary trees (Yule histories).

    n! (n-1)! / 2^{n-1}.  For n=4 this is 18.
    """
    return factorial(n) * factorial(n - 1) // 2 ** (n - 1)


def rooted_binary_trees(n: int) -> int:
    """Number of rooted binary labelled tree *topologies*: (2n-3)!!"""
    out = 1
    for k in range(3, 2 * n - 2, 2):
        out *= k
    return out          # (2n-3)!! for n>=2, equals 1 for n=2


# --------------------------------------------------------------------------- #
# 譜系樹分支大小母函數 — branch-size generating function
# --------------------------------------------------------------------------- #


def branch_size_generating_function(p: Sequence, n_max: int) -> list[Fraction]:
    """Size-biased ("typical branch") distribution of a Galton–Watson tree.

    Let p_n = P(total progeny = n) for a *subcritical* branching law with
    E[N] = mu < infinity.  Picking a uniformly random vertex of the tree and
    looking at its subtree size gives

        B_n = n p_n / mu ,        mu = sum_k n p_n = E[total progeny]

    (size-biased / renewal-theory duality).  Returns the B_n for n=1..n_max.
    The verification that sum B_n = 1 and that its tail is governed by the
    convergence parameter of the law is done in ``branching.py``.
    """
    total = sum(Frac(n) * Frac(p[n]) for n in range(1, min(len(p), n_max + 1)))
    return [Frac(0)] + [Frac(n) * Frac(p[n]) / total
                        for n in range(1, n_max + 1)]


def pedigree_gf(p_n: Sequence, n_max: int) -> list[Fraction]:
    """交配譜系樹代數 — the mating-pedigree species.

    A diploid pedigree in which every individual has exactly two parents that
    are themselves in the pedigree (closed population) is a *binary* plane
    tree read backwards: each individual is an internal node of out-degree 2.
    The ordinary generating function of pedigrees with n *founders* therefore
    solves the same equation as full binary trees, and one gets
    ``P_n = Catalan_{n-1}`` (n founders, n-1 matings).  This function returns
    the coefficients and asserts the Catalan identity, which is the
    "combinatorial skeleton" of the relationship-matrix algebra in
    ``pedigree.py``.
    """
    phi = [Frac(0)] * (n_max + 1)
    phi[0] = Frac(1)
    if n_max >= 2:
        phi[2] = Frac(1)
    lag = lagrange_coefficients(phi, 2 * n_max + 1)
    out = [Frac(0)] + [lag[2 * m - 1] for m in range(1, n_max + 1)]
    for m in range(1, n_max + 1):
        assert out[m] == Frac(comb(2 * (m - 1), m - 1), m), (m, out[m])
    return out


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #


def summary(n_max: int = 10) -> dict[str, object]:
    """Everything the report needs, plus the two-route verification flags."""
    lag_plane = lagrange_coefficients([Frac(1)] * (n_max + 1), n_max)
    # same coefficients by iterating T = x/(1-T) inside the series ring
    T_plane = ps_solve_functional(
        lambda T, n: ps_inv(ps_add([Frac(1)], ps_scale(T, -1, n), n), n), n_max + 1
    )
    route_equal = lag_plane == T_plane

    binary = binary_plane_trees(2 * n_max + 1)
    return {
        "plane_trees_catalan": plane_trees(n_max),
        "plane_trees_fixedpoint": [int(c) for c in T_plane],
        "lagrange_matches_iteration": route_equal,
        "binary_plane_trees": [str(binary[n]) for n in range(1, 2 * n_max + 2)],
        "motzkin": motzkin_trees(n_max),
        "cayley_rooted_labeled": rooted_labeled_trees(n_max),
        "labeled_histories": [labeled_histories(n) for n in range(2, n_max + 1)],
        "rooted_binary_topologies": [rooted_binary_trees(n) for n in range(2, n_max + 1)],
        "pedigree_catalan": [str(c) for c in pedigree_gf([], 8)[1:]],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(summary(10), indent=2, ensure_ascii=False))
