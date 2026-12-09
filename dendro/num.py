"""Numeric kernel for the Dendro DSL: matrices, spectra, orbits.

Pure standard library.  Matrices are lists of lists of numbers (float or
``complex``); every routine works for complex matrices unless stated.
"""
from __future__ import annotations

import cmath
import math
from typing import Sequence

# 矩陣層共用一份實作（`dendro/exact.py`）：泛型，float／complex／Fraction 皆可。
from .exact import (mat_add, mat_mul, mat_scale, mat_sub,
                    mat_trace as trace, transpose)

Num = complex | float | int
Mat = list[list[Num]]
Vec = list[Num]


# --------------------------------------------------------------------------- #
# basic linear algebra
# --------------------------------------------------------------------------- #


def eye(n: int, dtype=float) -> Mat:
    return [[dtype(1) if i == j else dtype(0) for j in range(n)] for i in range(n)]


def zeros(r: int, c: int | None = None) -> Mat:
    c = r if c is None else c
    return [[0.0] * c for _ in range(r)]


def matvec(A: Mat, v: Vec) -> Vec:
    return [sum(a * x for a, x in zip(row, v)) for row in A]


def norm_fro(A: Mat) -> float:
    return math.sqrt(sum(abs(a) ** 2 for row in A for a in row))


def norm_inf(A: Mat) -> float:
    """Row-sum (infinity) induced norm."""
    return max(sum(abs(a) for a in row) for row in A)


def norm_1(A: Mat) -> float:
    return max(sum(abs(A[i][j]) for i in range(len(A))) for j in range(len(A[0])))


def norm2_vec(v: Vec) -> float:
    return math.sqrt(sum(abs(x) ** 2 for x in v))


def spectral_norm(A: Mat, iters: int = 300) -> float:
    """||A||_2 by power iteration on A^* A."""
    n = len(A[0])
    v = [1.0 / math.sqrt(n)] * n
    for _ in range(iters):
        w = matvec(A, v)
        u = [0j] * n
        # A^* w
        for i in range(len(A)):
            for j in range(n):
                u[j] += A[i][j].conjugate() * w[i]
        nv = norm2_vec(u)
        if nv == 0:
            return 0.0
        v = [x / nv for x in u]
    w = matvec(A, v)
    return norm2_vec(w)


# --------------------------------------------------------------------------- #
# characteristic polynomial: Faddeev–LeVerrier, then Durand–Kerner roots
# --------------------------------------------------------------------------- #


def charpoly(A: Mat) -> list[complex]:
    """Coefficients [1, c_{n-1}, ..., c_0] of det(λI − A)."""
    n = len(A)
    M = [[complex(A[i][j]) for j in range(n)] for i in range(n)]
    C = [[0j] * n for _ in range(n)]
    coeffs = [1 + 0j]
    Mk = [[complex(A[i][j]) for j in range(n)] for i in range(n)]
    for k in range(1, n + 1):
        if k > 1:
            Mk = mat_mul(A, [[Mk[i][j] + (coeffs[-1] if i == j else 0) for j in range(n)]
                             for i in range(n)])
        tr = trace(Mk)
        c = -tr / k
        coeffs.append(c)
    # coeffs = [1, c_{n-1}, ..., c_0]  (ascending powers reversed)
    return coeffs


def poly_eval(p: Sequence[complex], z: complex) -> complex:
    """p[0] is the leading coefficient."""
    out = 0j
    for c in p:
        out = out * z + c
    return out


def poly_roots(p: Sequence[complex], iters: int = 200, tol: float = 1e-13) -> list[complex]:
    """Durand–Kerner root finder (all roots of a degree-n polynomial)."""
    p = [complex(c) for c in p]
    while len(p) > 1 and abs(p[0]) < 1e-300:
        p.pop(0)
    n = len(p) - 1
    if n <= 0:
        return []
    # monic normalisation
    lead = p[0]
    p = [c / lead for c in p]
    R = 1 + max(abs(c) for c in p[1:])
    roots = [R * cmath.exp(2j * math.pi * k / n) * 0.5 + 0.1 for k in range(n)]
    for _ in range(iters):
        delta = 0.0
        for i in range(n):
            num = poly_eval(p, roots[i])
            den = 1 + 0j
            for j in range(n):
                if i != j:
                    den *= (roots[i] - roots[j])
            if abs(den) < 1e-300:
                den = 1e-300
            step = num / den
            roots[i] -= step
            delta = max(delta, abs(step))
        if delta < tol:
            break
    return sorted(roots, key=lambda z: (round(z.real, 10), round(z.imag, 10)))


def eigvals(A: Mat) -> list[complex]:
    roots = poly_roots(charpoly(A))
    return sorted(roots, key=lambda z: -abs(z))


def spectral_radius(A: Mat) -> float:
    vals = eigvals(A)
    return max((abs(z) for z in vals), default=0.0)


def fit_growth_rate(seq: Sequence[float]) -> float:
    """Least-squares slope of log|seq| against t (rate per step)."""
    pts = [(t, math.log(x)) for t, x in enumerate(seq) if x > 0 and math.isfinite(x)]
    if len(pts) < 2:
        return float("nan")
    n = len(pts)
    sx = sum(t for t, _ in pts)
    sy = sum(y for _, y in pts)
    sxx = sum(t * t for t, _ in pts)
    sxy = sum(t * y for t, y in pts)
    den = n * sxx - sx * sx
    return (n * sxy - sx * sy) / den if den else float("nan")


def companion(coeffs: Sequence[float]) -> Mat:
    """Companion matrix of x^d + c_{d-1}x^{d-1} + ... + c_0, given ascending c."""
    d = len(coeffs)                          # coeffs = [c0, c1, ..., c_{d-1}], d entries
    C = zeros(d)
    for j in range(d - 1):
        C[j][j + 1] = 1.0
    for i in range(d):
        C[d - 1][i] = -coeffs[i]
    return C


def jacobi_eigen(S: Mat, sweeps: int = 200, tol: float = 1e-14
                 ) -> tuple[list[float], list[list[float]]]:
    """Eigen-decomposition of a real symmetric matrix (cyclic Jacobi)."""
    n = len(S)
    A = [[float(S[i][j]) for j in range(n)] for i in range(n)]
    V = eye(n)
    for _ in range(sweeps):
        off = math.sqrt(sum(A[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(A[p][q]) < 1e-18:
                    continue
                theta = (A[q][q] - A[p][p]) / (2 * A[p][q])
                t = (1 if theta >= 0 else -1) / (abs(theta) + math.sqrt(theta * theta + 1))
                c = 1 / math.sqrt(t * t + 1)
                s = t * c
                for k in range(n):
                    akp, akq = A[k][p], A[k][q]
                    A[k][p], A[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(n):
                    apk, aqk = A[p][k], A[q][k]
                    A[p][k], A[q][k] = c * apk - s * aqk, s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = V[k][p], V[k][q]
                    V[k][p], V[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    return [A[i][i] for i in range(n)], V


def random_mat(n: int, m: int, scale: float, rng) -> Mat:
    return [[rng.gauss(0, scale) for _ in range(m)] for _ in range(n)]


def block_lower_triangular(blocks: Sequence[Mat], coupling: Sequence[tuple[int, int, Mat]]
                           ) -> Mat:
    """Assemble a block matrix from diagonal blocks plus (i, j, C) coupling blocks."""
    sizes = [len(B) for B in blocks]
    offs = [0]
    for s in sizes:
        offs.append(offs[-1] + s)
    N = offs[-1]
    M = zeros(N)
    for i, B in enumerate(blocks):
        for r in range(len(B)):
            for c in range(len(B)):
                M[offs[i] + r][offs[i] + c] = B[r][c]
    for i, j, C in coupling:
        for r in range(len(C)):
            for c in range(len(C[0])):
                M[offs[i] + r][offs[j] + c] += C[r][c]
    return M


# --------------------------------------------------------------------------- #
# shared linear-algebra helpers (used by the topic modules and the interpreter)
# --------------------------------------------------------------------------- #


def inv(A: Mat) -> Mat:
    """Inverse by Gauss-Jordan (float arithmetic)."""
    n = len(A)
    M = [[float(A[i][j]) for j in range(n)] + [1.0 if i == j else 0.0 for j in range(n)]
         for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-14:
            raise ZeroDivisionError("singular matrix")
        M[c], M[piv] = M[piv], M[c]
        f = M[c][c]
        M[c] = [x / f for x in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                g = M[r][c]
                M[r] = [a - g * b for a, b in zip(M[r], M[c])]
    return [row[n:] for row in M]


def inv2(A: Mat) -> Mat:
    """Closed-form 2x2 inverse."""
    (a, b), (c, d) = A
    det = a * d - b * c
    return [[d / det, -b / det], [-c / det, a / det]]


def matpow(A: Mat, k: int) -> Mat:
    out = eye(len(A))
    for _ in range(int(k)):
        out = mat_mul(out, A)
    return out


def scale_to_radius(A: Mat, target: float) -> Mat:
    r = spectral_radius(A)
    return mat_scale(A, target / r) if r else A


def unit(v: Vec) -> Vec:
    n = math.sqrt(sum(abs(z) ** 2 for z in v))
    return [z / n for z in v]


def nullvec(A: Mat, lam: complex) -> Vec:
    """A right eigenvector of A for the eigenvalue lam (cofactor expansion)."""
    n = len(A)
    M = [[complex(A[i][j]) - (lam if i == j else 0) for j in range(n)] for i in range(n)]
    if n == 2:
        a, b = M[0][0], M[0][1]
        return [b, -a] if abs(b) > abs(a) else [M[1][1], -M[1][0]]
    best = None
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            v = []
            for c in range(n):
                cols = [x for x in range(n) if x != c]
                det = M[i][cols[0]] * M[j][cols[1]] - M[i][cols[1]] * M[j][cols[0]]
                v.append(((-1) ** (i + j + c)) * det)
            if v and max(abs(z) for z in v) > 1e-12:
                if best is None or max(abs(z) for z in v) > max(abs(z) for z in best):
                    best = v
    return best or [0j] * n


def eigen_rows(A: Mat) -> list[dict]:
    """[(lambda, right vec, left vec, kappa, c)] with unit eigenvectors.

    kappa = 1/|y^T x| is the condition number of the eigenvalue, and
    |Re lam| * |y^T x| is the distance to instability contributed by that mode.
    """
    n = len(A)
    rows = []

    def real_unit(v):
        z = unit(v)
        # phase-fix so the first non-zero entry is real and positive
        for c in z:
            if abs(c) > 1e-12:
                ph = c / abs(c)
                return [w / ph for w in z]
        return z

    for lam in eigvals(A):
        x = real_unit(nullvec(A, lam))
        y = real_unit(nullvec(transpose(A), lam))
        c = sum(y[i].conjugate() * x[i] for i in range(n))
        if abs(c) < 1e-14:
            continue
        rows.append({"lambda": lam, "x": x, "y": y, "c": c,
                     "kappa": 1.0 / abs(c),
                     "dist_inst": abs(lam.real) * abs(c)})
    return rows


def kappa_eig(A: Mat, lam: complex) -> float:
    """Condition number of the eigenvalue of A nearest to lam.

    lam *selects* a mode: the nearest eigenvalue is used whenever it is within
    1e-2 (relative), so callers may quote a 3-decimal eigenvalue; anything
    further away is rejected as a typo rather than silently snapped.
    """
    rows = eigen_rows(A)
    if not rows:
        return float("inf")
    best = min(rows, key=lambda r: abs(r["lambda"] - lam))
    scale = max(1.0, abs(best["lambda"]))
    if abs(best["lambda"] - lam) > 1e-2 * scale:
        raise ValueError("lam=%r is not an eigenvalue of A" % (lam,))
    return best["kappa"]


def dist_to_instability(A: Mat) -> float:
    rows = eigen_rows(A)
    return min(r["dist_inst"] for r in rows) if rows else float("inf")


def qr_normalise(A: Mat) -> Mat:
    """Orthonormalise the columns of A (Gram-Schmidt)."""
    n = len(A)
    cols = [[A[i][j] for i in range(n)] for j in range(n)]
    out = []
    for c in cols:
        v = list(c)
        for u in out:
            d = sum(u[i] * v[i] for i in range(n))
            v = [v[i] - d * u[i] for i in range(n)]
        nrm = math.sqrt(sum(x * x for x in v))
        out.append([x / nrm for x in v])
    return [[out[j][i] for j in range(n)] for i in range(n)]


def lin_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return num / den


def loglog_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    return lin_slope([math.log(x) for x in xs], [math.log(y) for y in ys])


def entropy(weights: Sequence[float]) -> float:
    """Shannon entropy (nats) of a non-negative weight vector."""
    tot = sum(weights)
    if tot <= 0:
        return 0.0
    return -sum((w / tot) * math.log(w / tot) for w in weights if w > 0)
