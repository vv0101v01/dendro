"""全專案唯一的（精確）線性代數實作。

先前 `dendro/num.py`、`dendro/topics5.py`、`dendro/interp.py`、`dendro/topics6.py`、
`pedigree_algebra/pedigree.py` 各有一份行列式／逆矩陣／Gauss 消去，行為略有出入
（容差、回傳型別）。這裡收攏成**一份泛型實作**：元素只要支援 `+ - * /` 與 `abs`
（`Fraction`、`int`、`float`、`complex` 皆可），因此精確與浮點兩條路徑共用同一段程式。

對外 API（名稱沿用第六輪的用法，故呼叫端不必改）：

    eye/mat_id, mat_mul, mat_add, mat_sub, mat_scale, trace/mat_trace,
    transpose, is_zero/mat_is_zero, det, solve, inv/mat_inv,
    charpoly_faddeev, charpoly_from_roots/charpoly_triangular, mat_pow_trace
"""
from __future__ import annotations

from fractions import Fraction

F = Fraction


def mat_id(n: int):
    """n×n 單位矩陣（Fraction）。"""
    return [[F(int(i == j)) for j in range(n)] for i in range(n)]


def eye(n: int):
    """`mat_id` 的別名。"""
    return mat_id(n)


def mat_mul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    out = [[None] * p for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        row = out[i]
        for j in range(p):
            s = Ai[0] * B[0][j]
            for k in range(1, m):
                s = s + Ai[k] * B[k][j]
            row[j] = s
    return out


def mat_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_scale(A, c):
    if isinstance(c, float):
        return [[x * c for x in row] for row in A]
    c = F(c)
    return [[x * c for x in row] for row in A]


def transpose(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def mat_trace(A):
    n = min(len(A), len(A[0]))
    s = A[0][0]
    for i in range(1, n):
        s = s + A[i][i]
    return s


def trace(A):
    return mat_trace(A)


def mat_is_zero(A) -> bool:
    return all(x == 0 for row in A for x in row)


def is_zero(A) -> bool:
    return mat_is_zero(A)


def _zero_like(A):
    return 0.0 if isinstance(A[0][0], float) else (0j if isinstance(A[0][0], complex) else F(0))


def det(A, tol: float | None = None):
    """高斯消去（部分主元）求行列式。

    `tol` 給定時，主元絕對值小於 `tol` 視為奇異並回傳 0（沿用浮點呼叫端的語義）。
    """
    n = len(A)
    M = [list(row) for row in A]
    zero = _zero_like(A)
    d = 1 if not isinstance(zero, (float, complex)) else (1.0 if isinstance(zero, float) else 1 + 0j)
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if tol is not None and abs(M[piv][c]) < tol:
            return zero
        if M[piv][c] == 0:
            return zero
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            d = -d
        d = d * M[c][c]
        pv = M[c][c]
        for r in range(c + 1, n):
            if M[r][c] != 0:
                f = M[r][c] / pv
                for k in range(c, n):
                    M[r][k] = M[r][k] - f * M[c][k]
    return d


def solve(M, rhs):
    """解線性方程組 M x = rhs（Gauss–Jordan，原地增廣）。"""
    n = len(M)
    A = [list(M[i]) + [rhs[i]] for i in range(n)]
    for c in range(n):
        piv = next((r for r in range(c, n) if A[r][c] != 0), None)
        if piv is None:
            raise ValueError("矩陣奇異")
        if piv != c:
            A[c], A[piv] = A[piv], A[c]
        pv = A[c][c]
        A[c] = [x / pv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [A[r][k] - f * A[c][k] for k in range(n + 1)]
    return [row[-1] for row in A]


def mat_inv(M):
    """逐列求解單位向量（與 `solve` 共用同一段程式，避免第二份 Gauss 實作）。"""
    n = len(M)
    cols = []
    for j in range(n):
        e = [F(int(i == j)) for i in range(n)]
        cols.append(solve(M, e))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def charpoly_faddeev(A):
    """Faddeev–LeVerrier：首一特徵多項式係數（由高次到常數）。"""
    n = len(A)
    M = mat_id(n)
    coeffs = [F(1)]
    for k in range(1, n + 1):
        AM = mat_mul(A, M)
        c = mat_trace(AM) / (-k)
        coeffs.append(c)
        M = mat_add(AM, mat_scale(mat_id(n), c))
    return coeffs


def charpoly_from_roots(roots):
    """Π(t − r_i) 的係數（由高到低）。"""
    poly = [F(1)]
    for r in roots:
        new = [F(0)] * (len(poly) + 1)
        for i, c in enumerate(poly):
            new[i] += c
            new[i + 1] -= F(r) * c
        poly = new
    return poly


charpoly_triangular = charpoly_from_roots


def mat_pow_trace(A, kmax: int):
    """[tr(A^1), …, tr(A^kmax)]。"""
    out, P = [], mat_id(len(A))
    for _ in range(kmax):
        P = mat_mul(P, A)
        out.append(mat_trace(P))
    return out
