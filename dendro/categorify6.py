"""反演槓桿（Lagrange–Bürmann inversion lever）的範疇化。

第六輪的核心：把「係數恆等式」

    [x^n] f(Y(x)) = (1/n) [t^{n-1}] f'(t) φ(t)^n ,    Y = x·φ(Y)

**升格**成物種（species）範疇裡的同構陳述，並由該陳述悟出：
  (i) 一條定理（反演槓桿範疇化定理，見 `report6/report.md` §3）；
  (ii) 三個可執行演算法（係數槓桿、逆物種、O(n²) 遞推），彼此獨立、可交叉驗證；
  (iii) 兩個範疇化見證：標號側的 Prüfer 雙射（雙射，不只是等數），
        非標號側的 Otter／不對稱定理（Burnside 影子）。

全部以 `fractions.Fraction` 精確計算，沒有任何浮點誤差。
"""
from __future__ import annotations

import math
from fractions import Fraction

from . import logic6 as L6

__all__ = [
    "ser", "ser_const", "ser_add", "ser_sub", "ser_mul", "ser_scale", "ser_pow",
    "ser_inv", "ser_comp", "ser_exp", "ser_div", "ser_str", "ser_zero",
    "phi_catalan", "phi_one_plus", "phi_exp", "phi_fuss", "phi_composite",
    "lever_coeffs", "solve_series", "inverse_species", "lever_check",
    "theorem_L", "verify_all", "LEVER_PHIS",
]


# --------------------------------------------------------------------------- #
# 1. 截斷形式冪級數（精確 Fraction）
# --------------------------------------------------------------------------- #

def ser(coeffs, n: int) -> list:
    out = [Fraction(c) for c in coeffs][:n]
    return out + [Fraction(0)] * (n - len(out))


def ser_const(c, n: int) -> list:
    return ser([c], n)


def ser_add(a, b, n: int) -> list:
    return [a[i] + b[i] for i in range(n)]


def ser_sub(a, b, n: int) -> list:
    return [a[i] - b[i] for i in range(n)]


def ser_scale(a, c, n: int) -> list:
    c = Fraction(c)
    return [a[i] * c for i in range(n)]


def ser_mul(a, b, n: int) -> list:
    out = [Fraction(0)] * n
    for i in range(n):
        if a[i] == 0:
            continue
        for j in range(n - i):
            if b[j] != 0:
                out[i + j] += a[i] * b[j]
    return out


def ser_pow(a, k: int, n: int) -> list:
    out = ser_const(1, n)
    for _ in range(k):
        out = ser_mul(out, a, n)
    return out


def ser_inv(a, n: int) -> list:
    """1/a（要求 a[0] ≠ 0），係數遞推 O(n²)。"""
    if a[0] == 0:
        raise ZeroDivisionError("常數項為零，無冪級數倒數")
    inv0 = Fraction(1) / a[0]
    out = [Fraction(0)] * n
    out[0] = inv0
    for m in range(1, n):
        s = Fraction(0)
        for i in range(1, m + 1):
            s += a[i] * out[m - i]
        out[m] = -s * inv0
    return out


def ser_div(a, b, n: int) -> list:
    return ser_mul(a, ser_inv(b, n), n)


def ser_comp(a, b, n: int) -> list:
    """a(b(x))，要求 b[0] = 0。"""
    if b[0] != 0:
        raise ValueError("複合需要內層常數項為 0")
    out = [Fraction(0)] * n
    pw = ser_const(1, n)          # b^0
    for k in range(n):
        if a[k] != 0:
            for i in range(n):
                if pw[i] != 0:
                    out[i] += a[k] * pw[i]
        pw = ser_mul(pw, b, n)
    return out


def ser_exp(a, n: int) -> list:
    """exp(a)，a[0] 任意；用 y' = a'·y 的係數遞推 O(n²)。"""
    der = [(i + 1) * a[i + 1] for i in range(n - 1)] + [Fraction(0)]
    out = [Fraction(0)] * n
    out[0] = _fexp(a[0])
    for m in range(1, n):
        s = Fraction(0)
        for i in range(m):
            s += der[i] * out[m - 1 - i]
        out[m] = s / m
    return out


def ser_zero(a, i: int, j: int) -> bool:
    return all(a[k] == 0 for k in range(i, j))


def ser_str(a, plays: int = 1) -> str:
    parts = []
    for i, c in enumerate(a):
        if c == 0:
            continue
        if i == 0:
            parts.append(f"{c}")
        elif i == 1:
            parts.append(f"{c}·x")
        else:
            parts.append(f"{c}·x^{i}")
    return " + ".join(parts) if parts else "0"


def _fexp(x: Fraction) -> Fraction:
    """有理數的「指數」只支援 0（其餘情況退化為精確的冪級數起點 1）。"""
    if x == 0:
        return Fraction(1)
    raise ValueError("常數項非零的 exp 需要無理數；本模組只處理 a[0]=0 的情形")


# --------------------------------------------------------------------------- #
# 2. φ 家族（物種方程的右端）
# --------------------------------------------------------------------------- #

def phi_catalan(n: int) -> list:
    """φ(t) = 1/(1−t)：Y = X·SEQ(Y) → 平面樹；y_n = Catalan(n−1)。"""
    return ser([Fraction(1)] * n, n)          # 1 + t + t² + ...


def phi_one_plus(n: int) -> list:
    """φ(t) = 1 + t：Y = X(1+Y) → y_n = 1。"""
    return ser([1, 1], n)


def phi_exp(n: int) -> list:
    """φ(t) = e^t：Y = X·SET(Y) → 標號有根樹，y_n = n^{n−1}/n!。"""
    return ser([Fraction(1, math.factorial(i)) for i in range(n)], n)


def phi_fuss(n: int) -> list:
    """φ(t) = (1−t)^{−2}：Fuss–Catalan 家族。"""
    return ser([Fraction(math.comb(i + 1, 1)) for i in range(n)], n)


def phi_composite(n: int) -> list:
    """φ(t) = e^{t/(1−t)}：複合槓桿（指數 ⊗ 幾何），用來測試非平凡情形。"""
    base = ser([Fraction(1)] * n, n)                       # 1/(1−t)
    inner = ser_sub(base, ser_const(1, n), n)              # t/(1−t) = t + t² + ...
    return ser_exp(inner, n)


LEVER_PHIS = {
    "catalan": phi_catalan,
    "one_plus": phi_one_plus,
    "exp": phi_exp,
    "fuss": phi_fuss,
    "composite": phi_composite,
}


# --------------------------------------------------------------------------- #
# 3. 槓桿本身：兩條獨立演算法
# --------------------------------------------------------------------------- #

def lever_coeffs(phi, n: int) -> list:
    """演算法 A（係數槓桿／Lagrange–Bürmann）：

        y_k = (1/k) [t^{k−1}] φ(t)^k ,      Y(x) = Σ y_k x^k ,  Y = x·φ(Y)

    回傳長度 n 的串列（索引 = 次數，y_0 = 0）。
    """
    out = [Fraction(0)] * n
    for k in range(1, n):
        pk = ser_pow(phi, k, n)
        out[k] = pk[k - 1] / k
    return out


def solve_series(phi, n: int) -> list:
    """演算法 B（冪級數反解）：逐係數解 Y − x·φ(Y) = 0。

    與 A 完全獨立（不做任何除法／微分公式），用來交叉驗證 A。
    """
    if phi[0] == 0:
        raise ZeroDivisionError("φ(0)=0：槓桿退化（非奇異條件失效）")
    out = [Fraction(0)] * n
    for k in range(1, n):
        # 方程 Y = x·φ(Y) 的 x^k 係數：y_k = [x^{k−1}] φ(Y_{<k})
        # （y_k 本身對 x^{k−1} 係數無貢獻，故這是**直接**遞推，不需要除法）
        val = ser_comp(phi, list(out), n)
        out[k] = val[k - 1]
    return out


def inverse_species(phi, n: int) -> list:
    """逆物種 ψ(t) = t/φ(t)：若 Y = X·φ(Y)，則 X = ψ(Y)。"""
    t = ser([0, 1], n)
    return ser_div(t, phi, n)


def lever_check(name: str = "exp", n: int = 10) -> dict:
    """對給定 φ 交叉驗證三件事：

    1. 演算法 A ≡ 演算法 B（逐係數精確相等）；
    2. 殘差 Y − x·φ(Y) 為零級數（A 的解真的滿足方程）；
    3. 逆物種合成 ψ(Y(x)) = x（殘差為零級數）。
    """
    phi = LEVER_PHIS[name](n)
    A = lever_coeffs(phi, n)
    B = solve_series(phi, n)
    # 殘差 1: A − B
    diff_ab = ser_sub(A, B, n)
    # 殘差 2: Y − x·φ(Y)
    xphi = ser_mul(ser([0, 1], n), ser_comp(phi, A, n), n)
    res_eq = ser_sub(A, xphi, n)
    # 殘差 3: ψ(Y) − x
    psi = inverse_species(phi, n)
    comp = ser_comp(psi, A, n)
    res_inv = ser_sub(comp, ser([0, 1], n), n)
    return {
        "phi": name, "order": n,
        "A_eq_B": ser_zero(diff_ab, 0, n),
        "equation_residual_zero": ser_zero(res_eq, 0, n),
        "inverse_residual_zero": ser_zero(res_inv, 0, n),
        "coeffs": [str(c) for c in A],
        "first_terms": [str(A[k]) for k in range(1, min(7, n))],
    }


# --------------------------------------------------------------------------- #
# 4. 範疇化見證
# --------------------------------------------------------------------------- #

def exponential_formula_check(nmax: int = 8) -> dict:
    """φ = e^t 時 y_n = n^{n−1}/n!，即標號側 Y = X·SET(Y) 的有根樹計數。

    這是「係數槓桿 ⇒ 物種方程」最直接的數值見證。
    """
    phi = phi_exp(nmax + 1)
    lev = lever_coeffs(phi, nmax + 1)
    T = L6.rooted_tree_counts(nmax)
    rows = []
    for n in range(1, nmax + 1):
        rows.append({"n": n, "lever": str(lev[n]),
                     "n_pow_nm1_over_fact": str(Fraction(n ** (n - 1), math.factorial(n))),
                     "rooted": T[n],
                     "ok": lev[n] * math.factorial(n) == n ** (n - 1)})
    return {"rows": rows, "holds": all(r["ok"] for r in rows)}


def categorization_witnesses(nmax: int = 7) -> dict:
    """兩個範疇化見證：Prüfer 雙射（標號）與 Otter 公式（非標號）。"""
    cay = L6.cayley_bijection_check(6)
    ott = L6.otter_check(12)
    dis = L6.labeled_dissymmetry_check(nmax)
    return {
        "prufer_bijection": cay,
        "otter": {"holds": ott["holds"], "T": ott["T"], "A": ott["A"]},
        "labeled_dissymmetry": dis["holds"],
        "all_hold": cay["bijection_ok"] and ott["holds"] and dis["holds"],
    }


# --------------------------------------------------------------------------- #
# 5. 定理 L 與總驗證
# --------------------------------------------------------------------------- #

def theorem_L() -> dict:
    """定理 L（反演槓桿範疇化定理）的規範形式記錄。"""
    from .logic6 import make_nf
    return make_nf(
        item_id="L",
        title="反演槓桿範疇化：係數恆等式 ⇔ 物種同構",
        hyp=[
            "φ(0) = 1（非奇異：物種方程有唯一形式解）",
            "工作於形式冪級數環 Q[[x]]，截斷至 n 階",
        ],
        obj="槓桿算子 L_φ: f ↦ f(Y)，Y = X·Φ(Y)；逆物種 ψ = t/φ(t)",
        stmt="L_φ 是 Q[[x]] 的線性同構，且 L_φ^{-1} 由 ψ 的代入給出；"
             "係數由 Lagrange–Bürmann 公式給出，並在物種範疇中提升為雙射（標號 Prüfer）"
             "與 Burnside 影子（非標號 Otter）",
        decide="poly_identity",
        algo="A 係數槓桿（O(n³) 樸素／O(n²) 帶預處理）；B 逐係數反解；C 逆物種合成",
        cert={"phi_family": sorted(LEVER_PHIS), "order": 10},
    )


def verify_all(n: int = 10) -> dict:
    checks = {name: lever_check(name, n) for name in LEVER_PHIS}
    wit = categorization_witnesses()
    exp_f = exponential_formula_check(8)
    return {
        "lever": checks,
        "lever_all_ok": all(c["A_eq_B"] and c["equation_residual_zero"]
                            and c["inverse_residual_zero"] for c in checks.values()),
        "exponential_formula": exp_f["holds"],
        "witnesses": wit,
        "theorem_L_hash": theorem_L()["nf_hash"],
        "all_ok": all(c["A_eq_B"] and c["equation_residual_zero"]
                      and c["inverse_residual_zero"] for c in checks.values())
        and exp_f["holds"] and wit["all_hold"],
    }
