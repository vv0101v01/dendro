"""三軌交叉驗證的共用機制（原本在 run_dsl3/4/5/6 各有一份副本）。

`resolve`／`as_num` 是四份完全相同的程式；`compare` 則把「DSL vs Python vs 定理值」
的一致判定收在一處，讓每個 runner 只負責提供自己的表格與資料來源。
"""
from __future__ import annotations

from fractions import Fraction


def resolve(obj, path: str):
    """解析 `a.b[0].c` 形式的鍵路徑。"""
    cur = obj
    for part in path.replace("[", ".").replace("]", "").split("."):
        if part == "":
            continue
        if isinstance(cur, (list, tuple)):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            cur = getattr(cur, part)
    return cur


def as_num(x):
    """把 bool／Fraction／int／float／數字字串轉成 float（無法轉換回 None）。"""
    if isinstance(x, bool):
        return 1.0 if x else 0.0
    if isinstance(x, Fraction):
        return float(x)
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        try:
            return float(Fraction(x))
        except (ValueError, ZeroDivisionError):
            return None
    return None


def safe_resolve(node, path):
    try:
        return resolve(node, path)
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


def compare(rows, dsl_by_topic, py_by_topic, rel_tol: float = 1e-9) -> list:
    """比對一張 (主題, 量, 變數, 鍵, 期望值, 容差, 依據) 表格。

    回傳每一列的 {'dsl','python','expected',...,'three_track_ok'}；
    `three_track_ok` = （DSL 對定理值在容差內）且（DSL 與 Python 相對差 < rel_tol）。
    """
    checks = []
    for topic, label, formvar, key, expected, tol, why in rows:
        dsl_val = safe_resolve(dsl_by_topic.get(topic), key)
        py_val = safe_resolve(py_by_topic.get(topic), key)
        d, p, e = as_num(dsl_val), as_num(py_val), as_num(expected)
        dsl_ok = d is not None and e is not None and abs(d - e) <= tol
        if p is None or d is None:
            same = False
        else:
            same = abs(p - d) <= max(rel_tol * max(abs(p), abs(d), 1.0), 1e-12)
        checks.append({"topic": topic, "quantity": label, "key": key,
                       "dsl": dsl_val, "python": py_val, "expected": expected,
                       "tol": tol, "dsl_vs_analytic": dsl_ok, "python_vs_dsl": same,
                       "three_track_ok": dsl_ok and same, "basis": why})
    return checks
