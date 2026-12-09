"""JSON 序列化輔助：把含 complex / inf / nan 的結果轉成可 dump 的結構。

第三輪以前 `topics16_25`、`topics_a`、`topics_b` 各自複製了一份 `jsonable`，
現在集中在此（單一真相來源）。
"""
from __future__ import annotations


def jsonable(obj):
    """遞迴轉換：dict/list 保留結構，complex → {re, im}，inf/nan → 字串。"""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, complex):
        return {"re": obj.real, "im": obj.imag}
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return str(obj)
        return obj
    return obj
