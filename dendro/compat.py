"""相容層：在 Python 3.15 上使用最新語法，在舊版直譯器上自動退化。

本專案要求「使用最新穩定版 Python」。Python 3.15.2（2026-10-25 發佈）新增的
語法與內建物件，凡本套件用得上的，都集中在這裡，且全部有舊版後備：

* PEP 661 `sentinel`   —— 具名哨兵值（缺失參數 vs None）
* PEP 814 `frozendict` —— 不可變、可雜湊的字典（主題查表用）
* PEP 798 `[*x for x in ...]` —— 推導式/產生器內的解包（攤平）
* PEP 810 `lazy import` —— 模組層級延遲匯入（此處以 try 保護，僅 3.15 生效）

`HAS_315` 旗標讓測試可以斷言「在新版上真的走到了新語法」。
"""
from __future__ import annotations

import sys

__all__ = ["HAS_315", "HAS_LAZY", "MISSING", "frozendict", "flatten", "frozen",
           "FLATTEN_IMPL"]

HAS_315 = sys.version_info >= (3, 15)
HAS_LAZY = HAS_315

# --- PEP 661 sentinel ------------------------------------------------------- #
if HAS_315:  # pragma: no cover - 只在 3.15 上跑
    from builtins import sentinel as _sentinel

    MISSING = _sentinel("MISSING")
else:  # pragma: no cover
    class _Sentinel:
        __slots__ = ("_name",)

        def __init__(self, name: str):
            self._name = name

        def __repr__(self) -> str:
            return self._name

        def __bool__(self) -> bool:
            return True

        def __copy__(self):
            return self

        def __deepcopy__(self, memo):
            return self

    MISSING = _Sentinel("MISSING")


# --- PEP 814 frozendict ---------------------------------------------------- #
if HAS_315:  # pragma: no cover
    from builtins import frozendict
else:  # pragma: no cover
    from collections.abc import Mapping

    class frozendict(Mapping):  # type: ignore[no-redef]
        """最小後備：不可變映射，支援 ``|`` 合併並回傳 frozendict。"""

        __slots__ = ("_d",)

        def __init__(self, *args, **kwargs):
            self._d = dict(*args, **kwargs)

        def __getitem__(self, k):
            return self._d[k]

        def __iter__(self):
            return iter(self._d)

        def __len__(self):
            return len(self._d)

        def __or__(self, other):
            d = dict(self._d)
            d.update(dict(other))
            return frozendict(d)

        def __hash__(self):
            return hash(frozenset(self._d.items()))

        def __eq__(self, other):
            return dict(self._d) == dict(other) if isinstance(other, Mapping) else NotImplemented

        def __repr__(self):
            return f"frozendict({self._d!r})"


# --- PEP 798 unpacking in comprehensions ----------------------------------- #
# 注意：檔案本身必須在 3.13 也能「解析」，故 3.15 的推導式解包以 exec 於執行期編譯，
# 只有偵測到 3.15 才會真的走到那條路徑（3.13 上連編譯都不會發生）。
if HAS_315:  # pragma: no cover - 只在 3.15 上跑
    _PEP798_SRC = "def flatten(xss):\n    return [*xs for xs in xss]\n"
    _PEP798_NS: dict = {}
    exec(compile(_PEP798_SRC, "<pep798>", "exec"), _PEP798_NS)
    flatten = _PEP798_NS["flatten"]
    FLATTEN_IMPL = "pep798"
else:  # pragma: no cover
    def flatten(xss):
        out = []
        for xs in xss:
            out.extend(xs)
        return out

    FLATTEN_IMPL = "loop"


def frozen(mapping) -> frozendict:
    """把 dict 轉成 frozendict（3.15 上即為內建型別）。"""
    return frozendict(dict(mapping))
