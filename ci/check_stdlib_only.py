#!/usr/bin/env python3
"""CI 守門：`dendro/`、`pedigree_algebra/`、`run_all.py` 只准用標準庫。

第三方的「零依賴」是本專案的硬約束（使用者明定），但這種約束最容易在一次
順手的 `import numpy` 之後無聲失守。這個腳本把它變成 CI 的紅燈條件。

判定方式：解析 AST 的頂層 `import`／`from … import`，取根模組名，要求它
（a）在 `sys.stdlib_module_names` 內，或（b）是本 repo 的本地套件，或
（c）是相對匯入（level > 0）。
"""
from __future__ import annotations

import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL = {"dendro", "pedigree_algebra", "tests", "ci", "sitecustomize"}
TARGETS = ["dendro", "pedigree_algebra"]
EXTRA_FILES = ["run_all.py"]


def py_files():
    for d in TARGETS:
        for base, dirs, files in os.walk(os.path.join(ROOT, d)):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for f in files:
                if f.endswith(".py"):
                    yield os.path.join(base, f)
    for f in EXTRA_FILES:
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            yield p


def root_modules(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name.split(".")[0], node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.level:          # 相對匯入：本地
                continue
            if node.module:
                yield node.module.split(".")[0], node.lineno


def main() -> int:
    stdlib = set(sys.stdlib_module_names)
    bad = []
    n_files = n_imports = 0
    for path in py_files():
        n_files += 1
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
        for mod, line in root_modules(tree):
            n_imports += 1
            if mod in stdlib or mod in LOCAL:
                continue
            bad.append((os.path.relpath(path, ROOT), line, mod))
    print(f"檢查 {n_files} 個檔案、{n_imports} 個頂層 import；"
          f"標準庫允許清單：{len(stdlib)} 個模組")
    if bad:
        print("\n✗ 發現非標準庫／非本地依賴：")
        for path, line, mod in bad:
            print(f"  {path}:{line}  import {mod}")
        return 1
    print("✓ 零第三方依賴（stdlib only）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
