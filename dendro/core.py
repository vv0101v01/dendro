"""Dendro — an 18-form DSL for genealogical / dynamical tree mathematics.

Surface syntax (all twelve forms)
---------------------------------
logic (5)
  L1  claim  NAME := EXPR given EXPR            assertion with a hypothesis
  L2  forall x in EXPR { EXPR }                 bounded universal quantifier + witness
  L3  lfp \\x -> EXPR from EXPR eps EXPR max N   fixed point with contraction certificate
  L4  logic NAME := forall R/2 size N base B { φ }   有界二階（高階）邏輯：量化關係並窮舉求值
  L5  temporal NAME := steps N from X0 by F check OP [P [then Q]]   有界 LTL 模型檢查
hardware (3)
  H1  kernel threads=N lanes=N dtype=f64 { ... } hardware binding + efficiency report
  H2  energy NAME cap=J freq=Hz volt=V tech=nm alpha=A { ... }  功效能帳本（動態+靜態+Landauer）
  H3  tile NAME n=N block=B model=matmul cache=E { ... }         記憶體分塊成本模型
domain (8 -> 10)
  D1  tree T = {1 | {2 | 3}}                    branch/leaf literal
  D2  walk postorder EXPR as V { ... }          structure-recursive fold
  D3  match EXPR { leaf(x) => E ; branch(xs) => E }
  D4  species S = X * SET(S) order 12           combinatorial-species equation
  D5  EXPR |> stage |> stage                    spectral pipeline
  D6  orbit x' = EXPR from EXPR steps N watch EXPR
  D7  uncertain radius EXPR around EXPR { ... } robust linearisation block
  D8  consistent EXPR                           branching-diagram consistency certificate
  D9  evolve NAME pop=N gens=M seed=S { fitness = \\t -> E ; ... }   子樹交叉/突變的族群演化
  D10 hyper NAME order=K nodes=N edges=[[..]] { ... }            超圖／超樹拉普拉斯譜

Expressions: numbers (int/float/complex ``3*i``), strings, lists ``[..]``,
matrices ``[[..],[..]]``, lambdas ``\\x, y -> expr``, ``if c then a else b``,
binary ``+ - * / % ^``, comparisons, ``&& ||``, calls, indexing, ``a.b``,
and the pipeline ``|>``.
"""
from __future__ import annotations

import re
from typing import Any

# --------------------------------------------------------------------------- #
# lexer
# --------------------------------------------------------------------------- #

KEYWORDS = {
    "let", "claim", "given", "forall", "in", "lfp", "from", "eps", "max",
    "kernel", "threads", "lanes", "dtype", "tree", "walk", "as", "with",
    "over", "postorder", "preorder", "level", "match", "species", "order",
    "orbit", "steps", "watch", "uncertain", "radius", "around", "consistent",
    "if", "then", "else", "true", "false", "order",
    "logic", "temporal", "energy", "tile", "evolve", "hyper", "by",
    # 第四輪 15 個形式（12 高階邏輯 + 3 硬體）
    "orbitgen", "cegar", "depend", "tensor", "prism", "spectral",
    "milstein", "teich", "mirror", "floer", "cstar", "dendroid",
    "pipeline", "dvfs", "sparsity",
    # 第五輪 6 個形式（1 高階樹譜邏輯 + 1 硬體功效能 + 4 支援）
    "treespec", "hwpower", "evotree", "mergetree", "dynspec", "cospec",
    # 第六輪 6 個形式（規範形式／反演槓桿／元算子／元索引／奴役／覆蓋）
    "nf", "lever", "metaop", "metaindex", "slaving", "coverage",
    # 第七輪 2 個形式（定理側／演算法側）
    "theorem", "algo",
}

_OPS = ["|>", "=>", "==", "!=", "<=", ">=", "&&", "||", ":=", "->", "**",
        "+", "-", "*", "/", "%", "^", "(", ")", "[", "]", "{", "}", ",", ":",
        ";", "=", "<", ">", "|", ".", "'", "\\", "!"]

_NUM = re.compile(r"\d+\.\d*(?:[eE][+-]?\d+)?|\d*\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+|\d+")
_ID = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


class Tok:
    __slots__ = ("kind", "val", "line", "col")

    def __init__(self, kind: str, val: Any, line: int, col: int):
        self.kind, self.val, self.line, self.col = kind, val, line, col

    def __repr__(self) -> str:
        return f"{self.kind}({self.val!r})"


def tokenize(src: str) -> list[Tok]:
    out: list[Tok] = []
    i, line, col, depth = 0, 1, 1, 0
    n = len(src)
    while i < n:
        c = src[i]
        if c in " \t\r":
            i += 1
            col += 1
            continue
        if c == "#":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "\n":
            if depth == 0:
                out.append(Tok("NL", "\n", line, col))
            i += 1
            line += 1
            col = 1
            continue
        if c == '"':
            q, j, buf = c, i + 1, []
            while j < n and src[j] != q:
                buf.append(src[j])
                j += 1
            out.append(Tok("STR", "".join(buf), line, col))
            i, col = j + 1, col + (j + 1 - i) + 1
            continue
        m = _NUM.match(src, i)
        if m and (c.isdigit() or c == "."):
            txt = m.group(0)
            val: Any = float(txt) if any(ch in txt for ch in ".eE") else int(txt)
            out.append(Tok("NUM", val, line, col))
            col += len(txt)
            i += len(txt)
            continue
        m = _ID.match(src, i)
        if m:
            txt = m.group(0)
            out.append(Tok("KW" if txt in KEYWORDS else "ID", txt, line, col))
            i += len(txt)
            col += len(txt)
            continue
        for op in _OPS:
            if src.startswith(op, i):
                if op in "([{":
                    depth += 1
                elif op in ")]}":
                    depth = max(0, depth - 1)
                out.append(Tok("OP", op, line, col))
                i += len(op)
                col += len(op)
                break
        else:
            raise SyntaxError(f"unexpected character {c!r} at line {line} col {col}")
    out.append(Tok("EOF", None, line, col))
    return out


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #


class Parser:
    def __init__(self, src: str):
        self.toks = tokenize(src)
        self.i = 0

    # -- token helpers ----------------------------------------------------- #
    def peek(self, k: int = 0) -> Tok:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def next(self) -> Tok:
        t = self.toks[self.i]
        self.i += 1
        return t

    def at(self, kind: str, val: Any = None) -> bool:
        t = self.peek()
        return t.kind == kind and (val is None or t.val == val)

    def accept(self, kind: str, val: Any = None) -> Tok | None:
        if self.at(kind, val):
            return self.next()
        return None

    def expect(self, kind: str, val: Any = None) -> Tok:
        if not self.at(kind, val):
            t = self.peek()
            raise SyntaxError(f"expected {val or kind}, got {t.val!r} at line {t.line}")
        return self.next()

    def skip_nl(self) -> None:
        while self.at("NL") or self.at("OP", ";"):
            self.next()

    # -- program ----------------------------------------------------------- #
    def parse_program(self) -> list:
        stmts = []
        self.skip_nl()
        while not self.at("EOF"):
            stmts.append(self.parse_stmt())
            self.skip_nl()
        return stmts

    def parse_block(self) -> list:
        self.expect("OP", "{")
        self.skip_nl()
        stmts = []
        while not self.at("OP", "}"):
            stmts.append(self.parse_stmt())
            self.skip_nl()
            if self.at("EOF"):
                raise SyntaxError("unexpected end of input inside a block")
        self.expect("OP", "}")
        return stmts

    # -- statements -------------------------------------------------------- #
    def _name(self):
        t = self.next()
        if t.kind not in ("ID", "KW"):
            raise SyntaxError(f"expected a name, got {t.val!r} at line {t.line}")
        return t.val

    def parse_lfp(self):
        self.expect("KW", "lfp")
        f = self.parse_expr()
        self.expect("KW", "from")
        x0 = self.parse_expr()
        eps, maxit = None, None
        if self.accept("KW", "eps"):
            eps = self.parse_expr()
        if self.accept("KW", "max"):
            maxit = self.parse_expr()
        return ("lfp", f, x0, eps, maxit)

    def parse_stmt(self):
        t = self.peek()
        if t.kind == "KW":
            kw = t.val
            if kw == "let":
                self.next()
                name = self._name()
                self.expect("OP", "=")
                if self.at("KW", "lfp"):
                    inner = self.parse_lfp()
                    return ("bind", name, inner)
                return ("let", name, self.parse_expr())
            if kw == "claim":
                self.next()
                name = self.expect("ID").val
                self.expect("OP", ":=")
                e = self.parse_expr()
                hyp = None
                if self.accept("KW", "given"):
                    hyp = self.parse_expr()
                return ("claim", name, e, hyp)
            if kw == "forall":
                self.next()
                var = self.expect("ID").val
                self.expect("KW", "in")
                coll = self.parse_expr()
                if self.accept("KW", "where"):
                    pred = self.parse_expr()
                    return ("forall", var, coll, [("expr", pred)])
                body = self.parse_block()
                return ("forall", var, coll, body)
            if kw == "lfp":
                return self.parse_lfp()
            if kw == "kernel":
                self.next()
                opts = {}
                while self.at("KW", "threads") or self.at("KW", "lanes") or self.at("KW", "dtype"):
                    k = self.next().val
                    self.expect("OP", "=")
                    opts[k] = self.parse_expr()
                body = self.parse_block()
                return self.parse_tail(("kernel", opts, body))
            if kw == "tree":
                self.next()
                name = self.expect("ID").val
                self.expect("OP", "=")
                return ("tree", name, self.parse_tree_literal())
            if kw == "walk":
                self.next()
                order = "postorder"
                if self.peek().kind == "KW" and self.peek().val in ("postorder", "preorder", "level"):
                    order = self.next().val
                src = self.parse_expr()
                self.expect("KW", "as")
                var = self.expect("ID").val
                body = self.parse_block()
                return self.parse_tail(("walk", order, src, var, body))
            if kw == "match":
                self.next()
                e = self.parse_expr()
                self.expect("OP", "{")
                arms = []
                self.skip_nl()
                while not self.at("OP", "}"):
                    pat = self.parse_pattern()
                    self.expect("OP", "=>")
                    arms.append((pat, self.parse_expr()))
                    if not self.accept("OP", ";"):
                        self.skip_nl()
                self.expect("OP", "}")
                return self.parse_tail(("match", e, arms))
            if kw == "species":
                self.next()
                name = self.expect("ID").val
                self.expect("OP", "=")
                e = self.parse_expr()
                order = 12
                if self.accept("KW", "order"):
                    order = self.parse_expr()
                return ("species", name, e, order)
            if kw == "orbit":
                self.next()
                var = self.expect("ID").val
                self.expect("OP", "'")
                self.expect("OP", "=")
                de = self.parse_expr()
                self.expect("KW", "from")
                x0 = self.parse_expr()
                steps = 40
                watch = None
                if self.accept("KW", "steps"):
                    steps = self.parse_expr()
                if self.accept("KW", "watch"):
                    watch = self.parse_expr()
                return self.parse_tail(("orbit", var, de, x0, steps, watch))
            if kw == "uncertain":
                self.next()
                self.expect("KW", "radius")
                r = self.parse_expr()
                self.expect("KW", "around")
                a = self.parse_expr()
                body = self.parse_block()
                return self.parse_tail(("uncertain", r, a, body))
            if kw == "consistent":
                self.next()
                return self.parse_tail(("consistent", self.parse_atom()))
            if kw == "logic":
                return self.parse_logic()
            if kw == "temporal":
                return self.parse_temporal()
            if kw == "energy":
                return self.parse_energy()
            if kw == "tile":
                return self.parse_tile()
            if kw == "evolve":
                return self.parse_evolve()
            if kw == "hyper":
                return self.parse_hyper()
            if kw in FORMS4 or kw in FORMS5 or kw in FORMS6 or kw in FORMS7:
                return self.parse_topic_form()
        if self.at("OP", "{"):
            return ("block", self.parse_block())
        e = self.parse_expr()
        return ("expr", e)


    # -- 第三輪：六個新形式 -------------------------------------------------- #
    def _opt(self, name: str):
        """讀取 `name = EXPR` 選項（name 為 ID/ KW，皆允許）。"""
        t = self.peek()
        if t.kind in ("ID", "KW") and t.val == name:
            self.next()
            self.accept("OP", "=")      # `size 4` 與 `size=4` 皆可
            return self.parse_expr()
        return None

    def _opt_word(self, name: str):
        """讀取 `name = IDENT` 選項，回傳識別字字串。"""
        t = self.peek()
        if t.kind in ("ID", "KW") and t.val == name:
            self.next()
            self.accept("OP", "=")
            w = self.next()
            return w.val
        return None

    def _read_opts(self, num_keys, word_keys):
        """以任意順序讀取 `key=EXPR` / `key=IDENT` 選項（不消耗 `{`）。"""
        opts = {}
        while True:
            t = self.peek()
            if not (t.kind in ("ID", "KW")):
                break
            if t.val in num_keys:
                opts[t.val] = self._opt(t.val)
            elif t.val in word_keys:
                opts[t.val] = ("word", self._opt_word(t.val))
            else:
                break
        return opts

    def _opts_until_block(self, num_keys, word_keys):
        """讀取選項後緊接一個 `{ ... }` 區塊。"""
        return self._read_opts(num_keys, word_keys), self.parse_block()

    def parse_logic(self):
        """L4 `logic NAME := forall R/2 [S/1] size N base B { φ }`"""
        self.expect("KW", "logic")
        name = self.expect("ID").val
        self.expect("OP", ":=")
        q = self.next()
        quant = "forall" if q.val == "forall" else "exists"
        rels = []
        while self.at("ID") and self.peek(1).kind == "OP" and self.peek(1).val == "/":
            rn = self.next().val
            self.expect("OP", "/")
            ar = self.next()
            rels.append((rn, int(ar.val)))
        if not rels:
            raise SyntaxError("logic 需要至少一個關係變數，例如 R/2")
        size = 3
        t = self.peek()
        if t.kind == "ID" and t.val == "size":
            self.next()
            self.accept("OP", "=")
            size = self.parse_expr()
        base = "all"
        t = self.peek()
        if t.kind == "ID" and t.val == "base":
            self.next()
            self.accept("OP", "=")
            base = self.next().val
        self.expect("OP", "{")
        self.skip_nl()
        formula = self.parse_hol()
        self.skip_nl()
        self.expect("OP", "}")
        return self.parse_tail(("logic", name, quant, rels, size, base, formula))

    def parse_hol(self):
        """高階邏輯公式（自帶文法：`all/some 變數 : φ`、`R(x,y)`、`->`、`&&`、`||`、`!`）。"""
        return self.parse_hol_impl()

    def parse_hol_impl(self):
        left = self.parse_hol_or()
        if self.accept("OP", "->"):
            return ("imp", left, self.parse_hol_impl())
        return left

    def parse_hol_or(self):
        items = [self.parse_hol_and()]
        while self.accept("OP", "||"):
            items.append(self.parse_hol_and())
        return items[0] if len(items) == 1 else ("or", items)

    def parse_hol_and(self):
        items = [self.parse_hol_not()]
        while self.accept("OP", "&&"):
            items.append(self.parse_hol_not())
        return items[0] if len(items) == 1 else ("and", items)

    def parse_hol_not(self):
        if self.accept("OP", "!"):
            return ("not", self.parse_hol_not())
        return self.parse_hol_atom()

    def parse_hol_atom(self):
        if self.accept("OP", "("):
            f = self.parse_hol()
            self.expect("OP", ")")
            return f
        t = self.peek()
        if t.kind in ("KW", "ID") and t.val in ("all", "some"):
            self.next()
            var = self._name()
            self.expect("OP", ":")
            return (t.val, var, self.parse_hol())
        if t.kind in ("KW", "ID") and t.val in ("true", "false"):
            self.next()
            return ("true",) if t.val == "true" else ("false",)
        if t.kind == "ID":
            self.next()
            if self.at("OP", "("):
                self.next()
                args = []
                while not self.at("OP", ")"):
                    args.append(self._name())
                    self.accept("OP", ",")
                self.expect("OP", ")")
                return ("rel", t.val, args)
            # 裸關係名（0 元）或等式左邊的變數
            if self.at("OP", "=") or self.at("OP", "!="):
                op = self.next().val
                rhs = self._name()
                return ("eq", t.val, rhs) if op == "=" else ("neq", t.val, rhs)
            return ("rel", t.val, [])
        raise SyntaxError(f"邏輯公式中出現非預期 token {t.val!r}（line {t.line}）")

    def parse_temporal(self):
        """L5 `temporal NAME := steps N from X0 by F check OP [P [then Q]]`"""
        self.expect("KW", "temporal")
        name = self.expect("ID").val
        self.expect("OP", ":=")
        steps = 40
        if self.accept("KW", "steps"):
            steps = self.parse_expr()
        x0 = None
        if self.accept("KW", "from"):
            x0 = self.parse_expr()
        step = None
        if self.accept("KW", "by"):
            step = self.parse_expr()
        t = self.peek()
        if t.kind in ("ID", "KW") and t.val == "check":
            self.next()
        op = self.next().val
        p = self.parse_expr()
        q = None
        if self.accept("KW", "then"):
            q = self.parse_expr()
        return self.parse_tail(("temporal", name, op, steps, x0, step, p, q))

    def parse_energy(self):
        """H2 `energy NAME [cap=J] [freq=] [volt=] [tech=] [alpha=] { ... }`"""
        self.expect("KW", "energy")
        name = self.expect("ID").val
        opts, body = self._opts_until_block(("cap", "freq", "volt", "tech", "alpha",
                                            "leak", "cap_ff"), ())
        return self.parse_tail(("energy", name, opts, body))

    def parse_tile(self):
        """H3 `tile NAME n=N block=B model=m cache=BYTES { ... }`"""
        self.expect("KW", "tile")
        name = self.expect("ID").val
        opts, body = self._opts_until_block(("n", "block", "cache", "elem"), ("model",))
        return self.parse_tail(("tile", name, opts, body))

    def parse_evolve(self):
        """D9 `evolve NAME pop=N gens=M seed=S { key = EXPR ... }`"""
        self.expect("KW", "evolve")
        name = self.expect("ID").val
        opts = self._read_opts(("pop", "gens", "seed", "rate", "elite", "init"),
                               ("select", "mutate", "cross"))
        self.expect("OP", "{")
        self.skip_nl()
        fields = {}
        while not self.at("OP", "}"):
            k = self._name()
            self.expect("OP", "=")
            fields[k] = self.parse_expr()
            self.skip_nl()
        self.expect("OP", "}")
        return self.parse_tail(("evolve", name, opts, fields))

    # -- 第四輪：`<form> NAME := key=值 key=值` --------------------------- #
    def parse_topic_form(self):
        kw = self.next().val
        name = self.expect("ID").val
        if self.at("OP", ":="):
            self.next()
        opts = {}
        while True:
            t = self.peek()
            if t.kind not in ("ID", "KW"):
                break
            key = self.next().val
            if self.at("OP", "=") or self.at("OP", ":"):
                self.next()
            nt = self.peek()
            if nt.kind == "OP" and nt.val == "[":
                if self.peek(1).kind == "NUM" or (self.peek(1).kind == "OP"
                                                  and self.peek(1).val == "["):
                    opts[key] = ("nums", self._numlist())
                else:
                    self.next()
                    items = []
                    while not self.at("OP", "]"):
                        items.append(self.parse_hol())
                        if not self.accept("OP", ","):
                            break
                    self.expect("OP", "]")
                    opts[key] = ("formulas", items)
            elif key in ("goal", "formula"):
                opts[key] = ("formula", self.parse_hol())
            elif nt.kind in ("ID", "KW"):
                opts[key] = ("word", self.next().val)
            else:
                opts[key] = ("expr", self.parse_expr())
        return (kw, name, opts)

    def _numlist(self):
        """遞迴數值列表：`[2, 2]`、`[[2, 2]]`。"""
        self.expect("OP", "[")
        out = []
        while not self.at("OP", "]"):
            if self.at("OP", "["):
                out.append(self._numlist())
            else:
                out.append(("expr", self.parse_expr()))
            if not self.accept("OP", ","):
                break
        self.expect("OP", "]")
        return out

    def parse_hyper(self):
        """D10 `hyper NAME order=K nodes=N [edges=[[..]]] { ... }`"""
        self.expect("KW", "hyper")
        name = self.expect("ID").val
        opts, body = self._opts_until_block(("order", "nodes", "edges", "weights"), ())
        return self.parse_tail(("hyper", name, opts, body))

    def parse_pattern(self):
        if self.accept("OP", "_"):
            return ("wild",)
        name = self.expect("ID").val
        self.expect("OP", "(")
        args = []
        if not self.at("OP", ")"):
            while True:
                args.append(self.expect("ID").val)
                if not self.accept("OP", ","):
                    break
        self.expect("OP", ")")
        return ("pat", name, args)

    def parse_tree_literal(self):
        self.expect("OP", "{")
        items = [self.parse_tree_item()]
        while self.accept("OP", "|"):
            items.append(self.parse_tree_item())
        self.expect("OP", "}")
        if len(items) == 1:
            return items[0]
        return ("tbel", items)

    def parse_tree_item(self):
        if self.at("OP", "{"):
            return self.parse_tree_literal()
        return ("tlea", self.parse_expr())

    # -- expressions (Pratt) ------------------------------------------------ #
    PREC = {"||": 1, "&&": 2, "|>": 3, "==": 4, "!=": 4, "<": 4, "<=": 4,
            ">": 4, ">=": 4, "+": 5, "-": 5, "*": 6, "/": 6, "%": 6, "^": 8,
            "**": 8}

    def parse_expr(self, min_prec: int = 0):
        return self.parse_infix(self.parse_unary(), min_prec)

    def parse_infix(self, left, min_prec: int = 0):
        while True:
            t = self.peek()
            if t.kind == "OP" and t.val in self.PREC and self.PREC[t.val] >= min_prec:
                op = self.next().val
                prec = self.PREC[op]
                right = self.parse_expr(prec + (0 if op in ("^", "**") else 1))
                left = ("pipe", left, right) if op == "|>" else ("bin", op, left, right)
            else:
                return left

    def parse_unary(self):
        t = self.peek()
        if t.kind == "KW" and t.val == "if":
            self.next()
            c = self.parse_expr()
            self.expect("KW", "then")
            a = self.parse_expr()
            self.expect("KW", "else")
            b = self.parse_expr()
            return ("if", c, a, b)
        if t.kind == "OP" and t.val == "-":
            self.next()
            return ("un", "-", self.parse_unary())
        if t.kind == "OP" and t.val == "!":
            self.next()
            return ("un", "!", self.parse_unary())
        if t.kind == "OP" and t.val == "\\":
            self.next()
            params = [self.expect("ID").val]
            while self.accept("OP", ","):
                params.append(self.expect("ID").val)
            self.expect("OP", "->")
            return ("lambda", params, self.parse_expr())
        return self.parse_postfix()

    def parse_postfix(self):
        return self.parse_postfix_from(self.parse_atom())

    def parse_tail(self, node, min_prec: int = 0):
        """Continue an expression from an already-built node (postfix then infix)."""
        return self.parse_infix(self.parse_postfix_from(node), min_prec)

    def parse_postfix_from(self, node):
        while True:
            if self.at("OP", "("):
                self.next()
                args = []
                if not self.at("OP", ")"):
                    while True:
                        args.append(self.parse_expr())
                        if not self.accept("OP", ","):
                            break
                self.expect("OP", ")")
                node = ("call", node, args)
            elif self.at("OP", "["):
                self.next()
                idx = self.parse_expr()
                self.expect("OP", "]")
                node = ("index", node, idx)
            elif self.at("OP", "."):
                self.next()
                t = self.next()
                if t.kind not in ("ID", "KW"):
                    raise SyntaxError(f"expected attribute name, got {t.val!r} at line {t.line}")
                node = ("attr", node, t.val)
            else:
                return node

    def parse_atom(self):
        t = self.peek()
        if t.kind == "NUM":
            self.next()
            return ("num", t.val)
        if t.kind == "STR":
            self.next()
            return ("str", t.val)
        if t.kind == "KW" and t.val in ("true", "false"):
            self.next()
            return ("bool", t.val == "true")
        if t.kind == "ID" or (t.kind == "KW" and t.val in ("order", "around", "watch", "max", "eps")):
            self.next()
            return ("ident", t.val)
        if t.kind == "OP" and t.val == "(":
            self.next()
            e = self.parse_expr()
            self.expect("OP", ")")
            return e
        if t.kind == "KW" and t.val == "if":
            self.next()
            cond = self.parse_expr()
            self.expect("KW", "then")
            a = self.parse_expr()
            self.expect("KW", "else")
            b = self.parse_expr()
            return ("if", cond, a, b)
        if t.kind == "KW" and t.val in ("match", "walk", "uncertain", "consistent",
                                        "kernel", "orbit", "lfp", "logic", "temporal",
                                        "energy", "tile", "evolve", "hyper"):
            return self.parse_stmt()
        if t.kind == "OP" and t.val == "[":
            self.next()
            items = []
            while not self.at("OP", "]"):
                items.append(self.parse_expr())
                self.accept("OP", ",")
            self.expect("OP", "]")
            return ("list", items)
        raise SyntaxError(f"unexpected token {t.val!r} at line {t.line}")


def parse(src: str) -> list:
    return Parser(src).parse_program()


# --------------------------------------------------------------------------- #
# 第四輪：15 個新形式（12 高階邏輯 + 3 硬體）的通用解析
# --------------------------------------------------------------------------- #

FORMS4 = ("orbitgen", "cegar", "depend", "tensor", "prism", "spectral",
          "milstein", "teich", "mirror", "floer", "cstar", "dendroid",
          "pipeline", "dvfs", "sparsity")

#: 第五輪：六個新形式（treespec 為高階樹譜邏輯，hwpower 為硬體功效能，
#: evotree／mergetree／dynspec／cospec 為四個支援形式，覆蓋十二個主題）。
FORMS5 = ("treespec", "hwpower", "evotree", "mergetree", "dynspec", "cospec")

#: 第六輪：六個新形式（規範形式引擎 + 反演槓桿範疇化 + 四組主題形式）。
FORMS6 = ("nf", "lever", "metaop", "metaindex", "slaving", "coverage")

#: 第七輪：兩個新形式，把「定理 ↔ 演算法」的往復做成語言構件。
FORMS7 = ("theorem", "algo")


def hol_to_sequent(f):
    """把 `logic` 的高階公式樹轉成命題相繼式公式（供 depend/sequent 使用）。"""
    tag = f[0]
    if tag == "rel":
        name, args = f[1], f[2]
        return ("atom", name if not args else f"{name}({','.join(args)})")
    if tag == "and":
        items = [hol_to_sequent(g) for g in f[1]]
        out = items[-1]
        for g in reversed(items[:-1]):
            out = ("and", g, out)
        return out
    if tag == "or":
        items = [hol_to_sequent(g) for g in f[1]]
        out = items[-1]
        for g in reversed(items[:-1]):
            out = ("or", g, out)
        return out
    if tag == "imp":
        return ("imp", hol_to_sequent(f[1]), hol_to_sequent(f[2]))
    if tag == "not":
        return ("imp", hol_to_sequent(f[1]), ("false",))
    if tag == "true":
        return ("imp", ("false",), ("false",))
    if tag == "false":
        return ("false",)
    if tag == "eq":
        return ("atom", f"{f[1]}={f[2]}")
    if tag == "neq":
        return ("atom", f"{f[1]}!={f[2]}")
    raise SyntaxError(f"無法轉換公式節點 {tag!r}")
