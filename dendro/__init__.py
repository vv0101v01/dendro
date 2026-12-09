"""Dendro: an 18-form DSL for tree / branching / spectral / dynamical mathematics.

Modules
-------
num             numerics kernel (charpoly, roots, eigenvalues, jacobi, companion,
                inverse, eigen_rows, condition numbers, entropy, slopes)
power           power/energy accounting: CMOS dynamic+static energy, DVFS optimum,
                Landauer efficiency, tiling / cache cost model
dynsys          Newton/chord/Broyden linearisation, Wright-Fisher & Moran chains,
                unfolding (substitution systems), UCB/MCTS, segment trees,
                bounded LTL model checking, second-order (higher-order) logic
dyngen          tree algebra, subtree crossover/mutation, GA, NK landscapes,
                hypergraph Laplacians and spectra
core            lexer + Pratt parser for the eighteen surface forms
interp          evaluator, 133 builtins, and the semantics of each form
compat          Python 3.15 syntax layer (sentinel, frozendict, PEP 798, lazy)
topics16_25     python track for round-2 topics 16-25
topics_a        python track for round-3 topics 8, 20, 21, 22, 25, 28, 31
topics_b        python track for round-3 topics 35, 39, 41, 46, 50, 51, 68
run_dsl         runs dendro/programs/*.dendro  (round 2, 12 forms) and cross-checks
run_dsl3        runs dendro/programs3/*.dendro (round 3, 18 forms) and cross-checks
"""

__version__ = "1.2"
__all__ = ["num", "power", "dynsys", "dyngen", "core", "interp", "compat",
           "topics16_25", "topics_a", "topics_b", "run_dsl", "run_dsl3"]
