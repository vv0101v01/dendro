"""Run the Dendro topic programs and cross-check them against the python track."""
from __future__ import annotations

import json
import os
import time

from .interp import run
from .topics16_25 import compute_all, jsonable, shared_reference

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = [
    ("T16", "t16_consistency"),
    ("T17", "t17_subtree"),
    ("T18", "t18_typed_ast"),
    ("T19", "t19_spectral"),
    ("T20", "t20_robust"),
    ("T21", "t21_pedigree"),
    ("T22", "t22_species"),
    ("T23", "t23_branch_size"),
    ("T24", "t24_limit_tree"),
    ("T25", "t25_orbits"),
]

# (topic, quantity, dsl export name, key in shared_reference, tolerance, analytic form)
CROSSCHECK = [
    ("T16", "diamond defect (bad net)", "out_residual_bad", ("t16", "residual_bad"), 1e-12,
     "||F-G||_F"),
    ("T16", "defect / bound ratio", "out_defect_ratio", ("t16", "defect_ratio"), 1e-12,
     "delta / (||R|| ||F-G||) <= 1"),
    ("T17", "path-sum error", "out_path_sum_err", None, 1e-12,
     "h(root) = sum_v (prod W) a_v"),
    ("T17", "jacobian error", "out_jac_err", None, 1e-5,
     "d h / d a_leaf = W^depth"),
    ("T18", "iterations / AST height", "out_iters_over_height", None, 0.3,
     "kleene depth = height"),
    ("T19", "spectral radius", "out_rho", ("t19", "rho"), 1e-9, "rho(A)"),
    ("T19", "gelfand gap", "out_gelfand_gap", ("t19", "gelfand_gap"), 0.01,
     "rho = lim ||A^k||^{1/k}"),
    ("T19", "lfp contraction (b*rho)", "out_contraction", ("t19", "contraction_b05"), 0.02,
     "0.5 * rho"),
    ("T20", "distance to instability", "out_dist_inst", ("t20", "dist_inst"), 1e-9,
     "|Re lam| |y^T x|"),
    ("T20", "eigenvalue condition", "out_kappa", ("t20", "kappa"), 1e-6, "1/|y^T x|"),
    ("T21", "Henderson residual", "out_tdt_err", None, 1e-12, "A = T D T^T"),
    ("T21", "inbreeding F", "out_inbreeding", ("t21", "inbreeding"), 1e-12, "1/4 (full sibs)"),
    ("T22", "singularity radius", "out_rho", ("t22", "rho"), 1e-12, "rho = 1/4"),
    ("T22", "lagrange constant error", "out_lagrange_err", ("t22", "lagrange_err"), 1e-4,
     "C = 1/sqrt(pi)"),
    ("T23", "branch-size tail slope", "out_tail_slope", ("t23", "tail_slope"), 0.05, "-2"),
    ("T23", "clade count total", "out_total", ("t23", "total"), 1e-6, "n-2"),
    ("T24", "yaglom constant n*P(alive)", "out_yaglom120", ("t24", "yaglom120"), 1e-6, "2/sigma^2 = 3"),
    ("T24", "clade law value", "out_clade2", ("t24", "clade2"), 1e-12, "2/(k(k+1))"),
    ("T25", "LD rate gap", "out_ld_gap", ("t25", "ld_gap"), 1e-9, "log(1-r)"),
    ("T25", "manifold slope gap", "out_manifold_gap", ("t25", "manifold_gap"), 1e-4,
     "log(lam_s/lam_u)"),
    ("T25", "lyapunov (delay embedding)", "out_lyapunov", ("t25", "lyapunov"), 0.02,
     "delay embedding preserves lambda"),
]


# reference used when the python track has no matching object (track = analytic)
EXPECT = {
    ("T18", "out_iters_over_height"): 1.25,
}


def main(quick: bool = False) -> dict:
    ref = shared_reference()
    py = jsonable(compute_all(quick=quick))
    programs = []
    total_claims = total_failed = total_forall = total_forall_failed = 0
    exports: dict[str, dict] = {}
    for topic, name in PROGRAMS:
        path = os.path.join(HERE, "programs", name + ".dendro")
        src = open(path, encoding="utf-8").read()
        t0 = time.perf_counter()
        ns, env = run(src)
        dt = time.perf_counter() - t0
        log = env["_result_log"]
        claims = [r for r in log if r.get("kind") == "claim"]
        foralls = [r for r in log if r.get("kind") == "forall"]
        kernels = [r for r in log if r.get("kind") == "kernel"]
        orbits = [r for r in log if r.get("kind") == "orbit"]
        lfps = [r for r in log if r.get("kind") == "lfp"]
        certs = [r for r in log if r.get("kind") in ("cert", "robust")]
        exports[name] = {k: v for k, v in ns.items() if k.startswith("out_")}
        total_claims += len(claims)
        total_failed += sum(1 for c in claims if not c["holds"])
        total_forall += len(foralls)
        total_forall_failed += sum(1 for f in foralls if not f["holds"])
        programs.append({
            "topic": topic, "program": name + ".dendro", "seconds": dt,
            "lines": src.count("\n") + 1,
            "claims": [{"name": c["name"], "holds": c["holds"], "value": jsonable(c["value"])}
                       for c in claims],
            "forall": [{"holds": f["holds"], "n": f["n"], "witness": f["witness"]}
                       for f in foralls],
            "kernels": [{k: jsonable(v) for k, v in kn.items()
                         if k not in ("naive", "lanes_run")} for kn in kernels],
            "orbits": [{"steps": o["steps"], "rate": jsonable(o["rate"]),
                        "final": jsonable(o["final"])} for o in orbits],
            "lfps": [{"iters": l["iters"], "contraction": jsonable(l["contraction"]),
                      "a_posteriori_bound": jsonable(l["a_posteriori_bound"])} for l in lfps],
            "certificates": [{k: jsonable(v) for k, v in c.items() if k != "eigenvalues"}
                             for c in certs],
        })

    rows = []
    for topic, label, dsl_key, ref_key, tol, analytic in CROSSCHECK:
        prog = dict(PROGRAMS)[topic]
        dsl_val = exports[prog].get(dsl_key)
        if ref_key is not None:
            py_val = ref[ref_key[0]][ref_key[1]]
        else:
            py_val = EXPECT.get((topic, dsl_key), 0.0)
        if isinstance(dsl_val, float) or isinstance(py_val, float):
            diff = abs(float(dsl_val) - float(py_val))
            agree = diff <= tol
        else:
            diff = None
            agree = dsl_val == py_val
        rows.append({"topic": topic, "quantity": label, "dsl": jsonable(dsl_val),
                     "python": jsonable(py_val), "abs_diff": jsonable(diff),
                     "tolerance": tol, "agree": bool(agree), "analytic": analytic})

    summary = {
        "programs": programs,
        "crosscheck": rows,
        "totals": {
            "programs": len(programs),
            "claims": total_claims, "claims_failed": total_failed,
            "forall": total_forall, "forall_failed": total_forall_failed,
            "crosscheck": len(rows),
            "crosscheck_agreed": sum(1 for r in rows if r["agree"]),
            "seconds": sum(p["seconds"] for p in programs),
        },
        "python_track": py,
    }
    out_dir = os.path.join(os.path.dirname(HERE), "report2")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dsl_results.json"), "w", encoding="utf-8") as f:
        json.dump(jsonable(summary), f, ensure_ascii=False, indent=1)
    return summary


if __name__ == "__main__":
    import sys
    s = main(quick="--quick" in sys.argv)
    print("claims", s["totals"]["claims"], "failed", s["totals"]["claims_failed"])
    print("forall", s["totals"]["forall"], "failed", s["totals"]["forall_failed"])
    print("crosscheck", s["totals"]["crosscheck_agreed"], "/", s["totals"]["crosscheck"])
    for r in s["crosscheck"]:
        print(f"  {r['topic']} {r['quantity']:32s} dsl={r['dsl']!s:>22} py={r['python']!s:>22} "
              f"diff={r['abs_diff']!s:>12} {'OK' if r['agree'] else 'XX'}")
