"""Run v3.5-M0 no-training feasibility checks (A, B, D, F, G, C, K).

Run from agent-lab/:
    HPC_PFC_RUNS=... .venv/bin/python -m scripts.v35_m0_check --config configs/v35/m0.json --checks A B D
    HPC_PFC_RUNS=... .venv/bin/python -m scripts.v35_m0_check --config configs/v35/m0.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from hpcpfc_lab.model.config import load_json
from hpcpfc_lab.model.v3_m0_check import V3M0Params
from hpcpfc_lab.model.v35_m0_check import (
    ALL_CHECKS,
    V35M0Params,
    check_A,
    check_B,
    check_C,
    check_D,
    check_F,
    check_G,
    check_K,
)
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, table


def format_report(results: dict, checks: list[str], seeds: list[int]) -> str:
    out = []

    if "A" in checks:
        out.append("=== Check A: RLS (R=1, R=8, no gain, no cleanup) vs v3.4 delta ===")
        rows = []
        for arm in ("rls_R1", "rls_R8_off"):
            norm_max = max(results["A"][str(s)][arm]["max_diff_normal"] for s in seeds)
            ow_max = max(results["A"][str(s)][arm]["max_diff_post_jump_overwrite"] for s in seeds)
            ok = all(results["A"][str(s)][arm]["pass_normal_1e-6"] and results["A"][str(s)][arm]["pass_post_ow_1e-3"]
                     for s in seeds)
            rows.append([arm, f"{norm_max:.2e}", f"{ow_max:.2e}", "PASS" if ok else "FAIL"])
        out.append(table(["arm", "max diff (normal, <=1e-6)", "max diff (post-jump ow, <=1e-3)", "status"], rows))
        out.append("")

    if "B" in checks:
        out.append("=== Check B: RLS writes (2-env overlapping) & dual vs exact pinv ===")
        rows = []
        for rk in results["B"][str(seeds[0])]:
            r_all = [results["B"][str(s)][rk] for s in seeds]
            rows.append([
                rk,
                f"{min(r['same_content_untouched'] for r in r_all)}/{r_all[0]['L']}",
                f"{min(r['random_read_back_right'] for r in r_all)}/{r_all[0]['random_rewrites']}",
                f"{min(r['final_all_right'] for r in r_all)}/{r_all[0]['final_total']}",
                f"{max(r['random_other_max_change'] for r in r_all):.2e}",
                f"{max(r['dual_vs_exact_pinv_max_err'] for r in r_all):.2e}",
                "PASS" if all(r["pass_1e-6"] for r in r_all) else "FAIL",
            ])
        out.append(table(["ridge", "same skip", "400 rw ok", "final ok", "other max chg", "vs pinv err", "status"], rows))
        out.append("")

    if "D" in checks:
        out.append("=== Check D: Key novelty nu (min / median / max across 3 seeds x 64 sites) ===")
        rows = []
        for idx in range(len(results["D"][str(seeds[0])]["rows"])):
            rs = [results["D"][str(s)]["rows"][idx] for s in seeds]
            m_e = rs[0]["m_e"]
            j05_max = max(r["jit_0.5"]["max"] for r in rs)
            jmp_max = max(r["actual_jump_centres"]["max"] for r in rs)
            sh1_med = np.mean([r["shift_1"]["median"] for r in rs])
            cr_min = min(r["cross_env"]["min"] for r in rs)
            cr_p5 = np.mean([r["cross_env"]["p5"] for r in rs])
            cr_med = np.mean([r["cross_env"]["median"] for r in rs])
            f01 = np.mean([r["cross_env"]["frac_ge_0.1"] for r in rs])
            f02 = np.mean([r["cross_env"]["frac_ge_0.2"] for r in rs])
            rows.append([f"{m_e:.1f}", f"{j05_max:.4f}", f"{jmp_max:.4f}", f"{sh1_med:.3f}",
                         f"{cr_min:.3f}", f"{cr_p5:.3f}", f"{cr_med:.3f}", f"{f01:.3f}", f"{f02:.3f}"])
        out.append(table(["m_e", "jit0.5 max", "jump max", "1cell med", "xenv min", "xenv p5", "xenv med",
                          "xenv>=0.1", "xenv>=0.2"], rows))
        out.append("")

    if "F" in checks:
        out.append("=== Check F: Content-based jump landing error (mean over 3 seeds; max over seeds) ===")
        rows = []
        n_rows = len(results["F"][str(seeds[0])]["rows"])
        for idx in range(n_rows):
            rs = [results["F"][str(s)]["rows"][idx] for s in seeds]
            r0 = rs[0]
            if r0["jump_decode"] == "stored_rls" and r0["R"] != 8:
                continue                                                   # keep table readable; stored_rls is exact
            bias = "-" if r0["target_env_cell_weight"] is None else f"{np.mean([r['target_env_cell_weight'] for r in rs]):.3f}"
            cq = r0.get("content_query", "w_columns")
            rows.append([
                f"{r0['m_e']:.1f}", str(r0["R"]), str(r0["n_envs"]), f"{cq}+{r0['jump_decode']}",
                f"{np.mean([r['dist_mean'] for r in rs]):.3f}",
                f"{np.mean([r['dist_p95'] for r in rs]):.3f}",
                f"{max(r['dist_max'] for r in rs):.3f}",
                f"{np.mean([r['frac_le_0.1'] for r in rs]):.3f}",
                f"{np.mean([r['read_right'] for r in rs]):.3f}",
                bias,
                str(sum(r["unbound_moved"] for r in rs)),
            ])
        out.append(table(["m_e", "R", "envs", "query+decode", "dist mean", "dist p95", "dist max", "<=0.1",
                          "read ok", "env bias", "unb mv"], rows))
        out.append("")

    if "G" in checks:
        out.append("=== Check G: Noise & global gain drift (3-seed mean) ===")
        rows = []
        n_rows = len(results["G"][str(seeds[0])]["rows"])
        for idx in range(n_rows):
            rs = [results["G"][str(s)]["rows"][idx] for s in seeds]
            r0 = rs[0]
            rows.append([
                r0["arm"], r0["condition"],
                f"{np.mean([r['hit_shared'] for r in rs]):.3f}",
                f"{np.mean([r['hit_carryover'] for r in rs]):.3f}",
                f"{np.mean([r['blank_acc'] for r in rs]):.3f}",
                f"{np.mean([r['share_median'] for r in rs]):.3f}",
                f"{np.mean([r['share_p95'] for r in rs]):.3f}",
            ])
        out.append(table(["arm", "condition", "shared hit", "carryover", "blank", "share med", "share p95"], rows))
        out.append("")

    if "C" in checks:
        out.append("=== Check C + Supp Control 1 (Cleanup vocab ablation; 3-seed mean) ===")
        rows = []
        n_rows = len(results["C"][str(seeds[0])]["rows"])
        for idx in range(n_rows):
            rs = [results["C"][str(s)]["rows"][idx] for s in seeds]
            r0 = rs[0]
            rows.append([
                r0["arm"],
                f"{np.mean([r['acc_A'] for r in rs]):.3f}",
                f"{np.mean([r['acc_B'] for r in rs]):.3f}",
                f"{np.mean([r['acc_carryover'] for r in rs]):.3f}",
                f"{np.mean([r['acc_A_after_400B'] for r in rs]):.3f}",
                f"{np.mean([r['share_A_p95'] for r in rs]):.3f}",
                f"{np.mean([r['carryover_s_median'] for r in rs]):.3f}",
                f"{max(r['a0_strict_own_max'] for r in rs):.3f}/{min(r['a0_strict_co_min'] for r in rs):.3f}",
                f"{np.mean([r['acc_A_noisy'] for r in rs]):.3f}",
                f"{np.mean([r['cos_A_noisy'] for r in rs]):.3f}",
                f"{np.mean([r['n_match_noisy'] for r in rs]):.3f}",
            ])
        out.append(table(["arm", "acc A", "acc B", "carry", "A@400B", "sh p95", "co s", "a0s own/co",
                          "noisy acc", "noisy cos", "noisy n"], rows))
        out.append("")

    if "K" in checks:
        out.append("=== Check K: Two small Turing machines (8-bit counter & palindromes) ===")
        rows = []
        arms = list(results["K"][str(seeds[0])].keys())
        for arm in arms:
            cs = [results["K"][str(s)][arm]["counter"] for s in seeds]
            ps = [results["K"][str(s)][arm]["palindromes"] for s in seeds]
            c_ok = f"{min(c['right'] for c in cs)}/{cs[0]['increments']}"
            nu_vals = [c["write_nu_max"] for c in cs if c["write_nu_max"] is not None]
            nu_str = "-" if not nu_vals else f"{max(nu_vals):.2e}"
            p_accs = [f"L{ps[0][i]['L']}:{min(p[i]['acc'] for p in ps):.3f}" for i in range(len(ps[0]))]
            rows.append([arm, c_ok, nu_str, " ".join(p_accs),
                         str(sum(c["pointer_lost"] for c in cs) + sum(sum(x["pointer_lost"] for x in p) for p in ps))])
        out.append(table(["arm", "counter (min)", "max rw nu", "palindromes (min acc)", "lost"], rows))
        out.append("")

    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v35/m0.json")
    ap.add_argument("--checks", nargs="*", default=list(ALL_CHECKS))
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v35_m0")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    raw = load_json(args.config)
    prm = V35M0Params.from_dict(raw.get("v35_m0", {}))
    v3 = V3M0Params()
    seeds = list(prm.seeds) if args.seeds is None else args.seeds
    checks = [c.upper() for c in args.checks]
    bad = [c for c in checks if c not in ALL_CHECKS]
    if bad:
        ap.error(f"unknown checks {bad}; expected subset of {ALL_CHECKS}")

    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, None, extra={"checks": checks, "seeds": seeds, "threads": args.threads})
    log_f = (run_dir / "log.txt").open("w")

    def log(msg=""):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"run directory: {run_dir}")
    log(f"checks: {checks}; seeds: {seeds}")
    fns = {
        "A": lambda s: check_A(s, v3),
        "B": lambda s: check_B(s, v3, prm),
        "D": lambda s: check_D(s, v3, prm),
        "F": lambda s: check_F(s, v3, prm),
        "G": lambda s: check_G(s, v3, prm),
        "C": lambda s: check_C(s, v3, prm),
        "K": lambda s: check_K(s, v3, prm),
    }

    results = {}
    t_all = time.time()
    for chk in checks:
        t0 = time.time()
        results[chk] = {}
        for s in seeds:
            results[chk][str(s)] = fns[chk](s)
        log(f"  finished check {chk} ({len(seeds)} seeds) in {time.time() - t0:.1f} s")
        (run_dir / "results.json").write_text(json.dumps(results, default=jsonable))

    rep = format_report(results, checks, seeds)
    log("")
    log(rep)
    (run_dir / "report.txt").write_text(rep + "\n")
    log(f"total time: {time.time() - t_all:.1f} s")
    log_f.close()


if __name__ == "__main__":
    main()
