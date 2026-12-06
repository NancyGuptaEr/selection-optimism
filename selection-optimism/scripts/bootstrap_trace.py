"""Contrasts and paired task-level bootstrap intervals for a logged run.

Point this at your own trace CSV (format in selopt/traces.py) to get G_sel,
Psi_ref, Omega_pool and Delta_adapt with percentile and centered 95%
intervals. The same resampled task IDs are shared across all harnesses and
runs. By default the selection of P* is recomputed in every replicate.

Usage:
    python scripts/bootstrap_trace.py data/example_trace_synthetic.csv
    python scripts/bootstrap_trace.py my_trace.csv --split audit --boot 5000
    python scripts/bootstrap_trace.py my_trace.csv --fixed-winner --resample-runs

Writes results/<trace name>_bootstrap.csv (percentage points).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import RESULTS, pp, print_table, write_csv
from selopt.bootstrap import NAMES, paired_task_bootstrap
from selopt.traces import load_trace


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--split", default="test", help="split used as 'test': test or audit")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--fixed-winner", action="store_true", help="do not recompute P* in replicates")
    ap.add_argument("--resample-runs", action="store_true", help="also resample runs within tasks")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tr = load_trace(args.trace, test_split=args.split)
    res = paired_task_bootstrap(tr.pool_val, tr.pool_test, tr.ref_val, tr.ref_test,
                                n_boot=args.boot, recompute_selection=not args.fixed_winner,
                                resample_runs=args.resample_runs, seed=args.seed)
    print(f"{len(tr.candidates)} candidates, {len(tr.val_tasks)} val tasks, "
          f"{len(tr.test_tasks)} {args.split} tasks, {tr.pool_val.shape[2]} runs per task\n")
    header = ["contrast", "estimate_pp", "percentile_low", "percentile_high", "centered_low", "centered_high"]
    rows = []
    for n in NAMES:
        p, c = res["percentile"][n], res["centered"][n]
        rows.append([n, pp(p.estimate), pp(p.low), pp(p.high), pp(c.low), pp(c.high)])
    print_table(header, rows)
    out = RESULTS / f"{Path(args.trace).stem}_bootstrap.csv"
    write_csv(out, header, rows)
    print(f"\nwrote {out.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
