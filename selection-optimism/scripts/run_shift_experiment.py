"""Validation-shift experiment (the analogue of Table III).

Validation success probabilities are shifted up by s; test is not shifted.
The target stays the optimism net of the shift, so G_sel should absorb s
while Psi_ref stays unbiased.

Usage:
    python scripts/run_shift_experiment.py
    python scripts/run_shift_experiment.py --runs 4000 --shifts 0 0.05 0.10

Writes results/shift_experiment.csv (percentage points).
"""

from __future__ import annotations

import argparse

from _common import RESULTS, pp, print_table, write_csv
from selopt.simulate import run_condition


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--shifts", type=float, nargs="+", default=[0.0, 0.05, 0.10])
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    header = ["regime", "shift_s", "bias_G_sel", "bias_Psi_ref", "bias_Omega_pool",
              "rmse_G_sel", "rmse_Psi_ref", "rmse_Omega_pool"]
    rows = []
    for regime, label in [("separated", "Separated"), ("reused_task", "Reused (demos)")]:
        for i, s in enumerate(args.shifts):
            r = run_condition(2, regime, args.budget, args.runs, seed=args.seed + i, shift=s)
            rows.append([label, pp(s), *(pp(x) for x in r["bias"]), *(pp(x) for x in r["rmse"])])
    print_table(header, rows)
    out = RESULTS / "shift_experiment.csv"
    write_csv(out, header, rows)
    print(f"\nwrote {out.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
