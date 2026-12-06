"""Violating the reference assumption A3 (the analogue of Sec. VI-C).

The reference P0 is given a validation-specific excess h0 (it is "pre-tuned"
on the validation tasks). Psi_ref should then be biased by about -h0.

Usage:
    python scripts/run_reference_violation.py
    python scripts/run_reference_violation.py --runs 4000 --excess 0 0.05 0.10

Writes results/reference_violation.csv (percentage points).
"""

from __future__ import annotations

import argparse

from _common import RESULTS, pp, print_table, write_csv
from selopt.simulate import run_condition


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--excess", type=float, nargs="+", default=[0.0, 0.05, 0.10])
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    header = ["h0", "target_b", "bias_Psi_ref"]
    rows = []
    for i, h0 in enumerate(args.excess):
        r = run_condition(2, "reused_task", args.budget, args.runs, seed=args.seed + i, ref_excess=h0)
        rows.append([pp(h0), pp(r["target_b"]), pp(r["bias"][1])])
    print_table(header, rows)
    out = RESULTS / "reference_violation.csv"
    write_csv(out, header, rows)
    print(f"\nwrote {out.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
