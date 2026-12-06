"""Recompute the real-agent pilot's contrasts and Wald intervals (Table VI)
from the aggregate success counts reported in the paper (Sec. V-B, VI-F).

The pilot used 10 validation and 10 test tasks with K = 12 runs per task,
so each harness has 120 runs per split and the pool mean has 1,200:

    selected P*      val 78/120 (65.0%)    test 48/120 (40.0%)
    reference P0     val 48/120 (40.0%)    test 35/120 (29.2%)
    pool mean        val 630/1200 (52.5%)  test 433/1200 (36.1%)

Per-task paired logs of the pilot were not retained, so a task-clustered
bootstrap cannot be computed for it. These are the paper's first-order,
trial-level Wald intervals (see selopt.bootstrap.wald_intervals_from_counts).

Usage:
    python scripts/pilot_table6.py
"""

from __future__ import annotations

from _common import RESULTS, pp, print_table, write_csv
from selopt.bootstrap import wald_intervals_from_counts

COUNTS = {
    "winner_val": (78, 120),
    "winner_test": (48, 120),
    "ref_val": (48, 120),
    "ref_test": (35, 120),
    "pool_val": (630, 1200),
    "pool_test": (433, 1200),
}


def main() -> None:
    res = wald_intervals_from_counts(**COUNTS)
    header = ["contrast", "estimate_pp", "ci_low_pp", "ci_high_pp"]
    rows = [[n, pp(iv.estimate), pp(iv.low), pp(iv.high)] for n, iv in res.items()]
    print_table(header, rows)
    out = RESULTS / "pilot_table6.csv"
    write_csv(out, header, rows)
    print(f"\nwrote {out.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
