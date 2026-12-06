"""Coverage of nominal 95% bootstrap intervals for the optimism b
(the analogue of Sec. VI-D and Table IV).

For each simulated run, a paired task-level bootstrap is computed with the
selection of P* recomputed inside every replicate. The script reports how
often the percentile and the centered intervals contain b, the average
realized optimism over all runs of the cell.

Usage:
    python scripts/run_bootstrap_coverage.py                # quick
    python scripts/run_bootstrap_coverage.py --runs 300 --boot 1000

With 300 runs, each coverage value has a Monte Carlo error of about
+/- 2.5 points at a true coverage of 95%. Writes results/bootstrap_coverage.csv.
"""

from __future__ import annotations

import argparse

import numpy as np

from _common import RESULTS, print_table, write_csv
from selopt.bootstrap import NAMES, paired_task_bootstrap
from selopt.simulate import Setup2Config, contrasts_and_target, simulate_setup2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    cfg = Setup2Config()
    header = ["regime", *(f"percentile_{n}" for n in NAMES[:3]), *(f"centered_{n}" for n in NAMES[:3])]
    rows = []
    for i, (regime, label) in enumerate([("fixed", "Fixed pool"), ("separated", "Separated feedback"),
                                          ("reused_score", "Reused, score only"),
                                          ("reused_task", "Reused (demos)")]):
        rng = np.random.default_rng(args.seed + i)
        batch = simulate_setup2(cfg, regime, args.budget, args.runs, rng)
        _, realized = contrasts_and_target(batch)
        b = realized.mean()
        hit_p = np.zeros(3)
        hit_c = np.zeros(3)
        for r in range(args.runs):
            res = paired_task_bootstrap(
                batch.pool_val[r][..., None], batch.pool_test[r][..., None],
                batch.ref_val[r][..., None], batch.ref_test[r][..., None],
                n_boot=args.boot, recompute_selection=True, seed=r)
            for j, n in enumerate(NAMES[:3]):
                p, c = res["percentile"][n], res["centered"][n]
                hit_p[j] += p.low <= b <= p.high
                hit_c[j] += c.low <= b <= c.high
        rows.append([label, *np.round(hit_p / args.runs, 2), *np.round(hit_c / args.runs, 2)])
    print_table(header, rows)
    out = RESULTS / "bootstrap_coverage.csv"
    write_csv(out, header, rows)
    print(f"\nwrote {out.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
