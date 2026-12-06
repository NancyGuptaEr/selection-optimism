"""Bias of each contrast against ground-truth optimism (the analogue of Table II).

Usage:
    python scripts/run_bias_table.py                 # quick: 500 runs per cell
    python scripts/run_bias_table.py --runs 4000     # the paper's run count
    python scripts/run_bias_table.py --budgets 20 50 100

Writes results/bias_table.csv. All values are in percentage points.
"""

from __future__ import annotations

import argparse

from _common import RESULTS, pp, print_table, write_csv
from selopt.simulate import run_condition

CELLS = [
    (1, "fixed", "strong", "Fixed pool"),
    (1, "separated", "strong", "Separated feedback"),
    (1, "reused_score", "strong", "Reused, score only"),
    (1, "reused_task", "mild", "Reused, mild task-specific"),
    (1, "reused_task", "strong", "Reused, strong task-specific"),
    (2, "fixed", "strong", "Fixed pool"),
    (2, "separated", "strong", "Separated feedback (demos)"),
    (2, "reused_score", "strong", "Reused, score only"),
    (2, "reused_task", "strong", "Reused (demos)"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--budgets", type=int, nargs="+", default=[100])
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    header = ["setup", "regime", "B", "target_b", "bias_G_sel", "bias_Psi_ref",
              "bias_Omega_pool", "mean_Delta_adapt", "rmse_G_sel", "rmse_Psi_ref", "rmse_Omega_pool"]
    rows = []
    for budget in args.budgets:
        for i, (setup, regime, strength, label) in enumerate(CELLS):
            r = run_condition(setup, regime, budget, args.runs,
                              seed=args.seed + 1000 * budget + i, strength=strength)
            rows.append([setup, label, budget, pp(r["target_b"]),
                         *(pp(x) for x in r["bias"]), pp(r["mean_delta_adapt"]),
                         *(pp(x) for x in r["rmse"])])
    print_table(header[:8], [row[:8] for row in rows])
    out = RESULTS / "bias_table.csv"
    write_csv(out, header, rows)
    print(f"\nwrote {out.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
