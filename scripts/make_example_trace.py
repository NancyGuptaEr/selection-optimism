"""Write a SYNTHETIC example trace in the format selopt.traces expects.

The trace has the same shape as the paper's pilot (10 validation tasks,
10 test tasks, 12 runs per task, 10 candidates plus one frozen reference),
but every outcome is drawn from the Setup 1 simulator with task-specific
feedback reuse. It is NOT data from the real-agent pilot and its numbers do
not match Table VI. Its purpose is to show the file format and to exercise
the paired task-level bootstrap end to end.

Usage:
    python scripts/make_example_trace.py
    python scripts/make_example_trace.py --out data/example_trace_synthetic.csv --seed 3
"""

from __future__ import annotations

import argparse

import numpy as np

from _common import ROOT
from selopt.simulate import Setup1Config, SplitSizes, simulate_setup1
from selopt.traces import write_trace


def _runs_from_rate(rng, rate, k):
    ones = int(round(rate * k))
    v = np.array([1] * ones + [0] * (k - ones))
    rng.shuffle(v)
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data" / "example_trace_synthetic.csv"))
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    k = 12
    cfg = Setup1Config(sizes=SplitSizes(n_val=10, n_test=10, n_fb=10, runs_per_task=k))
    rng = np.random.default_rng(args.seed)
    batch = simulate_setup1(cfg, "reused_task", budget=10, n_runs=1, rng=rng, strength="mild")

    rows = []

    def add(hid, role, split, rates):
        for t, rate in enumerate(rates):
            for run, y in enumerate(_runs_from_rate(rng, float(rate), k)):
                rows.append({"harness_id": hid, "role": role, "split": split,
                             "task_id": f"{split}_task_{t:02d}", "run": run, "success": int(y)})

    add("ref", "reference", "val", batch.ref_val[0])
    add("ref", "reference", "test", batch.ref_test[0])
    for j in range(batch.pool_val.shape[1]):
        add(f"cand_{j:02d}", "candidate", "val", batch.pool_val[0, j])
        add(f"cand_{j:02d}", "candidate", "test", batch.pool_test[0, j])

    write_trace(args.out, rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
