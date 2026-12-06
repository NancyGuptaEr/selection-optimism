"""Reading and writing per-run evaluation traces.

A trace is a CSV file with one row per (harness, split, task, run):

    harness_id,role,split,task_id,run,success
    cand_00,candidate,val,task_017,0,1
    ref,reference,test,task_342,3,0

role    candidate (a member of the pool C) or reference (the frozen P0)
split   val, test, or audit (audit is used in place of test when present)
success 0 or 1, the verified success of that run

These are the task-level paired logs the paper recommends keeping
(checklist item 7). load_trace turns a trace into the arrays that
selopt.bootstrap.paired_task_bootstrap expects.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIELDS = ("harness_id", "role", "split", "task_id", "run", "success")


@dataclass
class TraceArrays:
    candidates: list[str]
    val_tasks: list[str]
    test_tasks: list[str]
    pool_val: np.ndarray   # (B, T_val, K)
    pool_test: np.ndarray  # (B, T_test, K)
    ref_val: np.ndarray    # (T_val, K)
    ref_test: np.ndarray   # (T_test, K)


def write_trace(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS})


def load_trace(path: str | Path, test_split: str = "test") -> TraceArrays:
    """Load a trace CSV into arrays. Missing runs become NaN.

    test_split: which split plays the role of "test" ("test" or "audit").
    """
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("empty trace")
    missing = set(FIELDS) - set(rows[0])
    if missing:
        raise ValueError(f"trace is missing columns: {sorted(missing)}")

    refs = {r["harness_id"] for r in rows if r["role"] == "reference"}
    if len(refs) != 1:
        raise ValueError("trace must contain exactly one reference harness")
    ref_id = refs.pop()
    cands = sorted({r["harness_id"] for r in rows if r["role"] == "candidate"})
    if not cands:
        raise ValueError("trace contains no candidates")

    def tasks(split):
        return sorted({r["task_id"] for r in rows if r["split"] == split})

    vt, tt = tasks("val"), tasks(test_split)
    if not vt or not tt:
        raise ValueError(f"trace needs rows for split 'val' and split '{test_split}'")
    k = 1 + max(int(r["run"]) for r in rows)

    hidx = {h: i for i, h in enumerate(cands)}
    vidx = {t: i for i, t in enumerate(vt)}
    tidx = {t: i for i, t in enumerate(tt)}
    pool_val = np.full((len(cands), len(vt), k), np.nan)
    pool_test = np.full((len(cands), len(tt), k), np.nan)
    ref_val = np.full((len(vt), k), np.nan)
    ref_test = np.full((len(tt), k), np.nan)

    for r in rows:
        y = float(r["success"])
        if y not in (0.0, 1.0):
            raise ValueError(f"success must be 0 or 1, got {r['success']!r}")
        run = int(r["run"])
        if r["split"] == "val":
            ti, ref_arr, pool_arr = vidx[r["task_id"]], ref_val, pool_val
        elif r["split"] == test_split:
            ti, ref_arr, pool_arr = tidx[r["task_id"]], ref_test, pool_test
        else:
            continue
        if r["harness_id"] == ref_id:
            ref_arr[ti, run] = y
        else:
            pool_arr[hidx[r["harness_id"]], ti, run] = y

    return TraceArrays(cands, vt, tt, pool_val, pool_test, ref_val, ref_test)
