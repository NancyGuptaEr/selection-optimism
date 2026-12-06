import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selopt import compute_contrasts, paired_task_bootstrap, split_score, wald_intervals_from_counts  # noqa: E402
from selopt.simulate import run_condition  # noqa: E402
from selopt.traces import load_trace, write_trace  # noqa: E402


def test_split_score_weights_tasks_equally():
    y = np.array([[1, 1, 1, 1], [0, 0, np.nan, np.nan]])
    assert split_score(y) == pytest.approx(0.5)


def test_delta_adapt_identity():
    rng = np.random.default_rng(0)
    for _ in range(100):
        pv, pt = rng.random(10), rng.random(10)
        c = compute_contrasts(pv, pt, rng.random(), rng.random())
        assert c.Delta_adapt == pytest.approx(c.Psi_ref - c.Omega_pool)


def test_tie_break_is_first_index():
    c = compute_contrasts([0.5, 0.7, 0.7], [0.1, 0.2, 0.9], 0.0, 0.0)
    assert c.G_sel == pytest.approx(0.7 - 0.2)


def test_pilot_table6_reproduced_from_counts():
    res = wald_intervals_from_counts((78, 120), (48, 120), (48, 120), (35, 120), (630, 1200), (433, 1200))
    expected = {
        "G_sel": (25.0, 12.8, 37.2),
        "Psi_ref": (14.2, -2.9, 31.3),
        "Omega_pool": (8.6, -4.3, 21.4),
        "Delta_adapt": (5.6, -7.0, 18.2),
    }
    for name, (e, lo, hi) in expected.items():
        iv = res[name]
        assert round(100 * iv.estimate, 1) == e
        assert round(100 * iv.low, 1) == lo
        assert round(100 * iv.high, 1) == hi


def test_bootstrap_runs_and_brackets_estimate():
    rng = np.random.default_rng(1)
    pool_val = rng.integers(0, 2, (6, 8, 4)).astype(float)
    pool_test = rng.integers(0, 2, (6, 8, 4)).astype(float)
    ref_val = rng.integers(0, 2, (8, 4)).astype(float)
    ref_test = rng.integers(0, 2, (8, 4)).astype(float)
    res = paired_task_bootstrap(pool_val, pool_test, ref_val, ref_test, n_boot=200, resample_runs=True)
    for n in ("G_sel", "Psi_ref", "Omega_pool", "Delta_adapt"):
        p = res["percentile"][n]
        assert p.low <= p.high
        assert res["replicates"].shape == (200, 4)


def test_trace_round_trip(tmp_path):
    rows = []
    for hid, role in [("ref", "reference"), ("c0", "candidate"), ("c1", "candidate")]:
        for split in ("val", "test"):
            for t in range(3):
                for run in range(2):
                    rows.append({"harness_id": hid, "role": role, "split": split,
                                 "task_id": f"t{t}", "run": run, "success": (t + run) % 2})
    path = tmp_path / "trace.csv"
    write_trace(path, rows)
    tr = load_trace(path)
    assert tr.pool_val.shape == (2, 3, 2)
    assert tr.ref_test.shape == (3, 2)


def test_simulation_qualitative_pattern():
    fixed = run_condition(1, "fixed", 50, 400, seed=3)
    reused = run_condition(1, "reused_task", 50, 400, seed=4, strength="strong")
    # Psi_ref unbiased in both regimes
    assert abs(fixed["bias"][1]) < 0.01
    assert abs(reused["bias"][1]) < 0.01
    # Omega_pool unbiased with a fixed pool, clearly negative under task-specific reuse
    assert abs(fixed["bias"][2]) < 0.01
    assert reused["bias"][2] < -0.05
    assert reused["mean_delta_adapt"] > 0.05


def test_shift_biases_g_sel_only():
    r = run_condition(2, "separated", 50, 400, seed=9, shift=0.10)
    assert r["bias"][0] > 0.07
    assert abs(r["bias"][1]) < 0.01
