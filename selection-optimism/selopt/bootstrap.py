"""Uncertainty for the contrasts.

1. paired_task_bootstrap: the paired, task-level bootstrap the paper calls for
   (Sec. VI-D design; Sec. VI-F and checklist item 6). Each replicate resamples
   validation task IDs once and test task IDs once, and the SAME resampled IDs
   are used for every harness and every run, so the pairing between harnesses
   is kept. Optionally it also resamples runs within each task and recomputes
   the selection of P* inside every replicate (the "full pipeline" version).

2. wald_intervals_from_counts: the first-order, trial-level Wald intervals used
   in the paper's pilot (Table VI). They treat each split score as an
   independent binomial proportion and add variances. They ignore clustering
   of runs within tasks and the sharing of tasks across harnesses, so their
   real coverage is unknown. Use them only when per-task logs are missing.

Two interval types are returned by the bootstrap:
  percentile: the alpha/2 and 1-alpha/2 quantiles of the replicates;
  centered:   the basic interval [2*est - q_hi, 2*est - q_lo].
The paper warns (Sec. VI-D, Table IV) that neither should be assumed
calibrated when selection is recomputed; check coverage in simulation first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contrasts import compute_contrasts, select_winner

NAMES = ("G_sel", "Psi_ref", "Omega_pool", "Delta_adapt")
Z_975 = 1.959963984540054


@dataclass
class Interval:
    estimate: float
    low: float
    high: float

    def as_dict(self) -> dict:
        return {"estimate": self.estimate, "low": self.low, "high": self.high}


def _scores(y: np.ndarray) -> np.ndarray:
    return np.nanmean(y, axis=-1).mean(axis=-1)


def paired_task_bootstrap(
    pool_val: np.ndarray,
    pool_test: np.ndarray,
    ref_val: np.ndarray,
    ref_test: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    recompute_selection: bool = True,
    resample_runs: bool = False,
    seed: int | None = 0,
) -> dict:
    """Paired task-level bootstrap intervals for all contrasts.

    pool_val:  (B, T_val, K) outcomes of the candidate pool on the validation split
    pool_test: (B, T_test, K) outcomes of the pool on the test (or audit) split
    ref_val:   (T_val, K) outcomes of the frozen reference on validation
    ref_test:  (T_test, K) outcomes of the frozen reference on test (or audit)

    Returns a dict with the point estimates, the replicate array and, for each
    contrast, a percentile and a centered interval.
    """
    pool_val = np.asarray(pool_val, dtype=float)
    pool_test = np.asarray(pool_test, dtype=float)
    ref_val = np.asarray(ref_val, dtype=float)
    ref_test = np.asarray(ref_test, dtype=float)
    rng = np.random.default_rng(seed)

    pv, pt = _scores(pool_val), _scores(pool_test)
    winner = select_winner(pv)
    point = compute_contrasts(pv, pt, _scores(ref_val), _scores(ref_test), winner)
    est = np.array([getattr(point, n) for n in NAMES])

    t_val, k_val = pool_val.shape[1], pool_val.shape[2]
    t_test, k_test = pool_test.shape[1], pool_test.shape[2]
    reps = np.empty((n_boot, len(NAMES)))

    for b in range(n_boot):
        iv = rng.integers(0, t_val, t_val)
        it = rng.integers(0, t_test, t_test)
        yv, yt = pool_val[:, iv, :], pool_test[:, it, :]
        rv, rt = ref_val[iv, :], ref_test[it, :]
        if resample_runs:
            kv = rng.integers(0, k_val, (t_val, k_val))
            kt = rng.integers(0, k_test, (t_test, k_test))
            yv = np.take_along_axis(yv, kv[None, :, :].repeat(yv.shape[0], 0), axis=2)
            yt = np.take_along_axis(yt, kt[None, :, :].repeat(yt.shape[0], 0), axis=2)
            rv = np.take_along_axis(rv, kv, axis=1)
            rt = np.take_along_axis(rt, kt, axis=1)
        sv, st = _scores(yv), _scores(yt)
        w = select_winner(sv) if recompute_selection else winner
        c = compute_contrasts(sv, st, _scores(rv), _scores(rt), w)
        reps[b] = [getattr(c, n) for n in NAMES]

    lo_q, hi_q = np.quantile(reps, [alpha / 2, 1 - alpha / 2], axis=0)
    out = {"estimates": dict(zip(NAMES, est.tolist())), "replicates": reps,
           "percentile": {}, "centered": {}}
    for j, n in enumerate(NAMES):
        out["percentile"][n] = Interval(est[j], lo_q[j], hi_q[j])
        out["centered"][n] = Interval(est[j], 2 * est[j] - hi_q[j], 2 * est[j] - lo_q[j])
    return out


def _var(successes: float, trials: float) -> tuple[float, float]:
    p = successes / trials
    return p, p * (1 - p) / trials


def wald_intervals_from_counts(
    winner_val: tuple[float, float],
    winner_test: tuple[float, float],
    ref_val: tuple[float, float],
    ref_test: tuple[float, float],
    pool_val: tuple[float, float],
    pool_test: tuple[float, float],
    z: float = Z_975,
) -> dict:
    """Trial-level Wald intervals, as in the paper's Table VI.

    Each argument is (successes, trials) for one split score. Returns, for each
    contrast, an Interval in proportion units (multiply by 100 for points).
    """
    (a, va), (b, vb) = _var(*winner_val), _var(*winner_test)
    (c, vc), (d, vd) = _var(*ref_val), _var(*ref_test)
    (e, ve), (f, vf) = _var(*pool_val), _var(*pool_test)

    parts = {
        "G_sel": (a - b, va + vb),
        "Psi_ref": ((a - c) - (b - d), va + vb + vc + vd),
        "Omega_pool": ((a - e) - (b - f), va + vb + ve + vf),
        "Delta_adapt": ((e - f) - (c - d), ve + vf + vc + vd),
    }
    out = {}
    for name, (est, var) in parts.items():
        half = z * np.sqrt(var)
        out[name] = Interval(float(est), float(est - half), float(est + half))
    return out
