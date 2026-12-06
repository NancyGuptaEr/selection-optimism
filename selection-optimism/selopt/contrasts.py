"""The three contrasts and the adaptation diagnostic (paper Eqs. 2-5).

    G_sel       = val(P*) - test(P*)
    Psi_ref     = [val(P*) - val(P0)] - [test(P*) - test(P0)]
    Omega_pool  = [val(P*) - mean_val(C)] - [test(P*) - mean_test(C)]
    Delta_adapt = [mean_val(C) - mean_test(C)] - [val(P0) - test(P0)]

Delta_adapt equals Psi_ref - Omega_pool exactly; this is an identity.
In the audit protocol (paper Sec. V-C) the audit split plays the role of "test".
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class Contrasts:
    G_sel: float
    Psi_ref: float
    Omega_pool: float
    Delta_adapt: float

    def as_dict(self) -> dict:
        return asdict(self)


def select_winner(val_scores: np.ndarray) -> int:
    """Index of the candidate with the highest validation score.

    Ties are broken by the lowest index. This rule is fixed in advance, as the
    paper requires; change it here, before any run, if you need another rule.
    """
    val_scores = np.asarray(val_scores, dtype=float)
    return int(np.flatnonzero(val_scores == val_scores.max())[0])


def compute_contrasts(
    pool_val: np.ndarray,
    pool_test: np.ndarray,
    ref_val: float,
    ref_test: float,
    winner: int | None = None,
) -> Contrasts:
    """Compute all contrasts from split scores.

    pool_val, pool_test: split scores of every candidate in C (winner included).
    ref_val, ref_test:   split scores of the frozen reference P0 (not in C).
    winner:              index of P* in the pool; selected on pool_val if None.
    """
    pool_val = np.asarray(pool_val, dtype=float)
    pool_test = np.asarray(pool_test, dtype=float)
    if pool_val.shape != pool_test.shape:
        raise ValueError("pool_val and pool_test must have the same shape")
    if winner is None:
        winner = select_winner(pool_val)

    sv, st = pool_val[winner], pool_test[winner]
    mv, mt = pool_val.mean(), pool_test.mean()

    g_sel = sv - st
    psi_ref = (sv - ref_val) - (st - ref_test)
    omega_pool = (sv - mv) - (st - mt)
    delta_adapt = (mv - mt) - (ref_val - ref_test)
    return Contrasts(float(g_sel), float(psi_ref), float(omega_pool), float(delta_adapt))
