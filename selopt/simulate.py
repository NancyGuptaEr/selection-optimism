"""Controlled simulations with known ground truth (paper Sec. V-A).

Two author-style setups are implemented from the paper's description:

Setup 1 (imposed mechanism). The logit of success is the sum of a candidate
term, a task term, a candidate-task interaction and a patch term. Children
inherit a fraction phi of their parent's interactions (and patches). In
task-specific feedback regimes a logit patch is added on the feedback tasks
the parent failed; "mild" and "strong" differ only in the patch strength.

Setup 2 (feature model). A harness is a feature vector x in R^8; each task has
a weight vector w_t = mu + noise. Shared structure in mu allows genuine
improvement; task-specific noise allows overfitting. The optimizer mutates
high-scoring parents and, in demonstration regimes, moves toward the weight
vectors of failed tasks.

Regimes (paper Sec. V-A):
  fixed           candidates generated without any feedback
  separated       adaptive search; feedback only from dedicated feedback tasks
  reused_score    adaptive search reusing only aggregate validation scores
  reused_task     adaptive search reusing task-level validation failures
                  (Setup 1: patches, strength "mild" or "strong";
                   Setup 2: demonstrations)

The numerical constants below are this implementation's choices. The paper
does not list every constant, so the size of each effect here differs from the
paper's tables; the direction and the ordering of the effects are what these
simulations are meant to reproduce. All constants are in the two Config
classes, so they can be changed and reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contrasts import select_winner  # noqa: F401  (documented tie rule)

REGIMES = ("fixed", "separated", "reused_score", "reused_task")

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(64)
_GH_W = _GH_W / _GH_W.sum()


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _expected_sigmoid(mean, sd):
    """E[sigmoid(mean + sd * Z)], Z ~ N(0, 1), by Gauss-Hermite quadrature."""
    mean = np.asarray(mean, dtype=float)
    sd = np.asarray(sd, dtype=float)
    z = mean[..., None] + sd[..., None] * _GH_X
    return (_sigmoid(z) * _GH_W).sum(axis=-1)


@dataclass
class SplitSizes:
    n_val: int = 20
    n_test: int = 50
    n_fb: int = 40
    runs_per_task: int = 5


@dataclass
class Setup1Config:
    sizes: SplitSizes = field(default_factory=SplitSizes)
    mu0: float = -0.2          # starting candidate term (logit)
    sd_init: float = 0.25      # spread of candidate terms in a fixed pool
    sd_step: float = 0.10      # genuine change of the candidate term per child
    sd_task: float = 1.2       # task term
    sd_int: float = 0.9        # candidate-task interaction
    phi: float = 0.7           # fraction of interactions and patches inherited
    patch: dict = field(default_factory=lambda: {"mild": 0.8, "strong": 2.0})


@dataclass
class Setup2Config:
    sizes: SplitSizes = field(default_factory=SplitSizes)
    dim: int = 8
    bias: float = -0.3         # intercept of the logit
    mu_scale: float = 0.6      # norm of the shared weight vector mu
    sd_w: float = 0.9          # task-specific weight noise (per coordinate)
    sd_init: float = 0.25      # spread of starting feature vectors
    sd_step: float = 0.12      # mutation step
    demo_step: float = 0.35    # step toward failed tasks' weight vectors
    x_max: float = 2.5         # feature vectors are kept inside this norm


@dataclass
class RunBatch:
    """Per-task success rates (outcomes averaged over runs) for a batch of runs.

    pool_val  (R, B, T_val)   pool_test (R, B, T_test)
    ref_val   (R, T_val)      ref_test  (R, T_test)
    true_quality (R, B)       population success rate R(P_j)
    applied_shift (R, B)      shift actually added to each candidate's val score
    """
    pool_val: np.ndarray
    pool_test: np.ndarray
    ref_val: np.ndarray
    ref_test: np.ndarray
    true_quality: np.ndarray
    applied_shift: np.ndarray


def _draw_rates(rng, p, k):
    return rng.binomial(k, p).astype(np.float32) / k


def _shift(p, s):
    return np.clip(p + s, 0.0, 1.0)


def simulate_setup1(cfg: Setup1Config, regime: str, budget: int, n_runs: int,
                    rng: np.random.Generator, strength: str = "strong",
                    shift: float = 0.0, ref_excess: float = 0.0) -> RunBatch:
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    sz, R, B = cfg.sizes, n_runs, budget
    tv, tt, tf, k = sz.n_val, sz.n_test, sz.n_fb, sz.runs_per_task
    T = tv + tt + tf
    sv, st, sf = slice(0, tv), slice(tv, tv + tt), slice(tv + tt, T)
    a = np.sqrt(1 - cfg.phi ** 2)
    patch_strength = 0.0
    if regime == "separated" or regime == "reused_task":
        patch_strength = cfg.patch[strength]

    d = rng.normal(0, cfg.sd_task, (R, T))
    sd_tot = np.sqrt(cfg.sd_task ** 2 + cfg.sd_int ** 2)

    # frozen reference P0: the starting harness, fixed before any search
    q0 = np.full(R, cfg.mu0)
    i0 = rng.normal(0, cfg.sd_int, (R, T))
    p0 = _sigmoid(q0[:, None] + d + i0)
    ref_val = _draw_rates(rng, _shift(p0[:, sv], shift + ref_excess), k)
    ref_test = _draw_rates(rng, p0[:, st], k)
    ref_fb = _draw_rates(rng, p0[:, sf], k)

    q = np.empty((R, B))
    inter = np.empty((R, B, T), dtype=np.float32)
    patch = np.zeros((R, B, T), dtype=np.float32)
    val = np.empty((R, B, tv), dtype=np.float32)
    test = np.empty((R, B, tt), dtype=np.float32)
    fb = np.empty((R, B, tf), dtype=np.float32)
    applied = np.empty((R, B))
    rows = np.arange(R)

    for j in range(B):
        if regime == "fixed":
            q[:, j] = cfg.mu0 + rng.normal(0, cfg.sd_init, R)
            inter[:, j] = rng.normal(0, cfg.sd_int, (R, T))
        else:
            if j == 0:
                pq, pi, pp = q0, i0, np.zeros((R, T), dtype=np.float32)
                pval, pfb = ref_val, ref_fb
            else:
                guide = fb[:, :j].mean(axis=2) if regime == "separated" else val[:, :j].mean(axis=2)
                par = guide.argmax(axis=1)          # first index wins ties
                pq, pi, pp = q[rows, par], inter[rows, par], patch[rows, par]
                pval, pfb = val[rows, par], fb[rows, par]
            q[:, j] = pq + rng.normal(0, cfg.sd_step, R)
            inter[:, j] = cfg.phi * pi + a * rng.normal(0, cfg.sd_int, (R, T))
            new_patch = cfg.phi * pp
            if regime == "reused_task":
                new_patch[:, sv] += patch_strength * (pval < 0.5)
            elif regime == "separated":
                new_patch[:, sf] += patch_strength * (pfb < 0.5)
            patch[:, j] = new_patch
        p = _sigmoid(q[:, j, None] + d + inter[:, j] + patch[:, j])
        pv = _shift(p[:, sv], shift)
        applied[:, j] = (pv - p[:, sv]).mean(axis=1)
        val[:, j] = _draw_rates(rng, pv, k)
        test[:, j] = _draw_rates(rng, p[:, st], k)
        fb[:, j] = _draw_rates(rng, p[:, sf], k)

    true_q = _expected_sigmoid(q, np.full_like(q, sd_tot))
    return RunBatch(val, test, ref_val, ref_test, true_q, applied)


def simulate_setup2(cfg: Setup2Config, regime: str, budget: int, n_runs: int,
                    rng: np.random.Generator, shift: float = 0.0,
                    ref_excess: float = 0.0) -> RunBatch:
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    sz, R, B, D = cfg.sizes, n_runs, budget, cfg.dim
    tv, tt, tf, k = sz.n_val, sz.n_test, sz.n_fb, sz.runs_per_task
    T = tv + tt + tf
    sv, st, sf = slice(0, tv), slice(tv, tv + tt), slice(tv + tt, T)

    mu = np.full(D, cfg.mu_scale / np.sqrt(D))
    w = mu + rng.normal(0, cfg.sd_w, (R, T, D))

    def clip(x):
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        return x * np.minimum(1.0, cfg.x_max / np.maximum(n, 1e-12))

    def probs(x):
        return _sigmoid(cfg.bias + np.einsum("rd,rtd->rt", x, w))

    x0 = clip(rng.normal(0, cfg.sd_init / np.sqrt(D), (R, D)))
    p0 = probs(x0)
    ref_val = _draw_rates(rng, _shift(p0[:, sv], shift + ref_excess), k)
    ref_test = _draw_rates(rng, p0[:, st], k)
    ref_fb = _draw_rates(rng, p0[:, sf], k)

    X = np.empty((R, B, D))
    val = np.empty((R, B, tv), dtype=np.float32)
    test = np.empty((R, B, tt), dtype=np.float32)
    fb = np.empty((R, B, tf), dtype=np.float32)
    applied = np.empty((R, B))
    rows = np.arange(R)

    for j in range(B):
        if regime == "fixed":
            x = clip(rng.normal(0, cfg.sd_init / np.sqrt(D), (R, D)))
        else:
            if j == 0:
                px, pval, pfb = x0, ref_val, ref_fb
            else:
                guide = fb[:, :j].mean(axis=2) if regime == "separated" else val[:, :j].mean(axis=2)
                par = guide.argmax(axis=1)
                px, pval, pfb = X[rows, par], val[rows, par], fb[rows, par]
            x = px + rng.normal(0, cfg.sd_step / np.sqrt(D), (R, D))
            if regime in ("reused_task", "separated"):
                failed = (pval < 0.5) if regime == "reused_task" else (pfb < 0.5)
                ws = w[:, sv] if regime == "reused_task" else w[:, sf]
                cnt = failed.sum(axis=1, keepdims=True)
                direction = np.einsum("rt,rtd->rd", failed.astype(float), ws) / np.maximum(cnt, 1)
                norm = np.linalg.norm(direction, axis=1, keepdims=True)
                x = x + cfg.demo_step * direction / np.maximum(norm, 1e-12) * (cnt > 0)
            x = clip(x)
        X[:, j] = x
        p = probs(x)
        pv = _shift(p[:, sv], shift)
        applied[:, j] = (pv - p[:, sv]).mean(axis=1)
        val[:, j] = _draw_rates(rng, pv, k)
        test[:, j] = _draw_rates(rng, p[:, st], k)
        fb[:, j] = _draw_rates(rng, p[:, sf], k)

    mean = cfg.bias + X @ mu
    sd = cfg.sd_w * np.linalg.norm(X, axis=-1)
    true_q = _expected_sigmoid(mean, sd)
    return RunBatch(val, test, ref_val, ref_test, true_q, applied)


def contrasts_and_target(batch: RunBatch) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized contrasts for every run, and each run's realized optimism.

    Returns (estimates, realized) where estimates has columns
    G_sel, Psi_ref, Omega_pool, Delta_adapt and realized is
    val(P*) - applied shift(P*) - R(P*): the part of the winner's validation
    score that comes from fitting and luck, net of the imposed split shift.
    """
    pv = batch.pool_val.mean(axis=2)
    pt = batch.pool_test.mean(axis=2)
    rv = batch.ref_val.mean(axis=1)
    rt = batch.ref_test.mean(axis=1)
    rows = np.arange(pv.shape[0])
    win = pv.argmax(axis=1)                         # first index wins ties
    sv, st = pv[rows, win], pt[rows, win]
    mv, mt = pv.mean(axis=1), pt.mean(axis=1)
    est = np.column_stack([
        sv - st,
        (sv - rv) - (st - rt),
        (sv - mv) - (st - mt),
        (mv - mt) - (rv - rt),
    ])
    realized = sv - batch.applied_shift[rows, win] - batch.true_quality[rows, win]
    return est, realized


def run_condition(setup: int, regime: str, budget: int, n_runs: int, seed: int,
                  strength: str = "strong", shift: float = 0.0,
                  ref_excess: float = 0.0, chunk: int = 500,
                  cfg1: Setup1Config | None = None,
                  cfg2: Setup2Config | None = None) -> dict:
    """Run one cell (setup x regime x budget) and summarize bias and RMSE."""
    rng = np.random.default_rng(seed)
    cfg1 = cfg1 or Setup1Config()
    cfg2 = cfg2 or Setup2Config()
    ests, reals = [], []
    done = 0
    while done < n_runs:
        n = min(chunk, n_runs - done)
        if setup == 1:
            batch = simulate_setup1(cfg1, regime, budget, n, rng, strength, shift, ref_excess)
        elif setup == 2:
            batch = simulate_setup2(cfg2, regime, budget, n, rng, shift, ref_excess)
        else:
            raise ValueError("setup must be 1 or 2")
        e, r = contrasts_and_target(batch)
        ests.append(e)
        reals.append(r)
        done += n
    est = np.vstack(ests)
    real = np.concatenate(reals)
    b = real.mean()
    err = est[:, :3] - real[:, None]
    return {
        "target_b": b,
        "bias": est[:, :3].mean(axis=0) - b,
        "rmse": np.sqrt((err ** 2).mean(axis=0)),
        "mean_delta_adapt": est[:, 3].mean(),
        "estimates": est,
        "realized": real,
    }
