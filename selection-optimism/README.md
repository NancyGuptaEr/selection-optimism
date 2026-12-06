# Measuring Selection Optimism in Agent-Harness Optimization

Code for the paper **"Measuring Selection Optimism in Agent-Harness Optimization: Which Contrasts Survive Adaptive Search?"** (IEEE International Conference on Big Data).

Automated optimizers tune agent harnesses (prompts, tool schemas, recovery policies) by scoring many candidates on a validation set and keeping the best one. That candidate's validation score is inflated. The paper calls this inflation **selection optimism** and asks which quantity, computed from a logged optimization run, measures it correctly.

This repository provides:

- the three contrasts and the adaptation diagnostic (paper Eqs. 2–5);
- the two controlled simulations with known ground truth (Sec. V-A);
- the validation-shift and reference-violation experiments (Sec. VI-B, VI-C);
- a **paired, task-level bootstrap** for the contrasts (Sec. VI-D, VI-F, checklist item 6);
- an exact recomputation of the real-agent pilot's contrasts and Wald intervals (Table VI) from the reported counts;
- a trace format and loader for logging your own runs (checklist item 7).

## What this repository is, and is not

**It is a reference implementation written from the paper's description.** The estimators, the identity, the Table VI recomputation and the bootstrap follow the paper exactly. The simulations follow the paper's description of Setups 1 and 2. However, the paper does not list every numerical constant, such as patch strengths and variance terms, so this code uses its own documented values (`selopt/simulate.py`, `Setup1Config` and `Setup2Config`). As a result:

- the **direction and ordering** of every effect in Tables II and III, and in Sec. VI-C, are reproduced;
- the **exact numbers** differ from the paper's tables (see [Reproduced results](#reproduced-results)).

**It does not contain the real-agent pilot's per-task traces.** As stated in Sec. VI-F, per-task paired logs of the 20-task VisualWebArena pilot were not retained. `data/example_trace_synthetic.csv` is **synthetic**: it has the pilot's shape, but it was drawn from the Setup 1 simulator. It exists only to show the trace format and to run the bootstrap end to end. Its numbers do not match Table VI.

**Not included:** the Ladder-style rounding sweep (Table V) and a real-agent harness for VisualWebArena.

## Repository layout

```
selopt/
  scoring.py      split score (Eq. 1) and pool average
  contrasts.py    G_sel, Psi_ref, Omega_pool, Delta_adapt (Eqs. 2-5); fixed tie-break rule
  simulate.py     Setup 1 (imposed mechanism) and Setup 2 (feature model); four feedback regimes
  bootstrap.py    paired task-level bootstrap; trial-level Wald intervals
  traces.py       trace CSV format, writer and loader
scripts/
  run_bias_table.py          bias of each contrast vs. ground truth   (analogue of Table II)
  run_shift_experiment.py    validation-shift experiment               (analogue of Table III)
  run_reference_violation.py pre-tuned reference, A3 violated          (Sec. VI-C)
  run_bootstrap_coverage.py  coverage of 95% bootstrap intervals       (analogue of Table IV)
  pilot_table6.py            Table VI recomputed from reported counts
  make_example_trace.py      writes the synthetic example trace
  bootstrap_trace.py         contrasts + paired bootstrap for any trace CSV
  make_figures.py            bias bar charts
data/
  example_trace_synthetic.csv   synthetic trace (see data/README.md)
results/                         outputs of the scripts, as committed
tests/test_selopt.py             unit and regression tests
```

## Setup

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests          # 8 tests, about one second
```

## Reproducing the experiments

All scripts write CSV files to `results/` and print a table. Values are in percentage points (pp).

```bash
# Table VI: pilot contrasts and Wald intervals from the reported counts (exact)
python scripts/pilot_table6.py

# Table II analogue: bias against ground truth (4,000 runs per cell, about 1 minute)
python scripts/run_bias_table.py --runs 4000 --budgets 20 50 100
python scripts/make_figures.py

# Table III analogue: validation shift s in {0, 5, 10} pp, Setup 2, B = 50
python scripts/run_shift_experiment.py --runs 4000

# Sec. VI-C: reference pre-tuned on validation by h0 in {0, 5, 10} pp
python scripts/run_reference_violation.py --runs 4000

# Table IV analogue: bootstrap coverage (300 runs per cell, a few minutes)
python scripts/run_bootstrap_coverage.py --runs 300 --boot 1000

# Paired task-level bootstrap on a trace
python scripts/make_example_trace.py
python scripts/bootstrap_trace.py data/example_trace_synthetic.csv
```

Seeds are fixed in every script, so reruns give the same numbers.

## Using it on your own optimization run

1. **Freeze the reference first.** Choose P0, such as the starting harness or a published baseline, before any validation outcome is seen. Never edit or tie-break it using validation results, and record its hash with your analysis plan (paper Sec. IV-C).
2. **Log every run** in the trace format below. Include the pool, the reference, the validation split and either a test or an audit split.
3. Run `scripts/bootstrap_trace.py your_trace.csv` (add `--split audit` if you log an audit split).

Trace format (`selopt/traces.py`), one row per harness, split, task and run:

```
harness_id,role,split,task_id,run,success
ref,reference,val,task_017,0,1
cand_03,candidate,audit,task_342,2,0
```

`role` is `candidate` or `reference`, `split` is `val`, `test` or `audit`, and `success` is 0 or 1.

Or call the library directly:

```python
from selopt import compute_contrasts, paired_task_bootstrap

c = compute_contrasts(pool_val_scores, pool_test_scores, ref_val_score, ref_test_score)
print(c.Psi_ref, c.Omega_pool, c.Delta_adapt)

res = paired_task_bootstrap(pool_val, pool_test, ref_val, ref_test, n_boot=2000)
print(res["percentile"]["Psi_ref"], res["centered"]["Psi_ref"])
```

## Method summary

For a harness P and task set S, each task is run K times. The split score averages each task's success rate, so every task has equal weight (Eq. 1). With P* the candidate with the best validation score, C the candidate pool and P0 a reference frozen before the search:

| Contrast | Definition | Unbiased for selection optimism when |
|---|---|---|
| `G_sel` | val(P*) − test(P*) | the two splits are equally difficult |
| `Psi_ref` | [val(P*) − val(P0)] − [test(P*) − test(P0)] | A1–A3 hold (A3: the reference has no validation-specific fit) |
| `Omega_pool` | [val(P*) − mean val(C)] − [test(P*) − mean test(C)] | the pool has not adapted to the validation tasks |
| `Delta_adapt` | `Psi_ref` − `Omega_pool` (an exact identity) | diagnostic: near zero when the pool has not adapted |

Under the paper's additive model, E[`Omega_pool`] = b − E[h̄], where h̄ is the pool's average validation-specific excess. That excess becomes positive when the optimizer reuses task-level validation feedback.

**Audit protocol (Sec. V-C).** Use four task sets: feedback (to the optimizer only), validation (selection only), audit (diagnostics: P0 and P*, optionally the pool) and a sealed test set (opened once, for the final score of P*).

## Reproduced results

Outputs committed in `results/` (4,000 runs per cell; values in pp).

**Table VI (pilot), recomputed exactly from the reported counts.**

| Contrast | Estimate | 95% Wald interval |
|---|---|---|
| G_sel | 25.0 | [12.8, 37.2] |
| Psi_ref | 14.2 | [−2.9, 31.3] |
| Omega_pool | 8.6 | [−4.3, 21.4] |
| Delta_adapt | 5.6 | [−7.0, 18.2] |

**Bias at B = 100 (analogue of Table II).** The pattern matches the paper, but the sizes differ because of this implementation's constants.

| Setup | Regime | Target b | Bias G_sel | Bias Psi_ref | Bias Omega_pool | Mean Delta_adapt |
|---|---|---|---|---|---|---|
| 1 | Fixed pool | 11.0 | 0.1 | 0.1 | 0.1 | −0.1 |
| 1 | Separated feedback | 11.7 | −0.1 | −0.1 | 0.0 | −0.1 |
| 1 | Reused, score only | 15.5 | 0.0 | −0.1 | −3.4 | 3.3 |
| 1 | Reused, mild task-specific | 26.6 | 0.1 | −0.1 | −14.3 | 14.2 |
| 1 | Reused, strong task-specific | 33.3 | 0.0 | 0.0 | −21.1 | 21.1 |
| 2 | Fixed pool | 12.4 | −0.1 | 0.0 | −0.1 | 0.1 |
| 2 | Separated feedback (demos) | 11.1 | 0.1 | 0.3 | 0.1 | 0.2 |
| 2 | Reused, score only | 12.7 | −0.1 | 0.0 | −0.4 | 0.4 |
| 2 | Reused (demos) | 19.5 | 0.0 | 0.0 | −8.2 | 8.2 |

**Known differences from the paper.**

- Effect sizes differ from Table II. For example, strong task-specific reuse gives −21.1 pp here, against −28.1 pp in the paper.
- In the shift experiment, `G_sel` absorbs the shift and `Psi_ref` stays unbiased, as in the paper. Here, however, `Omega_pool` does **not** have the lowest RMSE in the reused-feedback cells, because its bias is larger under these constants.
- Bootstrap coverage depends on the resampling design. With task resampling and selection recomputed, coverage here does not match Table IV. This supports the paper's advice to specify the bootstrap design and its target estimand together, and to check coverage before trusting an interval.

## Limitations

These carry over from the paper. The identification result depends on the additive model and assumptions A1–A3, and A3 cannot be tested from one run's scores. The simulations are stylized. `Psi_ref` is unbiased under the assumptions but noisy (RMSE of about 7–9 pp at these split sizes), so it suits detecting large optimism, or averaging over repeated searches, better than fine comparisons from a single run.

## Citation

If you use this code, please cite the paper. A BibTeX entry will be added once the proceedings are published.

## License

MIT. See [LICENSE](LICENSE).
