"""Reference implementation of the contrasts, simulations and audit tools for
"Measuring Selection Optimism in Agent-Harness Optimization:
Which Contrasts Survive Adaptive Search?"
"""

from .scoring import split_score, split_scores, pool_average
from .contrasts import Contrasts, compute_contrasts, select_winner
from .bootstrap import paired_task_bootstrap, wald_intervals_from_counts

__all__ = [
    "split_score",
    "split_scores",
    "pool_average",
    "Contrasts",
    "compute_contrasts",
    "select_winner",
    "paired_task_bootstrap",
    "wald_intervals_from_counts",
]

__version__ = "1.0.0"
