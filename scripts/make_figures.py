"""Bar chart of bias by feedback regime, from results/bias_table.csv.

Usage:
    python scripts/run_bias_table.py      # first
    python scripts/make_figures.py

Writes results/fig_bias_setup1.png and results/fig_bias_setup2.png.
"""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from _common import RESULTS  # noqa: E402

COLORS = {"G_sel": "#8A9AAD", "Psi_ref": "#238A7E", "Omega_pool": "#C8414F"}


def main() -> None:
    src = RESULTS / "bias_table.csv"
    if not src.exists():
        raise SystemExit("results/bias_table.csv not found: run scripts/run_bias_table.py first")
    with src.open() as f:
        rows = list(csv.DictReader(f))
    budget = max(int(r["B"]) for r in rows)
    for setup in ("1", "2"):
        sel = [r for r in rows if r["setup"] == setup and int(r["B"]) == budget]
        if not sel:
            continue
        labels = [r["regime"].replace(", ", ",\n") for r in sel]
        x = np.arange(len(sel))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for i, key in enumerate(("G_sel", "Psi_ref", "Omega_pool")):
            vals = [float(r[f"bias_{key}"]) for r in sel]
            ax.bar(x + (i - 1) * 0.26, vals, 0.26, label=key, color=COLORS[key])
        ax.axhline(0, color="#5C6B7A", lw=0.8)
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_ylabel("bias vs. true optimism (pp)")
        ax.set_title(f"Setup {setup}, B = {budget}")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        out = RESULTS / f"fig_bias_setup{setup}.png"
        fig.savefig(out, dpi=160)
        plt.close(fig)
        print(f"wrote {out.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
