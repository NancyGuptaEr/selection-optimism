# Data

`example_trace_synthetic.csv` is a **synthetic** trace. It is not data from the paper's real-agent pilot.

It has the pilot's shape: 10 validation tasks, 10 test tasks, 12 runs per task, 10 candidate harnesses and one frozen reference, which gives 2,640 rows. Every outcome was drawn from the Setup 1 simulator with mild task-specific feedback reuse (`scripts/make_example_trace.py`, seed 3). Its contrasts do not match Table VI.

It is here to show the trace format and to run the paired task-level bootstrap end to end:

    python scripts/bootstrap_trace.py data/example_trace_synthetic.csv

The pilot's per-task paired logs were not retained (paper, Sec. VI-F). The pilot's contrasts and Wald intervals can be recomputed exactly from the reported aggregate counts with `scripts/pilot_table6.py`.
