# MH6832 Assignment 1

This repository implements portfolio optimization in a finite binomial market.
All tasks share the model in `task1.py`. The ten stocks have independent
weekly up/down moves. Wealth is projected down to the nearest grid point
only when trading continues. Utility is calculated on wealth before
projection, including the exit trade.

## Setup

Install Python 3.12. Open a terminal in this directory.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.5.3 matplotlib==3.11.2
```

macOS or Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.3 matplotlib==3.11.2
```

## Reproduce the report

Run the desired task from the repository root. Each command is independent
and creates the `results` directory automatically.

| Task | Windows PowerShell | macOS / Linux | Report output |
| --- | --- | --- | --- |
| 1: Value iteration via Bellman optimality sweeps | `.\.venv\Scripts\python.exe task1.py` | `.venv/bin/python task1.py` | Figure 1: `results/value_iteration.pdf`. Final value, greedy portfolio, and sweep count print to the terminal. |
| 2: Policy iteration via in-place policy evaluation and greedy improvement | `.\.venv\Scripts\python.exe task2.py` | `.venv/bin/python task2.py` | Figure 2: `results/policy_iteration.pdf`. The terminal prints the policy trace, comparison with Task 1, and the rows of Table 1 (wealth, initial, after first improvement, final). |
| 3: First-visit MC control with exploring starts and two fixed epsilon values | `.\.venv\Scripts\python.exe task3.py` | `.venv/bin/python task3.py` | Figure 3: `results/exploration_sensitivity.pdf`. The terminal prints pilot results, checkpoint gaps and greedy choices, and Table 2 (lower exit fraction, upper exit fraction, mean weeks). |

Tasks 1 and 2 enumerate all 1,024 weekly market outcomes. Task 3 samples
training and test episodes to exit. Its curves use exact policy evaluation,
with the converged Task 2 value as the benchmark. Each training run uses
3,000 episodes and a separate fixed seed. Task 3 takes longer than the
other tasks. The pilot and each completed run print their results immediately.

Table 1 and Table 2 are printed in the terminal and can be copied from there.
The scripts save the three figures as PDF files in `results/`.
