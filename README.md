# MH6832 Assignment 1 — Binomial portfolio optimization

Use Python 3.13 and run these commands from the repository root:

```shell
python -m pip install numpy==2.3.5 matplotlib==3.10.6
python task1.py
python task2.py
python task3.py
```

- Task 1 runs value iteration from zero and writes Figure 1 to `value_iteration.pdf`. It prints the final value, portfolio and sweep count.
- Task 2 evaluates and improves a feasible deterministic policy and writes Figure 2 to `policy_iteration.pdf`. It prints Table 1 and checks agreement with Task 1 across the full grid.
- Task 3 trains exploring starts and two fixed epsilon-greedy policies. It writes Figure 3 to `exploration_sensitivity.pdf` and prints checkpoints and fresh test results for Table 2. Its benchmark is computed directly using Task 2, so no previous output files are needed.

Each command can run independently. All three import the same simulated market from `market.py`. There are no external datasets. Portfolio numbers are one-based in printed output.

