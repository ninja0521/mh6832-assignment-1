import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from market import G, START, FEASIBLE, exact_model, evaluate, action_values
from task1 import solve as value_iteration

TIE = 1e-12

def solve(rewards, transitions):
    policy = FEASIBLE.sum(axis=1) - 1
    values, choices = [], []
    one_hot = np.eye(FEASIBLE.shape[1])
    while True:
        value = evaluate(one_hot[policy], rewards, transitions)
        values.append(value[START])
        choices.append(policy.copy())
        q = action_values(value, rewards, transitions)
        best = q.argmax(axis=1)
        keep = q.max(axis=1) - q[np.arange(len(G)), policy] <= TIE
        improved = np.where(keep, policy, best)
        if np.array_equal(improved, policy):
            return value, policy, values, choices
        policy = improved

if __name__ == "__main__":
    model = exact_model()
    value, policy, history, choices = solve(*model)
    vi, vi_policy, _ = value_iteration(*model)
    error = np.max(np.abs(value - vi))
    assert error <= 1e-9
    plt.figure(figsize=(5, 2))
    plt.plot(range(len(history)), history, "o-")
    plt.xticks(range(len(history)))
    plt.xlabel("Policy round j")
    plt.ylabel("Value at initial wealth")
    plt.tight_layout()
    plt.savefig("policy_iteration.pdf")
    print(f"Value {value[START]:.10f}; max VI difference {error:.3g}")
    print("Wealth levels with differing choices:", G[policy != vi_policy])
    for wealth in (42, 50, 57):
        i = wealth - G[0]
        print(wealth, choices[0][i] + 1, choices[min(1, len(choices)-1)][i] + 1, policy[i] + 1)

