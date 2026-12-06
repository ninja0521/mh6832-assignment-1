import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from market import G, START, exact_model, action_values

ETA = 1e-11

def solve(rewards, transitions):
    value = np.zeros(len(G))
    history = [value[START]]
    while True:
        updated = action_values(value, rewards, transitions).max(axis=1)
        history.append(updated[START])
        if np.max(np.abs(updated - value)) <= ETA:
            return updated, action_values(updated, rewards, transitions).argmax(axis=1), history
        value = updated

if __name__ == "__main__":
    value, action, history = solve(*exact_model())
    plt.figure(figsize=(5, 2))
    plt.plot(history)
    plt.xlabel("Sweep k")
    plt.ylabel("Value at initial wealth")
    plt.tight_layout()
    plt.savefig("value_iteration.pdf")
    print(f"Value {value[START]:.10f}; portfolio {action[START] + 1}; sweeps {len(history)-1}")
