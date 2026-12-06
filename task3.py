import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from market import G, GAMMA, FEASIBLE, P_UP, START, transition, exact_model, evaluate
from task2 import solve

CHECKPOINTS = (100, 1000, 5000, 15000)
TEST_EPISODES = 3000
ACTIONS = [np.flatnonzero(row) for row in FEASIBLE]
PAIRS = np.argwhere(FEASIBLE)

def episode(rng, greedy, epsilon, exploring_starts=False):
    if exploring_starts:
        state, forced = PAIRS[rng.integers(len(PAIRS))]
    else:
        state, forced = START, None
    trajectory = []
    while state >= 0:
        if forced is not None:
            action, forced = forced, None
        elif epsilon and rng.random() < epsilon:
            action = rng.choice(ACTIONS[state])
        else:
            action = greedy[state]
        next_state, reward = transition(state, action, rng.random(len(P_UP)) < P_UP)
        trajectory.append((state, action, reward))
        state = next_state
    return trajectory, state

def train(seed, epsilon, model, optimum):
    rng = np.random.default_rng(seed)
    q = np.zeros(FEASIBLE.shape)
    counts = np.zeros(FEASIBLE.shape, dtype=int)
    greedy = np.zeros(len(G), dtype=int)
    gaps, choices = [], []
    for n in range(1, CHECKPOINTS[-1] + 1):
        trajectory, _ = episode(rng, greedy, epsilon, epsilon == 0)
        returns = []
        total = 0.
        for _, _, reward in reversed(trajectory):
            total = reward + GAMMA * total
            returns.append(total)
        seen = set()
        visited_states = set()
        for (state, action, _), total in zip(trajectory, reversed(returns)):
            if (state, action) in seen:
                continue
            seen.add((state, action))
            visited_states.add(state)
            counts[state, action] += 1
            q[state, action] += (total - q[state, action]) / counts[state, action]
        for state in visited_states:
            greedy[state] = ACTIONS[state][q[state, ACTIONS[state]].argmax()]
        if n in CHECKPOINTS:
            policy = epsilon * FEASIBLE / FEASIBLE.sum(axis=1, keepdims=True)
            policy[np.arange(len(G)), greedy] += 1 - epsilon
            gaps.append(optimum - evaluate(policy, *model)[START])
            choices.append(greedy[START] + 1)
    return greedy, gaps, choices

def test(greedy, epsilon, seed):
    rng = np.random.default_rng(seed)
    exits, weeks = [], []
    for _ in range(TEST_EPISODES):
        trajectory, terminal = episode(rng, greedy, epsilon)
        exits.append(terminal)
        weeks.append(len(trajectory))
    return np.mean(np.array(exits) == -1), np.mean(np.array(exits) == -2), np.mean(weeks)

if __name__ == "__main__":
    model = exact_model()
    optimum = solve(*model)[0][START]
    plt.figure(figsize=(5, 2.2))
    for epsilon, seed, label in ((0, 101, "Exploring starts"), (.05, 102, "Epsilon 0.05"), (.20, 103, "Epsilon 0.20")):
        greedy, gaps, choices = train(seed, epsilon, model, optimum)
        print(label, "gaps", np.round(gaps, 5), "choices", choices)
        if epsilon in (0, .20):
            print("Test", test(greedy, epsilon, 201 if epsilon == 0 else 202))
        plt.plot(CHECKPOINTS, gaps, "o-", label=label)
    plt.xscale("log")
    plt.xlabel("Training episodes")
    plt.ylabel("Optimality gap")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig("exploration_sensitivity.pdf")
