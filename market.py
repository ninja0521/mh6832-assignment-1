"""Shared finite market and exact policy evaluation."""
import itertools
import numpy as np

G = np.arange(40, 60)
L, X0, H = 40, 50, 60
START = 10
ALPHA, GAMMA = .03, .90
P_UP = .46 + .02 * np.arange(10)
UP, DOWN = .16, -.12
PORTFOLIOS = np.array([[2] * 10, [30] + [0] * 8 + [5], [0] * 9 + [50]])
FEASIBLE = PORTFOLIOS.sum(axis=1)[None, :] <= G[:, None]

def transition(state, action, up):
    wealth = G[state] + np.where(up, UP, DOWN) @ PORTFOLIOS[action]
    reward = -np.expm1(-ALPHA * wealth)
    if wealth < L:
        return -1, reward
    if wealth >= H:
        return -2, reward
    return int(np.floor(wealth)) - L, reward

def exact_model():
    outcomes = np.array(list(itertools.product((False, True), repeat=10)))
    probabilities = np.where(outcomes, P_UP, 1 - P_UP).prod(axis=1)
    rewards = np.zeros(FEASIBLE.shape)
    transitions = np.zeros((*FEASIBLE.shape, len(G)))
    for state, action in zip(*np.where(FEASIBLE)):
        wealth = G[state] + np.where(outcomes, UP, DOWN) @ PORTFOLIOS[action]
        rewards[state, action] = probabilities @ (-np.expm1(-ALPHA * wealth))
        continuation = (wealth >= L) & (wealth < H)
        idx = np.floor(wealth[continuation]).astype(int) - L
        np.add.at(transitions[state, action], idx, probabilities[continuation])
    return rewards, transitions

def evaluate(policy, rewards, transitions):
    matrix = (policy[:, :, None] * transitions).sum(axis=1)
    return np.linalg.solve(np.eye(len(G)) - GAMMA * matrix,
                           (policy * rewards).sum(axis=1))

def action_values(v, rewards, transitions):
    return np.where(FEASIBLE, rewards + GAMMA * (transitions @ v), -np.inf)
