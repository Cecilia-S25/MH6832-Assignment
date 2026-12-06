"""Policy iteration with the lecture's in-place policy evaluation."""
import numpy as np

from task1 import (FEASIBLE, GAMMA, GRID, LABELS, START, action_values, model,
                   plot_trace, value_iteration)

TIE = 1e-12
EVAL_TOL = 1e-13
COMPARE = 1e-9
ROWS = (40, 50, 60)


def evaluate(policy, rewards, transitions):
    """Solve the policy Bellman equation for frozen-policy reporting."""
    reward_pi = np.einsum("sa,sa->s", policy, rewards)
    transition_pi = np.einsum("sa,sat->st", policy, transitions)
    return np.linalg.solve(np.eye(len(GRID)) - GAMMA * transition_pi, reward_pi)


def probabilities(greedy, epsilon=0.0):
    policy = epsilon * FEASIBLE / FEASIBLE.sum(axis=1, keepdims=True)
    policy[np.arange(len(GRID)), greedy] += 1 - epsilon
    return policy


def policy_iteration(rewards, transitions):
    greedy = FEASIBLE.argmax(axis=1)
    states = np.arange(len(GRID))
    values = np.zeros(len(GRID))
    policies, trace = [], []
    while True:
        policies.append(greedy.copy())
        reward_pi = rewards[states, greedy]
        transition_pi = transitions[states, greedy]
        while True:
            before = values.copy()
            for state in states:
                values[state] = reward_pi[state] + GAMMA * (transition_pi[state] @ values)
            if np.max(np.abs(values - before)) <= EVAL_TOL:
                break
        trace.append(values[START])
        q = action_values(rewards, transitions, values)
        current = q[states, greedy]
        best = q.argmax(axis=1)
        improved = np.where(q.max(axis=1) - current <= TIE, greedy, best)
        if np.array_equal(greedy, improved):
            benchmark = evaluate(probabilities(greedy), rewards, transitions)
            assert np.max(np.abs(benchmark - values)) <= EVAL_TOL / (1 - GAMMA)
            return benchmark, policies, trace
        greedy = improved


if __name__ == "__main__":
    rewards, transitions = model()
    values, policies, trace = policy_iteration(rewards, transitions)
    vi, vi_actions, _, _ = value_iteration(rewards, transitions)
    error = np.max(np.abs(values - vi))
    assert error <= COMPARE
    plot_trace("policy_iteration.pdf", range(len(trace)), trace, "Policy round", "Policy value at x0")
    print("Policy trace:", ", ".join(f"{v:.12f}" for v in trace))
    print(f"Solved final benchmark at x0: {values[START]:.12f}")
    print(f"Max VI–PI difference: {error:.3g}; differing actions:", GRID[vi_actions != policies[-1]])
    for wealth in ROWS:
        i = np.flatnonzero(GRID == wealth)[0]
        print(wealth, *(LABELS[p[i]] for p in (policies[0], policies[1], policies[-1])))

