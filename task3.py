"""First-visit MC control with exploring starts and fixed epsilon-greedy."""
import matplotlib.pyplot as plt
import numpy as np

from task1 import (ALPHA, DOWN, FEASIBLE, GAMMA, GRID, H, HIGH, L, LABELS, LOW,
                   OUTPUT, PORTFOLIOS, START, UP, UP_PROB, model)
from task2 import evaluate, policy_iteration, probabilities

RUNS = (("Exploring starts", None, 68321), ("Epsilon = 0.05", .05, 68322),
        ("Epsilon = 0.20", .20, 68323))
CHECKPOINTS = (100, 300, 750, 1500, 3000)
TEST_N = 2000
PAIRS = np.argwhere(FEASIBLE)
ACTIONS = [np.flatnonzero(row) for row in FEASIBLE]
INITIAL = FEASIBLE.argmax(axis=1)
BLOCK = 256
# Integer cents, shared with the exact model's wealth convention.
DOWN_CENTS = PORTFOLIOS @ DOWN
UP_INCREMENT = PORTFOLIOS * (UP - DOWN)
UTILITY = -np.expm1(-ALPHA * np.arange(100 * H + int(UP_INCREMENT.sum())) / 100)


def episode(rng, greedy, epsilon, start, record=False):
    state, first_action = start
    trajectory = []
    weeks = 0
    while True:
        # Draw independent weekly stock moves in blocks to reduce loop overhead.
        ups = rng.random((BLOCK, len(UP))) < UP_PROB
        gains = (ups @ UP_INCREMENT.T + DOWN_CENTS).tolist()
        explore = rng.random((BLOCK, 2)).tolist() if epsilon else None
        for i, gains_by_action in enumerate(gains):
            if first_action is not None:
                action, first_action = first_action, None
            elif explore is not None and explore[i][0] < epsilon:
                feasible = ACTIONS[state]
                action = feasible[int(explore[i][1] * len(feasible))]
            else:
                action = greedy[state]
            cents = 100 * (L + state) + gains_by_action[action]
            if record:
                trajectory.append((state, action, UTILITY[cents]))
            weeks += 1
            if cents < 100 * L:
                return trajectory, LOW, weeks
            if cents >= 100 * H:
                return trajectory, HIGH, weeks
            state = cents // 100 - L


def train(epsilon, seed, rewards, transitions, benchmark):
    rng = np.random.default_rng(seed)
    greedy = INITIAL.copy()
    estimates = np.zeros(FEASIBLE.shape)
    counts = np.zeros(FEASIBLE.shape, dtype=int)
    gaps, choices = [], []
    for n in range(1, CHECKPOINTS[-1] + 1):
        start = tuple(PAIRS[rng.integers(len(PAIRS))]) if epsilon is None else (START, None)
        path, _, _ = episode(rng, greedy, epsilon, start, record=True)
        # Lecture Algorithms 4–5: update once per pair using its first
        # chronological visit, then improve only the visited states.
        first_returns = {}
        discounted = 0.0
        for state, action, reward in reversed(path):
            discounted = reward + GAMMA * discounted
            # Backward overwrites leave the return from the earliest visit.
            first_returns[state, action] = discounted
        visited = set()
        for (state, action), discounted in first_returns.items():
            counts[state, action] += 1
            estimates[state, action] += (discounted - estimates[state, action]) / counts[state, action]
            visited.add(state)
        for state in visited:
            greedy[state] = ACTIONS[state][estimates[state, ACTIONS[state]].argmax()]
        if n in CHECKPOINTS:
            value = evaluate(probabilities(greedy, epsilon or 0), rewards, transitions)[START]
            gaps.append(benchmark - value)
            choices.append(LABELS[greedy[START]])
    return greedy, gaps, choices


def test(greedy, epsilon, seed, count):
    rng = np.random.default_rng(seed)
    outcomes = [episode(rng, greedy, epsilon, (START, None))[1:] for _ in range(count)]
    exits, weeks = np.array(outcomes).T
    return np.mean(exits == LOW), np.mean(exits == HIGH), np.mean(weeks)


if __name__ == "__main__":
    rewards, transitions = model()
    benchmark = policy_iteration(rewards, transitions)[0][START]
    print("Pilot (200 episodes per constant portfolio):", flush=True)
    for action, label in enumerate(LABELS):
        print(label, test(np.full(len(GRID), action), 0, 68201 + action, 200), flush=True)
    OUTPUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.7, 1.85), layout="constrained")
    for i, (label, epsilon, seed) in enumerate(RUNS):
        greedy, gaps, choices = train(epsilon, seed, rewards, transitions, benchmark)
        print(label, "gaps:", [float(round(g, 8)) for g in gaps],
              "choices:", choices, flush=True)
        if epsilon is not None:
            greedy_value = evaluate(probabilities(greedy), rewards, transitions)[START]
            print(f"Final greedy-only gap (diagnostic): {benchmark - greedy_value:.8f}",
                  flush=True)
        ax.plot(CHECKPOINTS, gaps, marker=("o", "s", "^")[i], label=label, markersize=4)
        if i < 2:
            print("Fresh test:", test(greedy, epsilon, 69321 + i, TEST_N), flush=True)
    ax.set(xscale="log", xlabel="Training episodes", ylabel="Optimality gap")
    ax.set_xticks(CHECKPOINTS, [str(n) for n in CHECKPOINTS])
    ax.grid(alpha=.22)
    ax.legend(fontsize=7)
    fig.savefig(OUTPUT / "exploration_sensitivity.pdf")
    plt.close(fig)
