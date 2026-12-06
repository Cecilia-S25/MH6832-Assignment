"""Market model shared by Tasks 1–3, and value iteration."""
from pathlib import Path
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

L, X0, H = 40, 50, 65
GRID = np.arange(L, H)
START = X0 - L
LOW, HIGH = len(GRID), len(GRID) + 1
ALPHA, GAMMA, ETA = 0.035, 0.95, 1e-11
UP = np.arange(8, 18)
DOWN = -np.arange(6, 16)
UP_PROB = np.arange(51, 71, 2) / 100
LABELS = ("A", "B", "C")
PORTFOLIOS = np.array([
    [1] * 10,
    [2] * 5 + [3] * 5,
    [0] * 5 + [8] * 5,
])
FEASIBLE = PORTFOLIOS.sum(axis=1)[None, :] <= GRID[:, None]
OUTPUT = Path(__file__).resolve().parent / "results"


def wealth_transition(state, action, returns):
    # Whole-dollar positions and integer percentage returns give exact cents.
    cents = 100 * GRID[state] + returns @ PORTFOLIOS[action]
    rewards = -np.expm1(-ALPHA * cents / 100)
    dest = np.where(cents < 100 * L, LOW,
                    np.where(cents >= 100 * H, HIGH, cents // 100 - L))
    return rewards, dest


def model():
    """Compute r(x,a) and P(x'|x,a) by summing the joint outcome law."""
    ups = np.array(list(product((False, True), repeat=len(UP))))
    returns = np.where(ups, UP, DOWN)
    probabilities = np.where(ups, UP_PROB, 1 - UP_PROB).prod(axis=1)
    shape = FEASIBLE.shape
    rewards = np.zeros(shape)
    transitions = np.zeros((*shape, len(GRID)))
    for state, action in zip(*np.where(FEASIBLE)):
        reward, dest = wealth_transition(state, action, returns)
        rewards[state, action] = probabilities @ reward
        transitions[state, action] = np.bincount(
            dest, weights=probabilities, minlength=HIGH + 1
        )[:len(GRID)]
    return rewards, transitions


def action_values(rewards, transitions, values):
    return np.where(FEASIBLE, rewards + GAMMA * (transitions @ values), -np.inf)


def value_iteration(rewards, transitions):
    values = np.zeros(len(GRID))
    trace = [values[START]]
    while True:
        # The assignment's v[k+1] = B* v[k] uses the same old vector
        # for all states in a sweep.
        updated = action_values(rewards, transitions, values).max(axis=1)
        trace.append(updated[START])
        residual = np.max(np.abs(updated - values))
        values = updated
        if residual <= ETA:
            greedy = action_values(rewards, transitions, values).argmax(axis=1)
            return values, greedy, trace, residual


def plot_trace(filename, x, y, xlabel, ylabel):
    OUTPUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.7, 1.65))
    fig.subplots_adjust(left=.15, right=.98, bottom=.29, top=.95)
    ax.plot(x, y, color="#174778", marker="o", markersize=3 if len(x) < 10 else 0)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if len(x) < 10:
        ax.set_xticks(x)
    ax.grid(alpha=.22)
    fig.savefig(OUTPUT / filename)
    plt.close(fig)


if __name__ == "__main__":
    values, greedy, trace, residual = value_iteration(*model())
    plot_trace("value_iteration.pdf", range(len(trace)), trace, "Sweep", r"$v_k(x_0)$")
    print(f"Sweeps={len(trace)-1}, residual={residual:.3g}, "
          f"v(x0)={values[START]:.12f}, portfolio={LABELS[greedy[START]]}")


