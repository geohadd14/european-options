"""The backward pass as an animation, one frame per exercise date.

    python animate_lsm.py    writes lsm_backward.gif

Each frame is one date, walking back from expiry: the dots are what holding on
actually paid on each in-the-money path, the dark curve is the regression through
them, the orange line is what exercising pays now. Where the line is above the
curve, the put is exercised. Same loop as fit_exercise_rule, kept here with the
frames recorded.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from lsm import basis, payoff, simulate_paths

NAVY, TEAL, ORANGE, RED, SAND = "#264653", "#2a9d8f", "#f4a261", "#e76f51", "#e9c46a"

S0, K, T, r, SIGMA, N_DATES, DEGREE = 36.0, 40.0, 1.0, 0.06, 0.2, 50, 3

rng = np.random.default_rng(11)
paths = simulate_paths(S0, T, r, SIGMA, 40_000, N_DATES, rng=rng)
shown = rng.choice(len(paths), 1500, replace=False)
disc = np.exp(-r * T / N_DATES)

frames = []
cash = payoff(paths[:, -1], K, "put")
for k in range(N_DATES - 1, 0, -1):
    cash = cash * disc
    exercise_value = payoff(paths[:, k], K, "put")
    itm = exercise_value > 0
    beta, *_ = np.linalg.lstsq(basis(paths[itm, k] / K, DEGREE), cash[itm], rcond=None)
    sel = shown[itm[shown]]
    frames.append((k, paths[sel, k].copy(), cash[sel].copy(), beta))
    exercise = itm & (exercise_value > basis(paths[:, k] / K, DEGREE) @ beta)
    cash[exercise] = exercise_value[exercise]

frames = frames[::2] + [frames[-1]] * 6        # every other date, then hold the last

grid = np.linspace(29.0, 40.0, 400)
fig, ax = plt.subplots(figsize=(8, 4.6))


def draw(frame):
    k, spots, held, beta = frame
    continuation = basis(grid / K, DEGREE) @ beta
    exercise_value = payoff(grid, K, "put")
    zone = exercise_value > continuation
    boundary = grid[zone].max() if zone.any() else np.nan

    ax.clear()
    ax.scatter(spots, held, s=6, color=TEAL, alpha=0.35, linewidths=0,
               label="what holding on paid, per path")
    ax.plot(grid, continuation, color=NAVY, linewidth=2.4, label="regression = value of waiting")
    ax.plot(grid, exercise_value, color=ORANGE, linewidth=2.4, label="exercise now = K - S")
    if zone.any():
        ax.axvspan(grid[0], boundary, color=RED, alpha=0.08)
        ax.axvline(boundary, color=RED, linestyle="--", linewidth=1.2)
        ax.text(boundary - 0.2, 11.6, f"exercise below {boundary:.2f}", color=RED,
                ha="right", fontsize=10, fontweight="bold")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(-0.3, 12.5)
    ax.set_xlabel("spot at this date")
    ax.set_ylabel("value")
    ax.set_title(f"Date {k} of {N_DATES}  (t = {k * T / N_DATES:.2f} years), walking back from expiry",
                 loc="left", fontsize=11, color=NAVY)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9, edgecolor="none")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.25)
    fig.tight_layout()


anim = FuncAnimation(fig, draw, frames=frames)
anim.save("lsm_backward.gif", writer=PillowWriter(fps=4), dpi=90)
