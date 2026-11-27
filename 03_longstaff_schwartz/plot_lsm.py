"""Two panels for the README.

    python plot_lsm.py    writes lsm.png

Left: in-sample and out-of-sample prices against path count, with 95% bands, next to
the tree price of the same Bermudan put and the European price.
Right: the exercise boundary read off the fitted regressions, the spot below which
the put is exercised at each date.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from black_scholes import put_price
from lsm import exercise_boundary, fit_exercise_rule, price_american, simulate_paths
from tree import tree_price

NAVY, TEAL, ORANGE, RED, GREY = "#264653", "#2a9d8f", "#f4a261", "#e76f51", "#8d99ae"

S0, K, T, r, SIGMA, N_DATES = 36.0, 40.0, 1.0, 0.06, 0.2, 50

rng = np.random.default_rng(20261127)
bermudan = tree_price(S0, K, T, r, SIGMA, n_steps=40 * N_DATES, exercise_every=40)
european = put_price(S0, K, T, r, SIGMA)

path_counts = np.unique(np.logspace(3, 5.3, 18).astype(int))
ins, oos = [], []
for n in path_counts:
    res = price_american(S0, K, T, r, SIGMA, n_paths=int(n), n_dates=N_DATES, rng=rng)
    ins.append(res.in_sample)
    oos.append(res.out_of_sample)

fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))

for est, label, colour in [(ins, "LSM in-sample", TEAL), (oos, "LSM out-of-sample", ORANGE)]:
    price = np.array([e.price for e in est])
    se = np.array([e.standard_error for e in est])
    left.fill_between(path_counts, price - 1.96 * se, price + 1.96 * se, color=colour, alpha=0.15)
    left.semilogx(path_counts, price, marker="o", markersize=3.5, linewidth=1.6,
                  color=colour, label=label)
left.axhline(bermudan, color=NAVY, linestyle="--", linewidth=1.6,
             label=f"tree on the same 50 dates = {bermudan:.4f}")
left.axhline(european, color=GREY, linestyle=":", linewidth=1.6,
             label=f"European (Black-Scholes) = {european:.4f}")
left.annotate("", xy=(1.3e5, european), xytext=(1.3e5, bermudan),
              arrowprops=dict(arrowstyle="<->", color=RED, lw=1.4, shrinkA=0, shrinkB=0))
left.text(1.15e5, (european + bermudan) / 2,
          f"early exercise\npremium {bermudan - european:.2f}",
          ha="right", va="center", color=RED, fontsize=10, fontweight="bold")
left.set_xlabel("paths simulated")
left.set_ylabel("put price")
left.set_title(f"American put, S0 = {S0:g}, K = {K:g}, sigma = {SIGMA:.0%}, T = {T:g} year",
               loc="left", color=NAVY)
left.legend(loc="lower left", fontsize=9, framealpha=0.9, edgecolor="none")

paths = simulate_paths(S0, T, r, SIGMA, 200_000, N_DATES, rng=rng)
coefficients, _ = fit_exercise_rule(paths, K, T, r, "put")
boundary = exercise_boundary(coefficients, K, "put")
times = np.linspace(0, T, N_DATES + 1)
ok = ~np.isnan(boundary)
right.fill_between(times[ok], 28, boundary[ok], color=RED, alpha=0.12)
right.plot(times[ok], boundary[ok], color=RED, linewidth=2.2, label="exercise boundary")
right.axhline(K, color=GREY, linestyle=":", linewidth=1.6, label="strike")
right.text(0.08, 30.5, "exercise", color=RED, fontsize=12, fontweight="bold")
right.text(0.08, 37.5, "hold", color=NAVY, fontsize=12, fontweight="bold")
right.set_ylim(28, 41)
right.set_xlim(0, T)
right.set_xlabel("time (years)")
right.set_ylabel("spot")
right.set_title("Where the regressions say to exercise", loc="left", color=NAVY)
right.legend(loc="upper right", fontsize=9, framealpha=0.9, edgecolor="none")

for ax in (left, right):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig("lsm.png", dpi=130)
print(f"tree {bermudan:.4f}  last in-sample {ins[-1]}  last out-of-sample {oos[-1]}")
