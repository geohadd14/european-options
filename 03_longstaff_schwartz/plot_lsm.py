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

for est, label in [(ins, "in-sample"), (oos, "out-of-sample")]:
    price = np.array([e.price for e in est])
    se = np.array([e.standard_error for e in est])
    left.fill_between(path_counts, price - 1.96 * se, price + 1.96 * se, alpha=0.15)
    left.semilogx(path_counts, price, marker="o", markersize=3, linewidth=1.2, label=label)
left.axhline(bermudan, color="black", linestyle="--", linewidth=1.2,
             label=f"tree, same 50 dates = {bermudan:.4f}")
left.axhline(european, color="grey", linestyle=":", linewidth=1.2,
             label=f"European = {european:.4f}")
left.set_xlabel("paths simulated")
left.set_ylabel("put price")
left.set_title(f"American put, S0 = {S0:g}, K = {K:g}, sigma = {SIGMA:.0%}, T = {T:g}")
left.legend()

paths = simulate_paths(S0, T, r, SIGMA, 200_000, N_DATES, rng=rng)
coefficients, _ = fit_exercise_rule(paths, K, T, r, "put")
boundary = exercise_boundary(coefficients, K, "put")
times = np.linspace(0, T, N_DATES + 1)
right.plot(times, boundary, marker="o", markersize=3, linewidth=1.2,
           label="LSM exercise boundary")
right.axhline(K, color="grey", linestyle=":", linewidth=1.2, label="strike")
right.set_xlabel("time (years)")
right.set_ylabel("spot")
right.set_title("Exercise when the spot is below the line")
right.legend()

fig.tight_layout()
fig.savefig("lsm.png", dpi=130)
print(f"tree {bermudan:.4f}  last in-sample {ins[-1]}  last out-of-sample {oos[-1]}")
