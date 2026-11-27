"""Convergence plot: Monte Carlo price and error against path count.

    python scripts/plot_convergence.py    writes figures/convergence.png

Left panel: the simulated call price wandering into the Black-Scholes value as
paths are added, with the 95% confidence band around it.

Right panel: all three estimators fall on the same 1/sqrt(n) slope, only the
constant in front differs. Measured here, the control variate runs about 2.6
times tighter than plain sampling and antithetic about 1.4 times, so matching
them by brute force would cost roughly 7 times and 2 times the paths.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from european_options.black_scholes import call_price
from european_options.monte_carlo import european, european_control_variate

S0, K, T, r, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.20

bs = call_price(S0, K, T, r, SIGMA)

# One seed for the whole figure so the panels describe the same experiment.
rng = np.random.default_rng(20260828)

path_counts = np.unique(np.logspace(2, 5.7, 40).astype(int) // 2 * 2)

plain, anti, control = [], [], []
for n in path_counts:
    plain.append(european(S0, K, T, r, SIGMA, "call", n_paths=int(n), rng=rng))
    anti.append(european(S0, K, T, r, SIGMA, "call", n_paths=int(n), rng=rng,
                         antithetic=True))
    control.append(european_control_variate(S0, K, T, r, SIGMA, "call",
                                            n_paths=int(n), rng=rng))

prices = np.array([e.price for e in plain])
errors = np.array([e.standard_error for e in plain])

fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))

left.fill_between(path_counts, prices - 1.96 * errors, prices + 1.96 * errors,
                  alpha=0.2, label="95% confidence band")
left.semilogx(path_counts, prices, linewidth=1.2, label="Monte Carlo")
left.axhline(bs, color="black", linestyle="--", linewidth=1.2,
             label=f"Black-Scholes = {bs:.4f}")
left.set_xlabel("paths simulated")
left.set_ylabel("call price")
left.set_title(f"Convergence: S0={S0:.0f} K={K:.0f} T={T:.0f}y "
               f"r={r:.0%} sigma={SIGMA:.0%}")
left.legend()
left.grid(alpha=0.25)

for series, label in ((plain, "plain sampling"),
                      (anti, "antithetic variates"),
                      (control, "control variate")):
    right.loglog(path_counts, [e.standard_error for e in series], linewidth=1.2,
                 label=label)

# Reference slope, anchored on the first plain-sampling point so the comparison
# is with the slope and not the level.
reference = errors[0] * np.sqrt(path_counts[0] / path_counts)
right.loglog(path_counts, reference, color="black", linestyle=":", linewidth=1.0,
             label="1 / sqrt(n)")
right.set_xlabel("paths simulated")
right.set_ylabel("standard error")
right.set_title("Same slope, different constant")
right.legend()
right.grid(alpha=0.25, which="both")

fig.tight_layout()
fig.savefig(Path(__file__).resolve().parents[1] / "figures" / "convergence.png", dpi=150)

print("wrote convergence.png")
print(f"  Black-Scholes            {bs:.6f}")
for n in (1_000, 10_000, 100_000, 500_000):
    p = european(S0, K, T, r, SIGMA, "call", n_paths=n, rng=rng)
    a = european(S0, K, T, r, SIGMA, "call", n_paths=n, rng=rng, antithetic=True)
    c = european_control_variate(S0, K, T, r, SIGMA, "call", n_paths=n, rng=rng)
    print(f"  n={n:<8} plain {p.price:.4f} +/- {1.96 * p.standard_error:.4f}"
          f"   antithetic +/- {1.96 * a.standard_error:.4f}"
          f"   control +/- {1.96 * c.standard_error:.4f}")
