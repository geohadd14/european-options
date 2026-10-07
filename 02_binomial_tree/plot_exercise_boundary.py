"""Draw the early exercise boundary of an American put, and what it is worth.

    python plot_exercise_boundary.py    writes exercise_boundary.png

Left panel traces the critical stock price S* through the life of the option.
It rises to meet K at expiry, because exercising early costs the remaining
time value and the interest on K, and the closer to expiry the less there is
to give up. Two step counts are drawn: the coarse tree shows the staircase the
boundary really is on a discrete grid, and the sawtooth between the odd and
even grids; the fine one is sampled every other level so the grid stays fixed
and the rise comes out monotone. Both stop short of t = 0, because the
cheapest node the tree can reach at level n is S0 * d**n and early on that is
still above the boundary, so those levels report nan.

Right panel is the same information in money: P - p, the American put minus
its European twin, against spot. Far out of the money the exercise region is
unreachable and the premium goes to zero; deep in the money the American put
converges on K - S0 while the European one does not, so the gap widens.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from binomial import american_price, early_exercise_premium, european_price, exercise_boundary

S0, K, T, r, SIGMA = 40.0, 40.0, 1.0, 0.05, 0.30
N_COARSE, N_FINE, N_PREMIUM = 40, 400, 300

fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))

t_coarse, b_coarse = exercise_boundary(S0, K, T, r, SIGMA, N_COARSE, "put")
t_fine, b_fine = exercise_boundary(S0, K, T, r, SIGMA, N_FINE, "put")

# Raw, every level, so the sawtooth between the two offset grids is visible.
left.step(t_coarse, b_coarse, where="post", linewidth=1.0, alpha=0.5,
          color="0.45", label=f"N = {N_COARSE}, every level (the sawtooth)")
# Every other level holds the grid fixed and the staircase comes out monotone.
left.plot(t_fine[::2], b_fine[::2], linewidth=1.8, color="C1",
          label=f"N = {N_FINE}, every other level")
left.axhline(K, color="black", linestyle="--", linewidth=1.2, label=f"K = {K:.0f}")
left.set_xlabel("time (years)")
left.set_ylabel("critical stock price S*")
left.set_title(f"Early exercise boundary, American put\n"
               f"K={K:.0f} T={T:.0f}y r={r:.0%} sigma={SIGMA:.0%}")
left.legend(loc="upper left", fontsize=9)
left.grid(alpha=0.25)
left.set_ylim(26.5, 41.5)
left.annotate("hold above the curve", xy=(0.62, 39.0), fontsize=10, color="0.3")
left.annotate("exercise below it", xy=(0.10, 29.4), fontsize=10, color="0.3")

spots = np.linspace(15.0, 80.0, 130)
premium = np.array([early_exercise_premium(s, K, T, r, SIGMA, N_PREMIUM, "put")
                    for s in spots])

right.plot(spots, premium, linewidth=1.6)
right.axvline(K, color="black", linestyle="--", linewidth=1.2, label=f"K = {K:.0f}")
right.set_xlabel("spot today (S0)")
right.set_ylabel("P - p, early exercise premium")
right.set_title(f"What the right to exercise early is worth\nN = {N_PREMIUM}")
right.legend()
right.grid(alpha=0.25)

fig.tight_layout()
fig.savefig("exercise_boundary.png", dpi=150)
print("wrote exercise_boundary.png")

finite = ~np.isnan(b_fine)
print(f"\nboundary, N={N_FINE}: {finite.sum()} of {N_FINE + 1} levels defined, "
      f"first at t={t_fine[finite][0]:.3f}")
print("  t        S*")
for target in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
    i = int(np.argmin(np.abs(t_fine - target)))
    print(f"  {t_fine[i]:.3f}   {b_fine[i]:.3f}")

print("\nearly exercise premium:")
for s in (25.0, 35.0, 40.0, 50.0, 70.0):
    am = american_price(s, K, T, r, SIGMA, N_PREMIUM, "put")
    eu = european_price(s, K, T, r, SIGMA, N_PREMIUM, "put")
    print(f"  S0={s:5.1f}   American {am:7.4f}   European {eu:7.4f}   premium {am - eu:7.4f}")

call_premium = early_exercise_premium(S0, K, T, r, SIGMA, N_PREMIUM, "call", q=0.0)
print(f"\nsame option as a call with no dividends: premium = {call_premium:.1e} "
      f"(never worth exercising early)")
