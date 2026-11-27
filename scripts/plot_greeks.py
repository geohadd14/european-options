"""Draw the five Greeks against spot, for three maturities.

    python scripts/plot_greeks.py    writes figures/greeks.png

Plotted in the units a desk quotes rather than the raw derivatives: vega per
volatility point and theta per calendar day, so the numbers are the size of the
move you would actually see.

What the panels are for. Delta crossing above 0.5 at the strike is the headline,
since the usual shorthand is that an at the money call is a 0.5 delta and it
never quite is. Gamma and vega both peak at the strike but move opposite ways as
expiry approaches: gamma spikes, vega collapses, because a nearly expired option
reacts violently to spot and barely at all to a volatility forecast that has no
time left to matter.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from european_options.greeks import delta, gamma, rho, theta, vega

K, R, SIGMA, Q = 100.0, 0.05, 0.20, 0.0
KIND = "call"
MATURITIES = [(1.0, "1 year"), (0.25, "3 months"), (1 / 52, "1 week")]
SPOTS = np.linspace(60.0, 140.0, 401)

# (label, function of (S0, T), y-axis label). vega and theta are rescaled into
# the units they get quoted in.
PANELS = [
    ("Delta", lambda s, t: delta(s, K, t, R, SIGMA, KIND, Q), "per 1.00 of spot"),
    ("Gamma", lambda s, t: gamma(s, K, t, R, SIGMA, Q), "delta change per 1.00 of spot"),
    ("Vega", lambda s, t: vega(s, K, t, R, SIGMA, Q) / 100.0, "per volatility point"),
    ("Theta", lambda s, t: theta(s, K, t, R, SIGMA, KIND, Q) / 365.0, "per calendar day"),
    ("Rho", lambda s, t: rho(s, K, t, R, SIGMA, KIND, Q) / 100.0, "per rate point"),
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for ax, (name, fn, ylabel) in zip(axes.flat, PANELS):
    for T, label in MATURITIES:
        ax.plot(SPOTS, [fn(s, T) for s in SPOTS], linewidth=1.7, label=label)
    ax.axvline(K, color="black", linestyle="--", linewidth=0.9)
    ax.axhline(0, color="0.7", linewidth=0.8)
    ax.set_title(name, fontsize=12)
    ax.set_xlabel("spot")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(alpha=0.2)

# Delta gets the 0.5 line, since the whole point of the panel is that the curve
# does not cross it at the strike.
axes.flat[0].axhline(0.5, color="crimson", linestyle=":", linewidth=1.2)
axes.flat[0].annotate("0.5", xy=(61, 0.52), color="crimson", fontsize=9)

# Sixth panel is the legend and a table rather than another curve.
table = axes.flat[5]
table.axis("off")
handles, labels = axes.flat[0].get_legend_handles_labels()
table.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
             fontsize=11, title="time to expiry")
rows = []
for T, label in MATURITIES:
    d = delta(K, K, T, R, SIGMA, KIND, Q)
    rows.append([label, f"{d:.4f}", f"{d - 0.5:+.4f}"])
table.set_title("At the money call delta", fontsize=12, y=0.72)
tbl = table.table(cellText=rows,
                  colLabels=["maturity", "delta", "above 0.5"],
                  loc="center", cellLoc="center", bbox=[0.08, 0.12, 0.84, 0.45])
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)

fig.suptitle(f"Black-Scholes Greeks, {KIND}, K={K:.0f}, r={R:.0%}, sigma={SIGMA:.0%}",
             fontsize=14)
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parents[1] / "figures" / "greeks.png", dpi=150)
print("wrote greeks.png")

print(f"\nat the money call delta, K = S0 = {K:.0f}, sigma = {SIGMA:.0%}, r = {R:.0%}")
for T, label in [(2.0, "2 years"), (1.0, "1 year"), (0.25, "3 months"),
                 (1 / 52, "1 week"), (1 / 365, "1 day")]:
    d = delta(K, K, T, R, SIGMA, KIND, Q)
    print(f"  {label:<9} {d:.5f}   {d - 0.5:+.5f} above a half")
