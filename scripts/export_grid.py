"""Precompute the Greeks over a grid and write them out for the web page.

    python scripts/export_grid.py    writes docs/greeks_data.js

The page has sliders but no maths in it. Every number it draws was computed
here, by the same functions the tests check, so there is one implementation of
Black-Scholes in this project rather than one in Python and a second in
JavaScript that could quietly disagree with it.

Grid size is a trade against file size: spot every 0.5 keeps the gamma spike of
a near dated option from being missed between samples, and the whole thing
lands under a megabyte.

Written as a .js file assigning a global rather than as .json, because browsers
block fetch on file:// URLs. This way the page opens by double clicking it as
well as over GitHub Pages.
"""

import json
import os

from european_options.greeks import all_greeks

K, R, Q = 100.0, 0.05, 0.0
SPOTS = [60.0 + 0.5 * i for i in range(161)]
MATURITIES = [(1 / 52, "1 week"), (1 / 12, "1 month"), (0.25, "3 months"),
              (0.5, "6 months"), (1.0, "1 year"), (2.0, "2 years")]
SIGMAS = [0.10, 0.15, 0.20, 0.30, 0.40, 0.60]
GREEKS = ["price", "delta", "gamma", "vega", "theta", "rho"]

# Quoted units, so the page shows the size of move a desk would talk about
# rather than the raw partial derivative.
SCALE = {"price": 1.0, "delta": 1.0, "gamma": 1.0,
         "vega": 1 / 100.0, "theta": 1 / 365.0, "rho": 1 / 100.0}


def surface(kind):
    """[sigma][maturity][greek] -> list of values across spot."""
    out = []
    for sigma in SIGMAS:
        by_maturity = []
        for T, _ in MATURITIES:
            rows = {g: [] for g in GREEKS}
            for S0 in SPOTS:
                g = all_greeks(S0, K, T, R, sigma, kind, Q)
                for name in GREEKS:
                    rows[name].append(round(g[name] * SCALE[name], 6))
            by_maturity.append([rows[name] for name in GREEKS])
        out.append(by_maturity)
    return out


# The claim the page is built around, computed here so the page hardcodes
# nothing. One day is in this list but not in the grid above, because a curve
# that steep is not worth plotting.
ATM_DELTA = [(2.0, "2 years"), (1.0, "1 year"), (0.25, "3 months"),
             (1 / 52, "1 week"), (1 / 365, "1 day")]

payload = {
    "K": K, "r": R, "q": Q,
    "atmDelta": [{"label": label,
                  "delta": round(all_greeks(K, K, T, R, 0.20, "call", Q)["delta"], 5)}
                 for T, label in ATM_DELTA],
    "spots": SPOTS,
    "maturities": [t for t, _ in MATURITIES],
    "maturityLabels": [label for _, label in MATURITIES],
    "sigmas": SIGMAS,
    "greeks": GREEKS,
    "units": {"price": "currency", "delta": "per 1.00 of spot",
              "gamma": "delta per 1.00 of spot", "vega": "per volatility point",
              "theta": "per calendar day", "rho": "per rate point"},
    "call": surface("call"),
    "put": surface("put"),
}

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "greeks_data.js")
with open(path, "w") as f:
    f.write("window.GREEKS_DATA = ")
    json.dump(payload, f, separators=(",", ":"))
    f.write(";\n")

size = os.path.getsize(path)
print(f"wrote {path}  ({size / 1024:.0f} KB)")
print(f"  {len(SPOTS)} spots x {len(MATURITIES)} maturities x {len(SIGMAS)} vols "
      f"x 2 kinds x {len(GREEKS)} greeks")
