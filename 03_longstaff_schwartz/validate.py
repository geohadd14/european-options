"""The 20 put cases of the original paper, priced by LSM and by the tree.

    python validate.py    prints the validation table of the README

K = 40, r = 6%, 50 exercise dates per year, 100,000 paths, degree 3 power basis.
"""

import numpy as np

from black_scholes import put_price
from lsm import price_american
from tree import tree_price

K, R = 40.0, 0.06

print("| S0 | sigma | T | European | American tree | Bermudan tree | LSM in | LSM out | s.e. |")
print("|---|---|---|---|---|---|---|---|---|")
for S0 in (36.0, 38.0, 40.0, 42.0, 44.0):
    for sigma in (0.2, 0.4):
        for T in (1, 2):
            n_dates = 50 * T
            res = price_american(S0, K, T, R, sigma, n_paths=100_000, n_dates=n_dates,
                                 rng=np.random.default_rng(7))
            bermudan = tree_price(S0, K, T, R, sigma, n_steps=40 * n_dates, exercise_every=40)
            american = tree_price(S0, K, T, R, sigma, n_steps=5000)
            print(f"| {S0:g} | {sigma:.1f} | {T} | {put_price(S0, K, T, R, sigma):.3f} "
                  f"| {american:.3f} | {bermudan:.3f} | {res.in_sample.price:.3f} "
                  f"| {res.out_of_sample.price:.3f} | {res.out_of_sample.standard_error:.3f} |")
