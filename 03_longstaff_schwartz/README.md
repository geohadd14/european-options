# American options by least squares Monte Carlo

Longstaff-Schwartz in Python: an American option priced by simulation, with the
exercise decision learned by regression, and checked against a lattice on all 20
put cases of the original paper.

![LSM price against path count, and the exercise boundary](lsm.png)

## The problem

A European option can be priced by simulation directly: simulate S_T, average the
discounted payoff. An American option cannot, because at every date the holder
chooses between exercising now and waiting, and the value of waiting is a
conditional expectation:

```
continuation at t_k = E[ e^(-r dt) * V(t_k+1) | S(t_k) ]
```

Inside a simulation each path only knows its own future, not that expectation.
Longstaff and Schwartz estimate it across paths by least squares.

## The algorithm

The option is treated as a Bermudan with M exercise dates t_k = k * T / M, which
tends to the American price as M grows. 50 dates per year here.

```
1. simulate N paths of S on the M dates (exact GBM step, no Euler error)
2. at T, each path's cash flow is the payoff
3. for k = M-1 down to 1:
     discount every cash flow one step, to t_k
     on the in-the-money paths, regress those cash flows on basis functions of S(t_k)
     fitted value = estimated continuation value
     where payoff(S(t_k)) > continuation, exercise: cash flow becomes the payoff
4. price = mean of the cash flows discounted to 0
```

Only in-the-money paths enter the regression: they are the only ones with a
decision to make, and fitting on them puts the polynomial where the boundary is.
The regression target is the realised cash flow, not the previous fitted value, so
the regression errors do not pile up through the dates.

The basis is in x = S / K, either powers 1, x, ..., x^d or the weighted Laguerre
polynomials exp(-x/2) * L_n(x) of the paper. Dividing by K keeps x near 1, so x^5
does not reach 10^8 and the least squares stay well conditioned.

## Two estimates, and why both

- **In-sample.** The same paths fit the regressions and are priced. The rule has
  seen the paths it is graded on, which pushes the price up slightly.
- **Out-of-sample.** The coefficients are frozen and run forward on a fresh set
  of paths: each path stops at the first date where its payoff beats the fitted
  continuation. Any exercise rule is at most optimal, so this estimate is a lower
  bound on average.

The two land within a standard error of each other here, which says the
regression is not overfitting at degree 3 and 100,000 paths.

## Validation

No closed form exists for an American put, so the reference is a Cox Ross
Rubinstein tree (`tree.py`) allowed to exercise only on the same 50 dates per
year, 40 tree steps between dates. K = 40, r = 6%, 100,000 paths, degree 3 power
basis, one seed for the whole table.

| S0 | sigma | T | European | American tree | Bermudan tree | LSM in | LSM out | s.e. |
|---|---|---|---|---|---|---|---|---|
| 36 | 0.2 | 1 | 3.844 | 4.487 | 4.478 | 4.483 | 4.472 | 0.009 |
| 36 | 0.2 | 2 | 3.763 | 4.848 | 4.840 | 4.831 | 4.839 | 0.011 |
| 36 | 0.4 | 1 | 6.711 | 7.109 | 7.101 | 7.120 | 7.094 | 0.019 |
| 36 | 0.4 | 2 | 7.700 | 8.514 | 8.507 | 8.511 | 8.519 | 0.023 |
| 38 | 0.2 | 1 | 2.852 | 3.257 | 3.250 | 3.254 | 3.241 | 0.009 |
| 38 | 0.2 | 2 | 2.991 | 3.751 | 3.745 | 3.745 | 3.742 | 0.011 |
| 38 | 0.4 | 1 | 5.834 | 6.155 | 6.148 | 6.161 | 6.149 | 0.019 |
| 38 | 0.4 | 2 | 6.979 | 7.675 | 7.668 | 7.678 | 7.671 | 0.022 |
| 40 | 0.2 | 1 | 2.066 | 2.320 | 2.314 | 2.317 | 2.314 | 0.009 |
| 40 | 0.2 | 2 | 2.356 | 2.890 | 2.885 | 2.885 | 2.880 | 0.011 |
| 40 | 0.4 | 1 | 5.060 | 5.318 | 5.312 | 5.323 | 5.316 | 0.018 |
| 40 | 0.4 | 2 | 6.326 | 6.923 | 6.917 | 6.922 | 6.920 | 0.022 |
| 42 | 0.2 | 1 | 1.465 | 1.621 | 1.617 | 1.618 | 1.622 | 0.008 |
| 42 | 0.2 | 2 | 1.841 | 2.217 | 2.213 | 2.215 | 2.204 | 0.010 |
| 42 | 0.4 | 1 | 4.379 | 4.588 | 4.583 | 4.592 | 4.588 | 0.017 |
| 42 | 0.4 | 2 | 5.736 | 6.250 | 6.245 | 6.255 | 6.246 | 0.021 |
| 44 | 0.2 | 1 | 1.017 | 1.113 | 1.110 | 1.111 | 1.114 | 0.007 |
| 44 | 0.2 | 2 | 1.429 | 1.693 | 1.690 | 1.687 | 1.683 | 0.009 |
| 44 | 0.4 | 1 | 3.783 | 3.953 | 3.948 | 3.955 | 3.959 | 0.016 |
| 44 | 0.4 | 2 | 5.202 | 5.647 | 5.642 | 5.647 | 5.638 | 0.021 |

Every LSM price is within about one standard error of the Bermudan tree, the
right target since both exercise on the same dates. The American tree sits
0.003 to 0.009 higher: that gap is the value of exercising between dates, not
an error in the simulation.

The tests (`test_lsm.py`) also check:

- the paper's eight path worked example: 0.1144, with the same exercise dates path by path
- an American put strictly above the European one
- a call without dividends never exercised early, and priced at the European value
- a call with a 10% dividend yield worth more than the European, and matching the tree
- the European payoff on the same paths matching Black-Scholes
- out-of-sample prices averaging below the reference across seeds
- the Laguerre basis agreeing with the power basis
- the standard error falling by 4 when paths go up by 16, and antithetic draws tightening it

## Running it

```bash
python -m pytest 03_longstaff_schwartz -q
cd 03_longstaff_schwartz && python plot_lsm.py
```

```python
from lsm import price_american

res = price_american(S0=36, K=40, T=1, r=0.06, sigma=0.2, kind="put")
res.out_of_sample.price, res.out_of_sample.confidence_interval()
```

## Files

| File | What it does |
|---|---|
| `lsm.py` | path simulation, the backward fit, the forward pass, the exercise boundary |
| `tree.py` | CRR tree with an optional Bermudan exercise grid, the reference |
| `black_scholes.py` | European closed form, for the premium and the European check |
| `test_lsm.py` | the checks above |
| `plot_lsm.py` | the figure at the top |

## Reference

Longstaff, F. and Schwartz, E. (2001), Valuing American Options by Simulation: A
Simple Least-Squares Approach, Review of Financial Studies 14(1).
