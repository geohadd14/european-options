# Black-Scholes and the Greeks

The closed form price of a European option and its five sensitivities, written from
the derivatives rather than looked up, with every one of them checked against a bumped
price.

![The five Greeks against spot, for three maturities](greeks.png)

**[Interactive version](https://geohadd14.github.io/quant-projects/)**: drag spot, expiry
and volatility and watch the six curves move together. The page holds no maths; every
number on it was computed by `export_grid.py` with the same functions the tests check.

## The thing I learned building it

An at the money call is not a 0.5 delta. It is close, it gets closer as expiry
approaches, but it is never a half. Delta for a call is `N(d1)`, and `d1` keeps a drift
term when spot equals the strike:

```
d1 = [ ln(S0/K) + (r - q + sigma^2/2) * T ] / (sigma * sqrt(T))

at S0 = K the log term is zero, leaving

d1 = (r - q + sigma^2/2) * sqrt(T) / sigma   >  0
```

So `N(d1) > 0.5` at every maturity. With `K = S0 = 100`, `sigma = 20%`, `r = 5%`:

| Time to expiry | Delta | Above 0.5 |
|---|---|---|
| 2 years | 0.68969 | +0.18969 |
| 1 year | 0.63683 | +0.13683 |
| 3 months | 0.56946 | +0.06946 |
| 1 week | 0.51936 | +0.01936 |
| 1 day | 0.50731 | +0.00731 |

The gap shrinks like `sqrt(T)`: quarter the time left and you only halve the distance
to a half. Fine as a rule of thumb for something expiring this week, fourteen delta
points out on a one year option.

A call and a put on the same strike have the same vega and the same gamma. Put call
parity, `c - p = S0 e^(-qT) - K e^(-rT)`, has no volatility in it, so differentiating
both sides in sigma gives zero. The same argument gives deltas that differ by exactly
`e^(-qT)`. Both are asserted in the tests.

## What is implemented

| Function | What it does |
|---|---|
| `closed_form.call_price`, `put_price` | The formula, with a continuous dividend yield `q` |
| `delta(...)` | `e^(-qT) N(d1)` for a call, `-e^(-qT) N(-d1)` for a put. The hedge ratio |
| `gamma(...)` | `e^(-qT) n(d1) / (S0 sigma sqrt(T))`. No `kind` argument, same for both |
| `vega(...)` | `S0 e^(-qT) n(d1) sqrt(T)`, per 1.00 of volatility |
| `theta(...)` | Per year. Theta is `-dV/dT`, since time passing shrinks `T` |
| `rho(...)` | `K T e^(-rT) N(d2)` for a call, the mirror with a minus for a put |
| `all_greeks(...)` | Price and all five in one dict |

Units are the thing most easily got wrong, so they are stated on every function.
`vega / 100` is the move for one volatility point, `theta / 365` one calendar day of
decay, `rho / 100` one rate point. The plot and the web page use those.

## Validation

Reproduce with `python -m pytest` from the repo root.

| Check | Expected | Got |
|---|---|---|
| Every Greek against a bumped price | Analytic equals the finite difference | Agrees to `1e-6` relative across 5 parameter sets, both kinds |
| Gamma against a second difference | Same | Agrees to `1e-4` relative |
| `delta_call - delta_put` | Exactly `e^(-qT)` | Holds |
| Gamma and vega, call against put | Identical | Holds |
| At the money call delta | Strictly above 0.5 | `0.63683` at one year |
| Convergence of that gap | Quartering `T` halves it | Ratio `2.000` to `1e-3` |
| Deep in the money call delta | Tends to `e^(-qT)` | Matches to `1e-6` |
| Deep in the money European put theta | Can be positive | Positive at `S0 = 20`, `K = 100` |
| Exported web grid | Matches the functions it came from | Matches to `1e-9` |

The finite difference tests are the ones that matter. Bumping the price and measuring
the slope is an independent route to the same number, and it catches an algebra slip
that reading the code never would.

## Usage

```bash
python -m pytest                  # from the repo root
python plot_greeks.py             # writes greeks.png
python export_grid.py             # writes ../docs/greeks_data.js for the web page
```

## Next

- Implied volatility by inverting the price with Newton's method, which needs vega.
- Vanna and volga, the second order Greeks a vol desk actually watches.
- The same Greeks by finite differencing the binomial tree, and how many steps it
  takes before they agree with these.
