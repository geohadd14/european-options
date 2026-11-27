# Monte Carlo option pricer

European and path dependent options priced by simulating geometric Brownian motion
under the risk neutral measure, with antithetic and control variate sampling and an
error bar on every price. NumPy only.

![Monte Carlo price converging to the Black-Scholes value](convergence.png)

Left: the simulated call price wandering into the closed form value as paths are
added, inside its own 95% confidence band. Right: all three estimators falling on the
same `1/sqrt(n)` slope. Variance reduction cannot change the slope, only the constant
in front, and moving the line down is much cheaper than moving it right.

## The finance

A European option is worth its expected payoff under the risk neutral measure,
discounted at the risk free rate:

```
price = e^(-r*T) * E[payoff(S_T)]
```

The closed form evaluates that expectation with calculus, the tree by enumerating a
lattice, and this project by drawing from the distribution and averaging. For a
vanilla call the first two are faster and exact, which is exactly why this project
prices one anyway: it is the only way to prove the simulation is right before pointing
it at a payoff that has no closed form.

The stock follows `dS = mu * S * dt + sigma * S * dW`. Applying Ito's lemma to `ln(S)`
gives a process with constant coefficients,

```
d(ln S) = (mu - sigma^2 / 2) * dt + sigma * dW
```

which integrates exactly:

```
S_T = S0 * exp((r - q - sigma^2/2) * T + sigma * sqrt(T) * Z),   Z ~ N(0, 1)
```

The `-sigma^2/2` is the whole content of Ito's lemma here. Ordinary calculus would
give `d(ln S) = dS/S` and drop it, but `dW^2` does not vanish the way `dt^2` does: it
equals `dt`, so the second order term survives. Leave it out and `E[S_T]` comes out too
large by `exp(sigma^2 T / 2)`, 2% at these parameters. Small enough to miss in one
price, large enough to be wrong everywhere. There is a test that pins it down.

`mu` is replaced by `r - q` for the same reason `p` replaces the real probability in
the tree: the option is hedged with the stock, so nobody's view of the expected return
survives into the price.

Because the solution is exact, drawing `S_T` in one step carries no discretisation
error. A time grid is only needed when the payoff looks at the path in between.

## Why every price carries a standard error

A Monte Carlo price without one is not a price, it is a number. The estimator is
random, so it is reported with the width of its sampling distribution,
`s / sqrt(n)` over the discounted payoffs. The square root is the weakness: halving
the error costs four times the paths, so the interesting work is in shrinking `s`.

**Antithetic variates.** Draw `n/2` shocks and use each twice, as `Z` and `-Z`. Both
halves are still standard normal so the estimator stays unbiased, but the paired
prices are negatively correlated and their average has lower variance. The twins are
not independent, so the standard error is taken across the `n/2` pair averages, which
are. Worth about 1.4 times here.

**Control variates.** Simulate a second quantity on the same draws whose true mean is
known, and subtract off its sampling error. Here it is `S_T` itself, with
`E[S_T] = S0 * exp((r-q)T)`:

```
X* = X - beta * (C - E[C]),    beta = Cov(X, C) / Var(C)
```

`X*` has the same mean as `X` for any beta, so this is not a fudge. It works for a
call because payoff and stock move together. Worth about 2.6 times here, which is
near seven times the paths.

## What Monte Carlo buys you

**Asian**, paying on the average price rather than the endpoint. Cheaper than the
vanilla, because the average of a path is less volatile than its end point. No closed
form, because a sum of lognormals is not lognormal.

**Barrier**, knocked in or out when the path touches a level. An up and out call can
fall in value when volatility rises: more upside, but a better chance of being knocked
out before collecting it. Monitoring is discrete, as in a real contract, and prices
above the continuous value because a path can cross and come back between two dates.

**Lookback**, whose strike is set to the best price seen. The payoff is never negative,
so it is the most expensive of the four.

## What is implemented

| Function | What it does |
|---|---|
| `gbm.terminal_prices(...)` | `S_T` in one exact step, optionally antithetic |
| `gbm.paths(...)` | Full paths on a grid, exact over each step |
| `monte_carlo.european(...)` | Vanilla by simulation, antithetic pairing handled in the error |
| `monte_carlo.european_control_variate(...)` | The same, using the stock as a control |
| `monte_carlo.asian(...)` | Arithmetic average price option |
| `monte_carlo.barrier(...)` | Discretely monitored knock in or knock out, up or down |
| `monte_carlo.lookback(...)` | Floating strike lookback |
| `monte_carlo.Estimate` | A price, its standard error and its 95% interval |
| `black_scholes.call_price(...)` | Closed form, only as the reference the simulation is checked against |

## Validation

A simulation cannot be tested against a fixed number, since changing the seed moves
every price. What is asserted is that the estimator lands inside its own error bars of
something known independently, and that the relationships between contracts hold
whatever the draws were. Every test fixes its seed.

| Check | Expected | Got |
|---|---|---|
| European call, 500,000 paths | Black-Scholes `10.450584` | `10.4591 +/- 0.0408` |
| European put, 500,000 paths | Black-Scholes `5.573526` | `5.5526 +/- 0.0239` |
| Put call parity on the same draws | `S0 - K e^(-rT) = 4.877058` | `4.906504`, 1.03 standard errors |
| Mean of `S_T` | `S0 e^(rT)`, the check on `-sigma^2/2` | inside 4 standard errors |
| Error scaling, 25,000 against 400,000 paths | ratio of `4.00` | `3.99` |
| Antithetic against plain, same path count | tighter | `1.42x` |
| Control variate against plain, same path count | tighter | `2.61x` |
| Knock in plus knock out, barrier at 130 | the vanilla, `10.4506` | `3.5728 + 6.8163 = 10.3891` |
| Knock out with the barrier out of reach | the vanilla, `10.4506` | `10.4222 +/- 0.0646` |
| Asian call | below the vanilla | `5.7696` against `10.4506` |
| Lookback call | above the vanilla | `16.5932` against `10.4506` |
| Knock out, 12 against 250 monitoring dates | cheaper with more dates | `1.8472` then `1.3269` |

In and out parity is the check I would point at. Holding both a knock in and a knock
out covers every path exactly once, so together they have to be the vanilla. Any
mistake in the monitoring logic breaks it immediately. The 0.06 gap is sampling noise
of the size the error bars predict.

## Usage

```bash
python -m pytest
python plot_convergence.py     # writes convergence.png
```

```python
import numpy as np
from monte_carlo import european, asian

rng = np.random.default_rng(42)      # pass a seed and the run reproduces

print(european(100, 100, 1, 0.05, 0.2, "call", n_paths=200_000, rng=rng))
# 10.4634 +/- 0.0649 (95% CI [10.3985, 10.5283], n=200,000)

print(asian(100, 100, 1, 0.05, 0.2, "call", n_paths=200_000, rng=rng))
# 5.7814 +/- 0.0350 (95% CI [5.7464, 5.8164], n=200,000)
```

Leave `rng` out and every call draws fresh. Two runs of a simulation should not agree
to the last digit.

## Next

- A geometric Asian control variate for the arithmetic Asian. The geometric version
  has a closed form and the two are highly correlated.
- Sobol or another low discrepancy sequence, which moves convergence from `1/sqrt(n)`
  toward `1/n`.
- Longstaff Schwartz for American options, so the simulation can price the one
  contract the tree currently handles better.
- Greeks by pathwise differentiation rather than bumping and re-running.
