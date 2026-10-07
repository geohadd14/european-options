# Binomial option pricer

European and American options priced on a Cox Ross Rubinstein tree, written from the
risk neutral argument. NumPy only.

![Tree price converging to the Black-Scholes value](convergence.png)

The tree walks into the Black-Scholes value as the step count grows. The zigzag is
real: with the spot sitting exactly on the strike, the terminal nodes straddle K
differently for odd and even N, so the price alternates above and below the limit
while the amplitude decays.

## The finance

Price a one step option by building a portfolio that cannot surprise you. Short one
call and buy delta shares, with delta chosen so the portfolio is worth the same whether
the stock goes up or down. Its value at the end is then known today, so it has to earn
exactly the risk free rate. Discount that value back at r, take off the shares, and
what is left is the price of the call.

Rearranging that argument gives the recursion the code actually runs:

```
c = e^(-r*dt) * (p*Cu + (1-p)*Cd)     with  p = (e^((r-q)*dt) - d) / (u - d)
```

p is not the real probability of an up move. It is the number that makes the stock
grow at the risk free rate in expectation: solve `p*u + (1-p)*d = e^((r-q)*dt)` and
you get the formula above. The real world drift never appears, which is why two
traders who disagree about where the stock is going still agree on this price. The
hedge removes the thing they disagree about.

u and d come from matching variance. CRR sets `u = exp(sigma*sqrt(dt))` so the log
returns on the tree have the same variance over one step as the continuous model, and
`d = 1/u` keeps the grid of log prices centred on `log(S0)`.

American exercise adds one right: stop at any node instead of waiting. The whole
change to the algorithm is

```
value = max(continuation, intrinsic)
```

at every node. It is one comparison because backward induction already computes the
continuation value everywhere. That is why a tree prices an American option and the
closed form cannot.

For a call on a stock with no dividends the comparison never fires. The European call
already satisfies `c >= S0 - K*e^(-rT)`, which sits strictly above the intrinsic value
`S0 - K`, so the option is always worth more alive than exercised. Puts are the mirror
image: exercising hands you K now and you earn interest on it, so early exercise can
pay. Dividends flip the call back, which is why q is a parameter.

## The implementation

The tree recombines: up then down and down then up both land on `S0*u*d`, so there are
N+1 nodes at expiry instead of 2^N. One backward step is a single line over a whole
level:

```
v = disc * (p * v[1:] + (1 - p) * v[:-1])
```

`v[1:]` lines up as the up child of each node one level down, `v[:-1]` as the down
child, and the result is one element shorter, which is the next level in. The American
version is the same line followed by `np.maximum` against the intrinsic value.

Inputs that imply an arbitrage raise instead of returning a price. p has to land
strictly inside (0, 1); if it does not, the riskless growth factor sits outside the
range the stock can reach in one step, and one side of the trade is free money. A
wrong price that does not announce itself is harder to catch than a crash.

## The early exercise boundary

![Early exercise boundary of an American put, and the premium it is worth](exercise_boundary.png)

`american_price` decides at every node whether to exercise and then forgets which side
won. `exercise_boundary` records the decision, which turns the usual single critical
price into a curve through the life of the option.

Left panel: below the curve you exercise, above it you hold. It rises to meet K at
expiry, because the nearer to expiry the less time value there is to give up. The
grey sawtooth is the grid, not a bug: with `d = 1/u` consecutive levels sit on grids
offset by half a log step, so the boundary flips between them. Sampling every other
level holds the grid fixed and the staircase comes out monotone. The tests assert
both: monotone within a parity class, not monotone on the raw array.

Right panel: the same thing in money. `P - p`, the American put minus its European
twin, pinned to intrinsic deep in the money and zero where the exercise region is out
of reach.

## What is implemented

| Function | What it does |
|---|---|
| `crr_parameters(sigma, dt)` | `u = exp(sigma sqrt(dt))` and `d = 1/u` |
| `risk_neutral_prob(r, q, dt, u, d)` | `p`, raising if it falls outside `(0, 1)` |
| `terminal_prices(S0, u, d, N)` | The `N+1` prices at expiry, lowest first |
| `european_price(...)` | Backward induction, one vectorised line per level |
| `american_price(...)` | The same, plus `max(continuation, intrinsic)` at every node |
| `exercise_boundary(...)` | The critical stock price at every level, or `nan` where exercise never wins |
| `early_exercise_premium(...)` | `P - p` |
| `black_scholes.call_price(...)` | Closed form, only as the reference the tree converges to |

## Validation

Every check is a property the model has to satisfy, not a stored number. Reproduce
with `python -m pytest` and `python plot_convergence.py`.

| Check | Expected | Got |
|---|---|---|
| Put call parity, `K = 95`, `N = 2000` | `c - p = S0 - K exp(-rT)` | `9.6332046724` against `9.6332046724` |
| One step call by hand, `u = 1.25`, `d = 0.8`, `r = 0` | `(4/9) x 25 = 11.1111` | matches |
| Convergence, `N = 200` | Black-Scholes `10.450584` | `10.440591`, error `1.0e-02` |
| Convergence, `N = 5000` | Black-Scholes `10.450584` | `10.450184`, error `4.0e-04` |
| American call, `q = 0` | Equal to the European call | equal to `1e-8` |
| American put, `S0 = 90`, `K = 100` | Strictly above the European put | `11.4928` against `10.2143` |
| Deep in the money American put, `S0 = 1` | Worth its intrinsic `K - S = 99` | `99.000000` |
| Arbitrage inputs | `ValueError`, not a price | raises |
| Four step boundary, `S0 = K = 40`, checked by hand | `nan, nan, 29.633, 34.428, 40` | matches |
| Boundary of a non dividend call | `nan` at every level before expiry | all `nan` |
| Early exercise premium, put at `S0 = 40` | Strictly positive | `0.2084` |

The error roughly halves each time N doubles, the `O(1/N)` rate CRR is supposed to
give. Put call parity holding to ten decimal places is the check I would point at: it
is not something you can fit, it either holds or the tree is wrong.

## Usage

```bash
python -m pytest
python plot_convergence.py          # writes convergence.png
python plot_exercise_boundary.py    # writes exercise_boundary.png
```

## Next

- Discrete cash dividends instead of a continuous yield, which is what single stocks
  actually pay.
- A trinomial tree, and its convergence against this one for the same work.
- Implied volatility for American options by inverting the tree, since there is no
  closed form to invert.
