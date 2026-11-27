# American options by simulation

An American put priced by Monte Carlo, with the exercise decision learned by
regression (Longstaff-Schwartz, 2001).

![The backward pass, one exercise date per frame](lsm_backward.gif)

> [!IMPORTANT]
> On all 20 put cases of the original paper, the price lands within about one
> standard error of a binomial tree that exercises on the same dates. Largest
> out-of-sample gap: 0.012, against a standard error of 0.023.
> `python validate.py` rebuilds the table below.

## The problem

A European option is easy to simulate: draw where the stock ends, average the
discounted payoff. An American option can be exercised on any date, so on every
date the holder compares two numbers:

- **exercise now**, which pays K - S today
- **wait**, which is worth the expected discounted value of the option tomorrow

The second one is the hard part. A simulated path only knows its own future, not
the average over all futures that start from the same spot.

## The idea

Use the other paths. On a given date, take every path that is in the money and
plot what holding on actually paid against today's spot. That cloud is noisy,
but a least squares curve through it is an estimate of the value of waiting.
Wherever exercising pays more than the curve, exercise.

That is the animation above. Each frame is one date:

| In the frame | What it is |
|---|---|
| green dots | what holding on paid on each in-the-money path, discounted to that date |
| dark curve | the regression through the dots: the value of waiting |
| orange line | what exercising pays now, K - S |
| red zone | where the orange line is above the curve: exercise |

Walking back from expiry, the red line moves down. Far from expiry there is more
time for the stock to fall further, so it takes a deeper price before giving up
the option to wait is worth it.

```mermaid
flowchart LR
    A[Simulate 100,000 paths] --> B[At expiry, cash flow = payoff]
    B --> C[Step back one date]
    C --> D[Regress discounted cash flows on spot, in-the-money paths only]
    D --> E{Exercise value above the fit?}
    E -- yes --> F[Cash flow = exercise now]
    E -- no --> G[Keep the later cash flow]
    F --> H{Back at the first date?}
    G --> H
    H -- no --> C
    H -- yes --> I[Price = mean discounted cash flow]
    classDef sim fill:#2a9d8f,color:#fff,stroke:#264653
    classDef fit fill:#264653,color:#fff,stroke:#264653
    classDef out fill:#e76f51,color:#fff,stroke:#264653
    class A,B sim
    class C,D,E,F,G,H fit
    class I out
```

## Two prices, and why both

![LSM price against path count, and the exercise boundary](lsm.png)

- **In-sample.** The same paths fit the curves and get priced. The rule has seen
  the paths it is graded on, which flatters it a little.
- **Out-of-sample.** The curves are frozen and run on 100,000 fresh paths: each
  path stops at the first date where exercising beats the fit. No rule beats the
  optimal one, so this price is a lower bound on average.

Both land on the tree, and on each other, within their error bars. That says the
cubic is not overfitting at this path count. The gap to the European price, 0.63
on this put, is what the right to exercise early is worth.

## What was checked

| Check | Result |
|---|---|
| 20 put cases of the paper against a tree on the same dates | all within about one standard error |
| The paper's 8 path worked example | 0.1144, same exercise dates path by path |
| Call, no dividend: should never be exercised early | 0.35% of paths exercised, price 4.394 against Black-Scholes 4.396 |
| Call, 10% dividend yield: early exercise has value | 2.470 against a European 2.262 |
| European payoff on the same paths | within its error bar of Black-Scholes |
| Out-of-sample across 10 seeds | does not average above the tree, as a lower bound should not |
| Laguerre basis instead of powers | same price within 0.03 |
| 16 times the paths | standard error divided by 4 |

<details>
<summary><b>The 20 cases in full</b></summary>

K = 40, r = 6%, 50 exercise dates per year, 100,000 paths, cubic in S / K.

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

The LSM target is the Bermudan tree, since both exercise on the same 50 dates a
year. The American tree is 0.003 to 0.009 higher: that is the value of exercising
between dates, not an error in the simulation.

</details>

> [!NOTE]
> Why simulate at all when a tree prices this put in a fraction of a second? Because a tree
> grows with every risk factor. A basket of five stocks needs a five dimensional
> tree; a simulation just draws five numbers per step. Pricing the one-asset case
> against the tree is how the method gets checked before it goes where the tree
> cannot.

## Run it

```bash
python -m pytest 03_longstaff_schwartz -q      # the checks above
cd 03_longstaff_schwartz
python validate.py                             # the 20 case table
python plot_lsm.py                             # lsm.png
python animate_lsm.py                          # lsm_backward.gif
```

```python
from lsm import price_american

res = price_american(S0=36, K=40, T=1, r=0.06, sigma=0.2, kind="put")
res.out_of_sample.price                    # about 4.47
res.out_of_sample.confidence_interval()    # 95% interval
res.european.price                         # same paths, exercised only at expiry
```

<details>
<summary><b>The maths, step by step</b></summary>

The stock follows geometric Brownian motion under the risk neutral measure,
simulated exactly between dates:

```
S(t + dt) = S(t) * exp((r - q - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z),   Z ~ N(0, 1)
```

With M exercise dates t_k = k * T / M, the backward pass is:

```
cash flow at T          = payoff(S_T)
for k = M-1 down to 1:
    cash flow          <- cash flow * e^(-r * dt)            now valued at t_k
    on in-the-money paths, fit  cash flow ~ b0 + b1 x + b2 x^2 + b3 x^3,   x = S(t_k) / K
    continuation(S)     = b0 + b1 x + b2 x^2 + b3 x^3
    if payoff(S(t_k)) > continuation(S(t_k)):  cash flow <- payoff(S(t_k))
price                   = mean(cash flow * e^(-r * dt))
```

Three choices that matter:

- **Regress on in-the-money paths only.** They are the only ones with a decision
  to make, and the fit should be accurate where the decision is.
- **Regress the realised cash flow, not the previous fit.** Errors in one date's
  curve then do not pile up into the next.
- **Work in S / K.** At S = 40, S^3 is 64,000; x^3 stays near 1 and the least
  squares stay well conditioned.

The basis can also be the weighted Laguerre polynomials of the paper,
exp(-x/2) * L_n(x). Same prices here, within 0.03.

</details>

## Files

| File | What it does |
|---|---|
| `lsm.py` | path simulation, the backward fit, the forward pass, the exercise boundary |
| `tree.py` | CRR tree with an optional Bermudan exercise grid, the reference |
| `black_scholes.py` | European closed form |
| `test_lsm.py` | the checks above |
| `validate.py`, `plot_lsm.py`, `animate_lsm.py` | the table, the figure and the animation |

Longstaff, F. and Schwartz, E. (2001), Valuing American Options by Simulation: A
Simple Least-Squares Approach, Review of Financial Studies 14(1).
