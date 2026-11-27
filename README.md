# option-pricing

Option pricers written from scratch in Python: European options by closed form and
by simulation, American options by least squares Monte Carlo. Every price is checked
against an independent method.

![Longstaff-Schwartz price against path count, and the exercise boundary](03_longstaff_schwartz/lsm.png)

## What this is

I am a quantitative finance student at ECE Paris. I built these while learning
derivatives pricing, because reading the formulas was not enough: I wanted to type
the risk neutral argument myself and see the numbers come out.

| Folder | What it does |
|---|---|
| [`01_black_scholes`](01_black_scholes/) | Closed form prices and the five Greeks, each checked against a bumped price. Has an [interactive page](https://geohadd14.github.io/option-pricing/) |
| [`02_monte_carlo`](02_monte_carlo/) | Geometric Brownian motion simulation for European, Asian, barrier and lookback options, with variance reduction and an error bar on every price |
| [`03_longstaff_schwartz`](03_longstaff_schwartz/) | American options by Longstaff-Schwartz, with an in-sample and an out-of-sample estimate, checked on the 20 put cases of the original paper |

## How it is checked

No stored outputs. Every test is a property the model has to satisfy:

- every Greek against a finite difference of the price
- the simulated European price within its error bar of Black-Scholes
- a knock in plus a knock out summing to the vanilla, on the same simulated paths
- the Monte Carlo error falling as 1/sqrt(n)
- the American put within a standard error of a lattice that exercises on the same dates
- an American call equal to the European one without dividends, and worth more with them

Nothing here imports QuantLib or reaches the network.

## Running it

```bash
git clone https://github.com/geohadd14/option-pricing.git
cd option-pricing
pip install -r requirements.txt
python -m pytest
```

Each folder has its own README with the maths and a plot script.

## Reading behind it

Hull, Options, Futures and Other Derivatives, for the pricing. Bennett, Trading
Volatility, for what the numbers mean on a desk. Longstaff and Schwartz (2001) for
the American pricer. My stochastic calculus and Monte Carlo pricing courses at ECE.
