# quant-projects

Three ways to price an option, written from scratch in Python, that have to agree
with each other.

![Binomial tree price converging to the Black-Scholes value](02_binomial_tree/convergence.png)

## What this is

I am a quantitative finance student at ECE Paris. I built these while learning
derivatives pricing, because reading the formulas was not enough: I wanted to type
the risk neutral argument myself and see the numbers come out.

| Folder | What it does |
|---|---|
| [`01_black_scholes`](01_black_scholes/) | Closed form prices and the five Greeks, each checked against a bumped price. Has an [interactive page](https://geohadd14.github.io/quant-projects/) |
| [`02_binomial_tree`](02_binomial_tree/) | Cox Ross Rubinstein tree for European and American options, with the early exercise boundary |
| [`03_monte_carlo`](03_monte_carlo/) | Geometric Brownian motion simulation for European, Asian, barrier and lookback options, with variance reduction and an error bar on every price |

The same European call is priced three times, by calculus, by a lattice and by
simulation. The three share no code and land on the same number. That was the test I
cared about most: a pricer that only agrees with itself is not checked.

## How it is checked

No stored outputs. Every test is a property the model has to satisfy:

- put call parity, to ten decimal places on the tree
- the tree walking into the closed form value as the step count grows, at the O(1/N) rate it should
- an American put strictly above a European one, an American call equal to it without dividends
- every Greek against a finite difference of the price
- a knock in plus a knock out summing to the vanilla, on the same simulated paths
- the Monte Carlo error falling as 1/sqrt(n)

Nothing here imports QuantLib or reaches the network.

## Running it

```bash
git clone https://github.com/geohadd14/quant-projects.git
cd quant-projects
pip install -r requirements.txt
python -m pytest
```

Each folder has its own README with the maths and a plot script.

## Reading behind it

Hull, Options, Futures and Other Derivatives, for the pricing. Bennett, Trading
Volatility, for what the numbers mean on a desk. My stochastic calculus course at ECE
for the Ito step in the Monte Carlo project.
