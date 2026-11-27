# european-options

European options priced two ways, by the Black-Scholes formula and by Monte Carlo
simulation, written from scratch in Python. The two share no code and land on the
same number.

![Monte Carlo price converging to the Black-Scholes value](02_monte_carlo/convergence.png)

## Why I built this

I am a quantitative finance student at ECE Paris. Reading the formulas was not
enough: I wanted to type the risk neutral argument myself and see the numbers come
out. A pricer that only agrees with itself is not checked, so every price here is
tested against a second, independent method.

| Folder | What it does |
|---|---|
| [`01_black_scholes`](01_black_scholes/) | The closed form price and the five Greeks, each checked against a bumped price. Has an [interactive page](https://geohadd14.github.io/european-options/) |
| [`02_monte_carlo`](02_monte_carlo/) | Simulation of European, Asian, barrier and lookback options, with variance reduction and an error bar on every price |

American options, which can be exercised before expiry, are in a separate repo:
[american-options](https://github.com/geohadd14/american-options).

> [!IMPORTANT]
> The simulated call, 500,000 paths: 10.4591 +/- 0.0408 against Black-Scholes
> 10.4506. Every Greek matches a finite difference of the price to 1e-6.

## How it is checked

No stored outputs. Every test is a property the model has to satisfy:

- every Greek against a finite difference of the price
- the simulated European price within its error bar of Black-Scholes
- a knock in plus a knock out summing to the vanilla, on the same simulated paths
- the Monte Carlo error falling as 1/sqrt(n)

Nothing here imports QuantLib or reaches the network.

## Run it

```bash
git clone https://github.com/geohadd14/european-options.git
cd european-options
pip install -r requirements.txt
python -m pytest
```

Each folder has its own README with the maths and a plot script.
