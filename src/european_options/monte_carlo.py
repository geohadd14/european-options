"""Monte Carlo option pricing: discount the average simulated payoff.

    price = e^(-r*T) * E[payoff(S_T)]

Slower and noisier than a closed form or a tree on a European call, but it does
not care what the payoff looks at, which is the reason to use it at all.

Every price comes back with a standard error, s / sqrt(n) over the discounted
payoffs. The sqrt is the weakness: halving the error costs four times the
paths, so variance reduction buys accuracy that brute force cannot - antithetic
sampling in gbm.py, control variate below.
"""

import numpy as np

from european_options.gbm import paths, terminal_prices


class Estimate:
    """A Monte Carlo price with its standard error attached."""

    def __init__(self, price, standard_error, n_paths):
        self.price = float(price)
        self.standard_error = float(standard_error)
        self.n_paths = int(n_paths)

    @property
    def confidence_interval(self):
        """95% interval, 1.96 being the normal quantile."""
        half = 1.96 * self.standard_error
        return (self.price - half, self.price + half)

    def __repr__(self):
        lo, hi = self.confidence_interval
        return (f"{self.price:.4f} +/- {1.96 * self.standard_error:.4f} "
                f"(95% CI [{lo:.4f}, {hi:.4f}], n={self.n_paths:,})")


def _payoff(S, K, kind):
    if kind == "call":
        return np.maximum(S - K, 0.0)
    if kind == "put":
        return np.maximum(K - S, 0.0)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def _estimate(discounted, n_paths):
    """Mean and standard error of a sample of discounted payoffs.

    ddof=1 because the sample mean has already used one degree of freedom.
    """
    return Estimate(discounted.mean(), discounted.std(ddof=1) / np.sqrt(n_paths),
                    n_paths)


# --- European ---------------------------------------------------------------

def european(S0, K, T, r, sigma, kind="call", n_paths=100_000, q=0.0,
             rng=None, antithetic=False):
    """European option by direct simulation of S_T.

    kind is "call" or "put", T years to expiry, sigma annualised vol as a
    decimal, q a continuous dividend yield, n_paths the number of simulated
    paths. Priced here because the closed form exists to check it against.
    """
    S_T = terminal_prices(S0, T, r, sigma, n_paths, q=q, rng=rng,
                          antithetic=antithetic)
    discounted = np.exp(-r * T) * _payoff(S_T, K, kind)

    if not antithetic:
        return _estimate(discounted, n_paths)

    # The twins are not independent, so the standard error is taken over the
    # n/2 pair averages, which are.
    half = n_paths // 2
    pairs = 0.5 * (discounted[:half] + discounted[half:])
    return Estimate(pairs.mean(), pairs.std(ddof=1) / np.sqrt(half), n_paths)


def european_control_variate(S0, K, T, r, sigma, kind="call", n_paths=100_000,
                             q=0.0, rng=None):
    """European option using S_T itself as the control variate.

    With X the discounted payoff and C = S_T the control,

        E[C] = S0 * e^((r - q) * T)
        X* = X - beta * (C - E[C]),  beta = Cov(X, C) / Var(C)

    X* has the same mean as X for any beta, so the estimator stays unbiased;
    taking beta from the same sample adds a bias of order 1/n. Works well on a
    call because the payoff and the stock move together.
    """
    rng = np.random.default_rng() if rng is None else rng
    S_T = terminal_prices(S0, T, r, sigma, n_paths, q=q, rng=rng)
    X = np.exp(-r * T) * _payoff(S_T, K, kind)

    C = S_T
    expected_C = S0 * np.exp((r - q) * T)
    beta = np.cov(X, C, ddof=1)[0, 1] / C.var(ddof=1)

    adjusted = X - beta * (C - expected_C)
    return _estimate(adjusted, n_paths)


# --- path dependent ---------------------------------------------------------

def asian(S0, K, T, r, sigma, kind="call", n_paths=100_000, n_steps=252, q=0.0,
          rng=None, antithetic=False):
    """Arithmetic average price Asian option.

    Payoff uses the average of the monitored prices instead of S_T, n_steps
    being the number of monitoring dates. Cheaper than the vanilla, since the
    average of a path is less volatile than its endpoint. No closed form: a sum
    of lognormals is not lognormal.

    The average excludes the first column, which is S0 rather than a monitoring
    point.
    """
    S = paths(S0, T, r, sigma, n_paths, n_steps, q=q, rng=rng,
              antithetic=antithetic)
    average = S[:, 1:].mean(axis=1)
    discounted = np.exp(-r * T) * _payoff(average, K, kind)
    return _estimate(discounted, n_paths)


def barrier(S0, K, T, r, sigma, barrier_level, kind="call", direction="up",
            knock="out", n_paths=100_000, n_steps=252, q=0.0, rng=None,
            antithetic=False):
    """Discretely monitored knock-in or knock-out barrier option.

    barrier_level is the trigger, direction "up" or "down", knock "in" or
    "out", n_steps the number of monitoring dates.

    An up-and-out call dies the moment the path touches the barrier, so it can
    lose value when vol rises: more upside, but more chance of being knocked
    out first. Monitoring once per step prices above the continuously monitored
    value, because a path can cross and come back between two dates. Raising
    n_steps walks the price down toward the continuous limit, and that gap
    belongs to the contract, not to the simulation.
    """
    if knock not in ("in", "out"):
        raise ValueError("knock must be 'in' or 'out'")
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")

    S = paths(S0, T, r, sigma, n_paths, n_steps, q=q, rng=rng,
              antithetic=antithetic)
    monitored = S[:, 1:]
    if direction == "up":
        touched = (monitored >= barrier_level).any(axis=1)
    else:
        touched = (monitored <= barrier_level).any(axis=1)

    alive = touched if knock == "in" else ~touched
    discounted = np.exp(-r * T) * _payoff(S[:, -1], K, kind) * alive
    return _estimate(discounted, n_paths)


def lookback(S0, T, r, sigma, kind="call", n_paths=100_000, n_steps=252, q=0.0,
             rng=None, antithetic=False):
    """Floating strike lookback: the strike is the best price seen.

    Call pays S_T - min(S), put pays max(S) - S_T, so the payoff is never
    negative and this is the most expensive of the four priced here. Discrete
    monitoring misses the true extreme, so a coarse grid prices it too low.
    """
    S = paths(S0, T, r, sigma, n_paths, n_steps, q=q, rng=rng,
              antithetic=antithetic)
    if kind == "call":
        payoff = S[:, -1] - S.min(axis=1)
    elif kind == "put":
        payoff = S.max(axis=1) - S[:, -1]
    else:
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    return _estimate(np.exp(-r * T) * payoff, n_paths)
