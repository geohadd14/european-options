"""Geometric Brownian motion, simulated under the risk-neutral measure.

    dS = mu * S * dt + sigma * S * dW
    S_T = S0 * exp((mu - sigma^2 / 2) * T + sigma * sqrt(T) * Z),  Z ~ N(0, 1)

Log price rather than price is what gets simulated, since the log has constant
coefficients. For pricing, mu is r - q.

The solution is exact, so a one step draw of S_T carries no discretisation
error. A time grid is only needed when the payoff looks at the path in between.

Same names as everywhere else: S0, K, T, r, sigma, q.
"""

import numpy as np


def _normals(rng, size, antithetic):
    """Draw standard normals, in mirrored Z / -Z pairs when antithetic is set.

    Both halves are N(0, 1) so the estimator stays unbiased, but the prices the
    twins produce are negatively correlated and their average has less variance
    than two independent draws.
    """
    n_paths, n_steps = size
    if not antithetic:
        return rng.standard_normal(size)
    if n_paths % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    half = rng.standard_normal((n_paths // 2, n_steps))
    return np.concatenate([half, -half], axis=0)


def terminal_prices(S0, T, r, sigma, n_paths, q=0.0, rng=None, antithetic=False):
    """S_T for n_paths draws, in one step. Exact, no time grid needed.

    T is years to expiry, sigma annualised vol as a decimal, q a continuous
    dividend yield, n_paths the number of simulated paths.
    """
    if T <= 0 or sigma <= 0 or S0 <= 0:
        raise ValueError("S0, T and sigma must be positive")
    rng = np.random.default_rng() if rng is None else rng
    Z = _normals(rng, (n_paths, 1), antithetic)[:, 0]
    drift = (r - q - 0.5 * sigma * sigma) * T
    return S0 * np.exp(drift + sigma * np.sqrt(T) * Z)


def paths(S0, T, r, sigma, n_paths, n_steps, q=0.0, rng=None, antithetic=False):
    """Full price paths on an equally spaced grid.

    Returns shape (n_paths, n_steps + 1), first column S0, so column j is the
    price at time j * T / n_steps.

    Each step uses the exact solution over dt, not an Euler step, which would
    add discretisation error on top of the sampling error and can go negative.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    if T <= 0 or sigma <= 0 or S0 <= 0:
        raise ValueError("S0, T and sigma must be positive")
    rng = np.random.default_rng() if rng is None else rng

    dt = T / n_steps
    Z = _normals(rng, (n_paths, n_steps), antithetic)
    drift = (r - q - 0.5 * sigma * sigma) * dt
    log_steps = drift + sigma * np.sqrt(dt) * Z

    out = np.empty((n_paths, n_steps + 1))
    out[:, 0] = S0
    # Cumulative sum in log space, then one exp, instead of forming and
    # multiplying the per-step factors.
    out[:, 1:] = S0 * np.exp(np.cumsum(log_steps, axis=1))
    return out
