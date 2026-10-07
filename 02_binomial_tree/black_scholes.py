"""Black-Scholes closed form, only as the reference the tree converges to.

The convergence plot needs a horizontal line to walk into, and the tree needs
a number derived a completely different way to be checked against. The Greeks
live in 01_black_scholes. Normal CDF via math.erf rather than scipy.
"""

import math


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def d1_d2(S0, K, T, r, sigma, q=0.0):
    """Return (d1, d2), the two arguments the formula is built from.

    d1 = [ln(S0/K) + (r - q + sigma^2 / 2) * T] / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    N(d2) is the risk-neutral probability the option finishes in the money.
    N(d1) is that probability reweighted by how much stock you end up holding,
    which is why it comes out as the call's delta.
    """
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive")
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S0 / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def call_price(S0, K, T, r, sigma, q=0.0):
    """European call price."""
    d1, d2 = d1_d2(S0, K, T, r, sigma, q)
    return S0 * math.exp(-q * T) * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)


def put_price(S0, K, T, r, sigma, q=0.0):
    """European put price. Same formula with the signs flipped."""
    d1, d2 = d1_d2(S0, K, T, r, sigma, q)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S0 * math.exp(-q * T) * norm_cdf(-d1)
