"""Black-Scholes closed form, kept here as the reference the simulation is
checked against. Same formula as in 01_black_scholes, kept here so the folder
runs on its own.

The formula and the simulation share no arithmetic, so agreement between them
is a real check. Normal CDF via math.erf, to stay on numpy plus matplotlib.
"""

import math


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def d1_d2(S0, K, T, r, sigma, q=0.0):
    """The two terms the pricing formula is built from.

    d1 = [ln(S0/K) + (r - q + sigma^2 / 2) * T] / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    """
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive")
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S0 / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def call_price(S0, K, T, r, sigma, q=0.0):
    """European call.

    S0 spot, K strike, T years to expiry, r continuously compounded rate,
    sigma annualised vol as a decimal, q continuous dividend yield.
    """
    d1, d2 = d1_d2(S0, K, T, r, sigma, q)
    return S0 * math.exp(-q * T) * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)


def put_price(S0, K, T, r, sigma, q=0.0):
    """European put. Same arguments as call_price."""
    d1, d2 = d1_d2(S0, K, T, r, sigma, q)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S0 * math.exp(-q * T) * norm_cdf(-d1)
