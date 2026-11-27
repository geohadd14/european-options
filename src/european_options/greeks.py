"""Black-Scholes Greeks: how the option price moves when the world moves.

Each one is a partial derivative of the same closed form, so they are written
out here rather than approximated, and the tests bump the price function to
check the algebra.

Units, because most of the confusion with Greeks is units:
- delta  per 1.00 of stock price
- gamma  per 1.00 of stock price, applied to delta
- vega   per 1.00 of volatility, so divide by 100 for a one point move in vol
- theta  per year, so divide by 365 for one calendar day of decay
- rho    per 1.00 of the rate, so divide by 100 for a one point move

Arguments are the same as everywhere else here: S0 spot, K strike, T years to
expiry, r continuously compounded rate, sigma annualised vol as a decimal,
kind "call" or "put", q continuous dividend yield.
"""

import math

from european_options.black_scholes import d1_d2, norm_cdf, price


def norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def delta(S0, K, T, r, sigma, kind="call", q=0.0):
    """Sensitivity of the price to the stock, and the hedge ratio.

    Short one call and hold delta shares and the position is immune to a small
    move in S. It is also, loosely, the risk-neutral probability of finishing
    in the money, which is why it drifts toward 1 deep in the money and 0 deep
    out of it.

        call: e^(-qT) * N(d1)
        put:  -e^(-qT) * N(-d1)

    The dividend factor is there because holding the option earns no dividends,
    so hedging it needs slightly fewer than N(d1) shares.
    """
    d1, _ = d1_d2(S0, K, T, r, sigma, q)
    carry = math.exp(-q * T)
    if kind == "call":
        return carry * norm_cdf(d1)
    if kind == "put":
        return -carry * norm_cdf(-d1)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def gamma(S0, K, T, r, sigma, q=0.0):
    """How fast delta itself moves. Always positive for a long option.

        gamma = e^(-qT) * n(d1) / (S0 * sigma * sqrt(T))

    No kind argument, because a call and a put on the same strike have the same
    gamma. Their deltas differ by a constant, e^(-qT), and differentiating a
    constant gives zero.

    Highest near the strike close to expiry, which is where a hedge needs the
    most rebalancing and where being short options hurts most.
    """
    d1, _ = d1_d2(S0, K, T, r, sigma, q)
    return math.exp(-q * T) * norm_pdf(d1) / (S0 * sigma * math.sqrt(T))


def vega(S0, K, T, r, sigma, q=0.0):
    """Sensitivity to volatility, per 1.00 of sigma. Divide by 100 for a vol point.

        vega = S0 * e^(-qT) * n(d1) * sqrt(T)

    Same for a call and a put, and for the same reason as gamma: put-call parity
    has no sigma in it, so differentiating it leaves nothing behind.

    Always positive, since more volatility can only help a position whose
    downside is already capped at zero.
    """
    d1, _ = d1_d2(S0, K, T, r, sigma, q)
    return S0 * math.exp(-q * T) * norm_pdf(d1) * math.sqrt(T)


def theta(S0, K, T, r, sigma, kind="call", q=0.0):
    """Decay per year as expiry approaches. Divide by 365 for one calendar day.

        common term = -S0 * n(d1) * sigma * e^(-qT) / (2 * sqrt(T))
        call: common - r*K*e^(-rT)*N(d2)  + q*S0*e^(-qT)*N(d1)
        put:  common + r*K*e^(-rT)*N(-d2) - q*S0*e^(-qT)*N(-d1)

    Sign convention: theta is the derivative with respect to calendar time, not
    with respect to T. Time passing means T shrinking, so theta = -dV/dT.

    Usually negative, since time left is what an option is paying for. A deep in
    the money European put is the exception: exercise is worth K, and waiting to
    collect K costs interest, so waiting less is worth something.
    """
    d1, d2 = d1_d2(S0, K, T, r, sigma, q)
    decay = -S0 * norm_pdf(d1) * sigma * math.exp(-q * T) / (2.0 * math.sqrt(T))
    if kind == "call":
        return (decay
                - r * K * math.exp(-r * T) * norm_cdf(d2)
                + q * S0 * math.exp(-q * T) * norm_cdf(d1))
    if kind == "put":
        return (decay
                + r * K * math.exp(-r * T) * norm_cdf(-d2)
                - q * S0 * math.exp(-q * T) * norm_cdf(-d1))
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def rho(S0, K, T, r, sigma, kind="call", q=0.0):
    """Sensitivity to the interest rate, per 1.00 of r. Divide by 100 for a point.

        call:  K * T * e^(-rT) * N(d2)
        put:  -K * T * e^(-rT) * N(-d2)

    Positive for a call and negative for a put, because a call defers paying K
    and a higher rate makes that deferral worth more, while a put defers
    receiving it. The smallest of the Greeks for a short dated equity option,
    and the one that matters most for long dated rates business.
    """
    d1, d2 = d1_d2(S0, K, T, r, sigma, q)
    if kind == "call":
        return K * T * math.exp(-r * T) * norm_cdf(d2)
    if kind == "put":
        return -K * T * math.exp(-r * T) * norm_cdf(-d2)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def all_greeks(S0, K, T, r, sigma, kind="call", q=0.0):
    """Price and all five Greeks in one dict, for feeding a table or a plot."""
    return {
        "price": price(S0, K, T, r, sigma, kind, q),
        "delta": delta(S0, K, T, r, sigma, kind, q),
        "gamma": gamma(S0, K, T, r, sigma, q),
        "vega": vega(S0, K, T, r, sigma, q),
        "theta": theta(S0, K, T, r, sigma, kind, q),
        "rho": rho(S0, K, T, r, sigma, kind, q),
    }
