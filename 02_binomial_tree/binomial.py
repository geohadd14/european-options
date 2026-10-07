"""Binomial option pricer (Cox-Ross-Rubinstein).

Names used throughout:
- S0    : spot price today
- K     : strike
- T     : time to expiry in years
- r     : continuously compounded risk-free rate (0.05 = 5%)
- sigma : annualised volatility (0.2 = 20%)
- N     : number of steps in the tree
- q     : continuous dividend yield (0.0 = no dividends)
- kind  : "call" or "put"
"""

import numpy as np


# --- helpers -----------------------------------------------------------------
# Shared by both pricers so the European and American paths cannot drift apart.

def _payoff(S, K, kind):
    """Intrinsic value at stock price S. Works on a scalar or an array."""
    if kind == "call":
        return np.maximum(S - K, 0.0)
    if kind == "put":
        return np.maximum(K - S, 0.0)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def _tree_setup(T, r, sigma, N, q):
    """Return (u, d, p, discount_factor_for_one_step)."""
    if N < 1:
        raise ValueError("N must be at least 1")
    if T <= 0:
        raise ValueError("T must be positive")
    dt = T / N
    u, d = crr_parameters(sigma, dt)
    p = risk_neutral_prob(r, q, dt, u, d)
    return u, d, p, float(np.exp(-r * dt))


def crr_parameters(sigma, dt):
    """Return (u, d), the up and down multipliers for one step of length dt.

        u = exp(sigma * sqrt(dt))
        d = 1 / u

    Sized so the tree's log-returns have the same variance as the continuous
    model over a step. Taking d = 1/u keeps the log-price grid centred on
    log(S0), since up then down lands exactly back on S0.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")
    u = np.exp(sigma * np.sqrt(dt))
    return u, 1.0 / u


def risk_neutral_prob(r, q, dt, u, d):
    """Return p, the risk-neutral probability of an up move.

        p = (exp((r - q) * dt) - d) / (u - d)

    Not a forecast. It is the number that makes the stock earn the risk-free
    rate in expectation, which is what lets the price be a discounted
    expectation without anyone's view on the real drift.
    """
    if u <= d:
        raise ValueError(f"need u > d, got u={u} d={d}")
    growth = np.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    # p outside (0, 1) means the riskless growth factor sits outside the range
    # the stock can reach in one step, so the inputs contain an arbitrage.
    # Raise rather than return a number that prices without complaining.
    if not 0.0 < p < 1.0:
        raise ValueError(
            f"arbitrage in inputs: p={p:.6f} is not in (0, 1). "
            f"Need d < exp((r-q)dt) < u, got d={d:.6f} "
            f"exp={growth:.6f} u={u:.6f}"
        )
    return float(p)


def terminal_prices(S0, u, d, N):
    """Return the N+1 possible stock prices at expiry, lowest first.

    With j up moves and N - j down moves, S = S0 * u**j * d**(N - j). Built as
    an array so the whole tree stays vectorised at large N.
    """
    j = np.arange(N + 1)           # number of up moves, 0 to N
    return S0 * u**j * d**(N - j)  # j ascending gives price ascending


def european_price(S0, K, T, r, sigma, N, kind="call", q=0.0):
    """Price a European option on an N-step CRR tree.

    Take the payoff at every terminal node, then step backwards, each node
    being the discounted risk-neutral expectation of its two children:

        value = exp(-r * dt) * (p * value_up + (1 - p) * value_down)

    Returns today's price, the single value left after N backward steps.
    """
    u, d, p, disc = _tree_setup(T, r, sigma, N, q)
    v = _payoff(terminal_prices(S0, u, d, N), K, kind)
    # v[1:] is the up-child of each node below and v[:-1] the down-child, so
    # one line rolls the whole level back a step.
    for _ in range(N):
        v = disc * (p * v[1:] + (1.0 - p) * v[:-1])
    return float(v[0])


def american_price(S0, K, T, r, sigma, N, kind="put", q=0.0):
    """Price an American option on an N-step CRR tree.

    Same backward pass as european_price with one extra comparison: at each
    node take the larger of the continuation value and the intrinsic value.
    That is early exercise, and it is why the American price can never fall
    below the European one.

    Stock prices are needed at every level, not just at expiry, so each level
    is recomputed rather than carried alongside v. The cost is nothing next to
    the discounting.
    """
    u, d, p, disc = _tree_setup(T, r, sigma, N, q)
    v = _payoff(terminal_prices(S0, u, d, N), K, kind)
    # At every node, the better of holding on and exercising now.
    for n in range(N - 1, -1, -1):
        continuation = disc * (p * v[1:] + (1.0 - p) * v[:-1])
        intrinsic = _payoff(terminal_prices(S0, u, d, n), K, kind)
        v = np.maximum(continuation, intrinsic)
    return float(v[0])


def exercise_boundary(S0, K, T, r, sigma, N, kind="put", q=0.0):
    """Return (times, boundary), the early exercise boundary of an American option.

        times[n]    = n * dt, the calendar time of level n
        boundary[n] = the critical stock price S* at that level, or nan

    american_price already makes the exercise decision at every node and then
    forgets which branch won. Here it gets recorded. For a put the exercise
    region is the cheap end of the tree, so S* is the highest price still
    inside it; for a call it is the lowest. Expiry is set to K directly, since
    there are no children there to compare against.

    nan, not zero, where no node on a level exercises: zero would plot as a
    real boundary. It happens early in a coarse tree, where the cheapest
    reachable node S0 * d**n is still above the boundary, and at every level
    before expiry for a non-dividend call.

    The output sawtooths. With d = 1/u the prices at level n are
    S0 * u**(2j - n), so consecutive levels sit on grids offset by half a log
    step and the boundary alternates between them. Sampling every other level
    holds the grid fixed and gives a monotone staircase.
    """
    u, d, p, disc = _tree_setup(T, r, sigma, N, q)
    times = np.arange(N + 1) * (T / N)
    boundary = np.full(N + 1, np.nan)
    boundary[N] = float(K)

    v = _payoff(terminal_prices(S0, u, d, N), K, kind)
    for n in range(N - 1, -1, -1):
        continuation = disc * (p * v[1:] + (1.0 - p) * v[:-1])
        S = terminal_prices(S0, u, d, n)
        intrinsic = _payoff(S, K, kind)
        # Strict >. A tie is worth the same either way, so there is no reason
        # to exercise and no boundary to report.
        exercising = intrinsic > continuation
        if exercising.any():
            in_region = S[exercising]
            boundary[n] = in_region.max() if kind == "put" else in_region.min()
        v = np.maximum(continuation, intrinsic)
    return times, boundary


def early_exercise_premium(S0, K, T, r, sigma, N, kind="put", q=0.0):
    """Return P - p, the American price minus its European twin.

    The boundary expressed in money: zero exactly when the exercise region is
    unreachable, widening as the option goes into the money.
    """
    american = american_price(S0, K, T, r, sigma, N, kind=kind, q=q)
    european = european_price(S0, K, T, r, sigma, N, kind=kind, q=q)
    return american - european

