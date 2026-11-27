"""Cox Ross Rubinstein tree, used only as the reference the simulation is checked
against. Kept in this folder so it runs on its own.

exercise_every lets the tree exercise only on a coarser grid, so it can price the
same Bermudan contract the Monte Carlo prices, not just the American one.
"""

import numpy as np


def payoff(S, K, kind):
    if kind == "call":
        return np.maximum(S - K, 0.0)
    if kind == "put":
        return np.maximum(K - S, 0.0)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def tree_price(S0: float, K: float, T: float, r: float, sigma: float, kind: str = "put",
               q: float = 0.0, n_steps: int = 2000, exercise_every: int = 1) -> float:
    """Early exercise price on a CRR tree.

    S0 spot, K strike, T years to expiry, r continuously compounded rate, sigma
    annualised vol, q continuous dividend yield. Exercise is allowed every
    exercise_every steps: 1 gives the American price, n_steps // M gives a Bermudan
    with M exercise dates.
    """
    if n_steps % exercise_every:
        raise ValueError("exercise_every must divide n_steps")
    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError("risk-neutral probability outside (0, 1), use more steps")
    disc = np.exp(-r * dt)

    j = np.arange(n_steps + 1)
    values = payoff(S0 * u ** (n_steps - j) * d ** j, K, kind)
    for step in range(n_steps - 1, -1, -1):
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if step % exercise_every == 0:
            j = np.arange(step + 1)
            values = np.maximum(values, payoff(S0 * u ** (step - j) * d ** j, K, kind))
    return float(values[0])
