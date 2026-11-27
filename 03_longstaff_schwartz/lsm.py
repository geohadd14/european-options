"""American options by least squares Monte Carlo (Longstaff-Schwartz).

Names used throughout:
- S0      : spot price today
- K       : strike
- T       : time to expiry in years
- r       : continuously compounded risk-free rate (0.06 = 6%)
- sigma   : annualised volatility (0.2 = 20%)
- q       : continuous dividend yield
- kind    : "call" or "put"
- n_dates : exercise dates, equally spaced on (0, T]

The option is priced as a Bermudan exercisable on n_dates dates, which tends to the
American price as n_dates grows. Two estimates come out: in-sample, where the same
paths fit the regressions and get priced, and out-of-sample, where the frozen
exercise rule is run on fresh paths. The second one is a lower bound on average,
because no exercise rule beats the optimal one.
"""

from dataclasses import dataclass

import numpy as np


class Estimate:
    """A Monte Carlo price with its standard error."""

    def __init__(self, price, standard_error, n_paths):
        self.price = float(price)
        self.standard_error = float(standard_error)
        self.n_paths = int(n_paths)

    def confidence_interval(self, z=1.96):
        half = z * self.standard_error
        return self.price - half, self.price + half

    def __repr__(self):
        return f"Estimate(price={self.price:.4f}, se={self.standard_error:.4f}, n={self.n_paths})"


@dataclass
class AmericanResult:
    in_sample: Estimate
    out_of_sample: Estimate | None
    european: Estimate
    early_exercise_share: float


def payoff(S, K, kind):
    if kind == "call":
        return np.maximum(S - K, 0.0)
    if kind == "put":
        return np.maximum(K - S, 0.0)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def simulate_paths(S0: float, T: float, r: float, sigma: float, n_paths: int, n_dates: int,
                   q: float = 0.0, rng=None, antithetic: bool = False) -> np.ndarray:
    """Exact GBM paths under the risk-neutral measure, shape (n_paths, n_dates + 1).

    Column 0 is S0, column k the price at k * T / n_dates. With antithetic set, the
    second half of the paths reuses the first half's normals with the sign flipped.
    """
    if S0 <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("S0, T and sigma must be positive")
    rng = np.random.default_rng() if rng is None else rng
    if antithetic:
        if n_paths % 2:
            raise ValueError("antithetic sampling needs an even number of paths")
        half = rng.standard_normal((n_paths // 2, n_dates))
        Z = np.concatenate([half, -half], axis=0)
    else:
        Z = rng.standard_normal((n_paths, n_dates))

    dt = T / n_dates
    log_steps = (r - q - 0.5 * sigma * sigma) * dt + sigma * np.sqrt(dt) * Z
    out = np.empty((n_paths, n_dates + 1))
    out[:, 0] = S0
    out[:, 1:] = S0 * np.exp(np.cumsum(log_steps, axis=1))
    return out


def basis(x: np.ndarray, degree: int, family: str = "power") -> np.ndarray:
    """Regression columns in x = S / K, degree + 1 of them.

    power:    1, x, x^2, ..., x^degree
    laguerre: 1, then exp(-x/2) * L_n(x) for n = 0 .. degree - 1, the weighted
              Laguerre polynomials of the original paper.
    Working in S / K keeps the powers near 1, so the least squares stay well
    conditioned at high degree.
    """
    if family == "power":
        return np.vander(x, degree + 1, increasing=True)
    if family == "laguerre":
        weighted = np.polynomial.laguerre.lagvander(x, degree - 1) * np.exp(-x / 2)[:, None]
        return np.column_stack([np.ones_like(x), weighted])
    raise ValueError(f"family must be 'power' or 'laguerre', got {family!r}")


def fit_exercise_rule(paths: np.ndarray, K: float, T: float, r: float, kind: str,
                      degree: int = 3, family: str = "power", itm_only: bool = True):
    """Backward pass: one set of regression coefficients per exercise date.

    At each date, going backwards, the realised future cash flow of every path is
    discounted to that date and regressed on the basis. The fitted value is the
    continuation value; a path exercises when its payoff beats it, and its cash flow
    becomes that payoff. With itm_only, only in-the-money paths enter the regression,
    since only they face a decision.

    Returns (coefficients, discounted cash flows at t = 0). coefficients[k] is None at
    t = 0 and at expiry, and at any date with too few paths to fit.
    """
    n_paths, n_cols = paths.shape
    n_dates = n_cols - 1
    disc = np.exp(-r * T / n_dates)

    coefficients = [None] * (n_dates + 1)
    cash = payoff(paths[:, -1], K, kind)

    for k in range(n_dates - 1, 0, -1):
        cash = cash * disc                          # cash flows now valued at t_k
        exercise_value = payoff(paths[:, k], K, kind)
        itm = exercise_value > 0
        used = itm if itm_only else np.ones(n_paths, dtype=bool)
        if used.sum() <= degree + 1:
            continue

        X = basis(paths[used, k] / K, degree, family)
        beta, *_ = np.linalg.lstsq(X, cash[used], rcond=None)
        coefficients[k] = beta

        continuation = basis(paths[:, k] / K, degree, family) @ beta
        exercise = itm & (exercise_value > continuation)
        cash[exercise] = exercise_value[exercise]

    return coefficients, cash * disc


def apply_exercise_rule(paths: np.ndarray, K: float, T: float, r: float, kind: str,
                        coefficients, degree: int = 3, family: str = "power"):
    """Forward pass with frozen coefficients: each path stops at the first date where
    it is in the money and its payoff beats the fitted continuation value.

    Returns (discounted cash flows at t = 0, exercise date index per path).
    """
    n_paths, n_cols = paths.shape
    n_dates = n_cols - 1
    dt = T / n_dates

    stop = np.full(n_paths, n_dates)
    alive = np.ones(n_paths, dtype=bool)
    for k in range(1, n_dates):
        beta = coefficients[k]
        if beta is None:
            continue
        exercise_value = payoff(paths[:, k], K, kind)
        continuation = basis(paths[:, k] / K, degree, family) @ beta
        exercise = alive & (exercise_value > 0) & (exercise_value > continuation)
        stop[exercise] = k
        alive &= ~exercise

    stopped_at = paths[np.arange(n_paths), stop]
    return np.exp(-r * stop * dt) * payoff(stopped_at, K, kind), stop


def _estimate(values, antithetic):
    # An antithetic pair is one independent draw, so the error bar is on pair means.
    if antithetic:
        half = len(values) // 2
        values = 0.5 * (values[:half] + values[half:])
    return Estimate(values.mean(), values.std(ddof=1) / np.sqrt(len(values)), len(values))


def price_american(S0: float, K: float, T: float, r: float, sigma: float,
                   kind: str = "put", q: float = 0.0, n_paths: int = 100_000,
                   n_dates: int = 50, degree: int = 3, family: str = "power",
                   itm_only: bool = True, out_of_sample: bool = True,
                   antithetic: bool = False, rng=None) -> AmericanResult:
    """American (Bermudan, n_dates dates) option price by Longstaff-Schwartz.

    S0 spot, K strike, T years to expiry, r continuously compounded rate, sigma
    annualised vol as a decimal, q continuous dividend yield. degree and family set
    the regression basis, itm_only whether only in-the-money paths are regressed.
    With out_of_sample, a second independent set of n_paths paths is priced with the
    exercise rule fitted on the first.

    The European price on the pricing paths comes back too, so the early exercise
    premium can be read without the noise of a separate simulation.
    """
    rng = np.random.default_rng() if rng is None else rng
    train = simulate_paths(S0, T, r, sigma, n_paths, n_dates, q, rng, antithetic)
    coefficients, cash = fit_exercise_rule(train, K, T, r, kind, degree, family, itm_only)
    in_sample = _estimate(cash, antithetic)

    if out_of_sample:
        test = simulate_paths(S0, T, r, sigma, n_paths, n_dates, q, rng, antithetic)
        cash, stop = apply_exercise_rule(test, K, T, r, kind, coefficients, degree, family)
        oos = _estimate(cash, antithetic)
        priced = test
    else:
        _, stop = apply_exercise_rule(train, K, T, r, kind, coefficients, degree, family)
        oos = None
        priced = train

    european = _estimate(np.exp(-r * T) * payoff(priced[:, -1], K, kind), antithetic)
    return AmericanResult(in_sample, oos, european, float(np.mean(stop < n_dates)))


def exercise_boundary(coefficients, K: float, kind: str, degree: int = 3,
                      family: str = "power", n_grid: int = 2000) -> np.ndarray:
    """Critical spot at each date: the price where exercising starts to beat waiting.

    Read off the fitted continuation on a grid of in-the-money spots. NaN where no
    regression was fitted or no grid point says exercise.
    """
    if kind == "put":
        grid = np.linspace(0.3 * K, K, n_grid, endpoint=False)
    else:
        grid = np.linspace(K, 3 * K, n_grid + 1)[1:]
    X = basis(grid / K, degree, family)
    exercise_value = payoff(grid, K, kind)

    out = np.full(len(coefficients), np.nan)
    for k, beta in enumerate(coefficients):
        if beta is None:
            continue
        exercise = exercise_value > X @ beta
        if exercise.any():
            out[k] = grid[exercise].max() if kind == "put" else grid[exercise].min()
    return out
