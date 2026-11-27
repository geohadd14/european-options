"""Tests for the Monte Carlo pricer.

A simulation cannot be tested against a fixed number: change the seed and every
price moves. What is asserted instead is that the estimator lands within its own
error bars of a value known independently, and that the relationships between
contracts hold whatever the draws were.

Every test fixes the seed, so a failure is a real failure and not a bad night at
the sampler. Tolerances are in standard errors rather than in currency.
"""

import numpy as np
import pytest

import european_options.black_scholes as bs
from european_options.gbm import paths, terminal_prices
from european_options.monte_carlo import (asian, barrier, european, european_control_variate,
                         lookback)

# One set of parameters used throughout, so prices compare across tests.
S0, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2


def seeded(n=12345):
    return np.random.default_rng(n)


def within_standard_errors(estimate, target, n_errors=4):
    """Is target inside n_errors standard errors of the estimate?

    Four sigma misses about 1 in 16,000 times, so a correct pricer does not
    flake, while a wrong drift or discount factor moves the price much further.
    """
    return abs(estimate.price - target) <= n_errors * estimate.standard_error


# --- the simulation itself --------------------------------------------------

def test_terminal_price_mean_matches_the_risk_neutral_drift():
    """E[S_T] = S0 * e^(rT), which is what pins down the -sigma^2/2 term."""
    S_T = terminal_prices(S0, T, R, SIGMA, 400_000, rng=seeded())
    expected = S0 * np.exp(R * T)
    standard_error = S_T.std(ddof=1) / np.sqrt(len(S_T))
    assert abs(S_T.mean() - expected) < 4 * standard_error


def test_log_returns_have_the_specified_volatility():
    S_T = terminal_prices(S0, T, R, SIGMA, 200_000, rng=seeded())
    assert np.std(np.log(S_T / S0), ddof=1) == pytest.approx(SIGMA * np.sqrt(T),
                                                             rel=0.01)


def test_paths_start_at_spot_and_have_the_right_shape():
    S = paths(S0, T, R, SIGMA, 50, 12, rng=seeded())
    assert S.shape == (50, 13)
    assert np.all(S[:, 0] == S0)
    assert np.all(S > 0)      # exact GBM cannot go negative, Euler can


def test_stepping_and_one_shot_agree_on_the_terminal_distribution():
    """Splitting T into steps must not change the law of S_T."""
    one = terminal_prices(S0, T, R, SIGMA, 200_000, rng=seeded(1))
    many = paths(S0, T, R, SIGMA, 200_000, 50, rng=seeded(2))[:, -1]
    assert one.mean() == pytest.approx(many.mean(), rel=0.01)
    assert one.std(ddof=1) == pytest.approx(many.std(ddof=1), rel=0.02)


def test_antithetic_draws_are_mirrored():
    S = paths(S0, T, R, SIGMA, 1000, 4, rng=seeded(), antithetic=True)
    log_steps = np.diff(np.log(S), axis=1)
    drift = log_steps.mean()
    # Second half is the negative of the first, so both are symmetric about
    # the common drift.
    assert np.allclose(log_steps[:500] - drift, -(log_steps[500:] - drift))


def test_antithetic_rejects_an_odd_path_count():
    with pytest.raises(ValueError):
        terminal_prices(S0, T, R, SIGMA, 999, rng=seeded(), antithetic=True)


# --- against the closed form ------------------------------------------------

def test_european_call_matches_black_scholes():
    mc = european(S0, K, T, R, SIGMA, "call", n_paths=200_000, rng=seeded())
    assert within_standard_errors(mc, bs.call_price(S0, K, T, R, SIGMA))


def test_european_put_matches_black_scholes():
    mc = european(S0, K, T, R, SIGMA, "put", n_paths=200_000, rng=seeded())
    assert within_standard_errors(mc, bs.put_price(S0, K, T, R, SIGMA))


def test_deep_out_of_the_money_call_matches():
    """The tail is where the simulation is weakest."""
    mc = european(S0, 160.0, T, R, SIGMA, "call", n_paths=400_000, rng=seeded())
    assert within_standard_errors(mc, bs.call_price(S0, 160.0, T, R, SIGMA))


def test_dividend_yield_is_carried_through():
    q = 0.03
    mc = european(S0, K, T, R, SIGMA, "call", n_paths=200_000, q=q, rng=seeded())
    assert within_standard_errors(mc, bs.call_price(S0, K, T, R, SIGMA, q))


def test_put_call_parity_holds_on_simulated_prices():
    """c - p = S0 - K*e^(-rT), on the same set of draws."""
    rng = seeded()
    S_T = terminal_prices(S0, T, R, SIGMA, 200_000, rng=rng)
    discount = np.exp(-R * T)
    call = discount * np.maximum(S_T - K, 0.0)
    put = discount * np.maximum(K - S_T, 0.0)
    difference = (call - put).mean()
    standard_error = (call - put).std(ddof=1) / np.sqrt(len(S_T))
    assert abs(difference - (S0 - K * discount)) < 4 * standard_error


# --- variance reduction -----------------------------------------------------

def test_antithetic_sampling_beats_plain_sampling():
    plain = european(S0, K, T, R, SIGMA, "call", n_paths=100_000, rng=seeded(7))
    anti = european(S0, K, T, R, SIGMA, "call", n_paths=100_000, rng=seeded(7),
                    antithetic=True)
    assert anti.standard_error < plain.standard_error
    assert within_standard_errors(anti, bs.call_price(S0, K, T, R, SIGMA))


def test_control_variate_beats_plain_sampling_by_a_wide_margin():
    plain = european(S0, K, T, R, SIGMA, "call", n_paths=100_000, rng=seeded(7))
    controlled = european_control_variate(S0, K, T, R, SIGMA, "call",
                                          n_paths=100_000, rng=seeded(7))
    # Stock and call payoff are strongly correlated, so a factor of two is the
    # floor, not the target.
    assert controlled.standard_error < plain.standard_error / 2
    assert within_standard_errors(controlled, bs.call_price(S0, K, T, R, SIGMA))


def test_error_falls_as_one_over_root_n():
    """Sixteen times the paths should quarter the error, not divide it by 16."""
    small = european(S0, K, T, R, SIGMA, "call", n_paths=25_000, rng=seeded(3))
    large = european(S0, K, T, R, SIGMA, "call", n_paths=400_000, rng=seeded(4))
    assert small.standard_error / large.standard_error == pytest.approx(4.0,
                                                                       rel=0.15)


# --- path dependent ---------------------------------------------------------

def test_asian_call_is_cheaper_than_the_vanilla():
    """The average is less volatile than the endpoint, so the option is worth
    less."""
    rng = seeded()
    asian_call = asian(S0, K, T, R, SIGMA, "call", n_paths=50_000, n_steps=50,
                       rng=rng)
    assert asian_call.price < bs.call_price(S0, K, T, R, SIGMA)


def test_knock_in_plus_knock_out_equals_the_vanilla():
    """In-out parity: holding both covers every path exactly once."""
    level = 130.0
    up_out = barrier(S0, K, T, R, SIGMA, level, knock="out", n_paths=100_000,
                     n_steps=50, rng=seeded(11))
    up_in = barrier(S0, K, T, R, SIGMA, level, knock="in", n_paths=100_000,
                    n_steps=50, rng=seeded(11))
    total = up_out.price + up_in.price
    vanilla = european(S0, K, T, R, SIGMA, "call", n_paths=100_000,
                       rng=seeded(11)).price
    assert total == pytest.approx(vanilla, rel=0.02)


def test_knock_out_is_worth_less_than_the_vanilla():
    up_out = barrier(S0, K, T, R, SIGMA, 130.0, knock="out", n_paths=50_000,
                     n_steps=50, rng=seeded())
    assert up_out.price < bs.call_price(S0, K, T, R, SIGMA)


def test_a_barrier_that_cannot_be_reached_is_just_the_vanilla():
    """A barrier out of reach must give the plain call back."""
    far = barrier(S0, K, T, R, SIGMA, 10_000.0, knock="out", n_paths=50_000,
                  n_steps=25, rng=seeded())
    assert within_standard_errors(far, bs.call_price(S0, K, T, R, SIGMA))


def test_more_monitoring_dates_lower_a_knock_out():
    """More chances to be knocked out can only make the option cheaper."""
    coarse = barrier(S0, K, T, R, SIGMA, 120.0, knock="out", n_paths=100_000,
                     n_steps=12, rng=seeded(5))
    fine = barrier(S0, K, T, R, SIGMA, 120.0, knock="out", n_paths=100_000,
                   n_steps=250, rng=seeded(5))
    assert fine.price < coarse.price


def test_lookback_is_the_most_expensive_and_never_negative():
    look = lookback(S0, T, R, SIGMA, "call", n_paths=50_000, n_steps=50,
                    rng=seeded())
    assert look.price > bs.call_price(S0, K, T, R, SIGMA)
    assert look.price > 0


def test_estimate_reports_a_sensible_interval():
    mc = european(S0, K, T, R, SIGMA, "call", n_paths=10_000, rng=seeded())
    low, high = mc.confidence_interval
    assert low < mc.price < high
    assert high - low == pytest.approx(2 * 1.96 * mc.standard_error)


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        european(S0, K, -1.0, R, SIGMA, rng=seeded())
    with pytest.raises(ValueError):
        european(S0, K, T, R, 0.0, rng=seeded())
    with pytest.raises(ValueError):
        european(S0, K, T, R, SIGMA, kind="binary", rng=seeded())
    with pytest.raises(ValueError):
        barrier(S0, K, T, R, SIGMA, 120.0, knock="sideways", rng=seeded())
