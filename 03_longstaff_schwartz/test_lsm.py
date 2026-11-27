"""Tests for the Longstaff-Schwartz pricer.

An American put has no closed form, so the reference is a CRR tree run on the same
exercise grid. Tolerances are in standard errors, plus a small allowance where the
estimator has a known bias. Every test fixes its seed.
"""

import numpy as np
import pytest

import black_scholes as bs
from lsm import apply_exercise_rule, fit_exercise_rule, price_american
from tree import tree_price

K, R = 40.0, 0.06


def seeded(n=2001):
    return np.random.default_rng(n)


def bermudan_reference(S0, T, sigma, n_dates, kind="put", q=0.0):
    """Tree with exercise allowed only on the LSM dates, 40 tree steps per date."""
    return tree_price(S0, K, T, R, sigma, kind, q, n_steps=40 * n_dates, exercise_every=40)


# --- the worked example of the original paper ----------------------------------

PAPER_PATHS = np.array([
    [1.00, 1.09, 1.08, 1.34],
    [1.00, 1.16, 1.26, 1.54],
    [1.00, 1.22, 1.07, 1.03],
    [1.00, 0.93, 0.97, 0.92],
    [1.00, 1.11, 1.56, 1.52],
    [1.00, 0.76, 0.77, 0.90],
    [1.00, 0.92, 0.84, 1.01],
    [1.00, 0.88, 1.22, 1.34],
])


def test_eight_path_example_gives_0_1144():
    """Put K = 1.10, r = 6%, three yearly dates, quadratic regression."""
    _, cash = fit_exercise_rule(PAPER_PATHS, K=1.10, T=3.0, r=0.06, kind="put", degree=2)
    assert cash.mean() == pytest.approx(0.1144, abs=1e-4)


def test_eight_path_example_exercise_dates():
    """Paths 4, 6, 7 and 8 stop at date 1, path 3 at expiry, the rest never pay."""
    coefficients, _ = fit_exercise_rule(PAPER_PATHS, K=1.10, T=3.0, r=0.06, kind="put",
                                        degree=2)
    _, stop = apply_exercise_rule(PAPER_PATHS, 1.10, 3.0, 0.06, "put", coefficients, degree=2)
    assert list(stop[[3, 5, 6, 7]]) == [1, 1, 1, 1]
    assert stop[2] == 3


# --- against the tree ------------------------------------------------------------

@pytest.mark.parametrize("S0, sigma, T", [
    (36.0, 0.2, 1.0), (40.0, 0.2, 1.0), (44.0, 0.2, 1.0),
    (36.0, 0.4, 1.0), (40.0, 0.2, 2.0),
])
def test_put_matches_bermudan_tree(S0, sigma, T):
    n_dates = int(50 * T)
    res = price_american(S0, K, T, R, sigma, "put", n_paths=50_000, n_dates=n_dates,
                         rng=seeded())
    ref = bermudan_reference(S0, T, sigma, n_dates)
    # In-sample and out-of-sample both sit within a few cents; the 0.01 is the
    # regression error a degree 3 polynomial leaves.
    assert abs(res.in_sample.price - ref) < 4 * res.in_sample.standard_error + 0.01
    assert abs(res.out_of_sample.price - ref) < 4 * res.out_of_sample.standard_error + 0.01


def test_out_of_sample_is_a_lower_bound():
    """Averaged over seeds, a frozen rule on fresh paths cannot beat the true price."""
    ref = bermudan_reference(36.0, 1.0, 0.2, 50)
    prices = [price_american(36.0, K, 1.0, R, 0.2, n_paths=20_000, rng=seeded(s))
              .out_of_sample.price for s in range(10)]
    se = np.std(prices, ddof=1) / np.sqrt(len(prices))
    assert np.mean(prices) < ref + 2 * se


def test_laguerre_basis_agrees_with_power_basis():
    kw = dict(n_paths=50_000, n_dates=50)
    power = price_american(36.0, K, 1.0, R, 0.2, family="power", rng=seeded(), **kw)
    laguerre = price_american(36.0, K, 1.0, R, 0.2, family="laguerre", rng=seeded(), **kw)
    ref = bermudan_reference(36.0, 1.0, 0.2, 50)
    assert abs(laguerre.out_of_sample.price - ref) < 4 * laguerre.out_of_sample.standard_error + 0.01
    assert abs(laguerre.out_of_sample.price - power.out_of_sample.price) < 0.03


# --- relationships that must hold -----------------------------------------------

def test_american_put_above_european():
    res = price_american(36.0, K, 1.0, R, 0.2, n_paths=50_000, rng=seeded())
    assert res.out_of_sample.price > bs.put_price(36.0, K, 1.0, R, 0.2) + 0.1


def test_call_without_dividend_is_never_exercised_early():
    """No dividend, so the call is worth more alive and LSM should almost never stop."""
    res = price_american(40.0, K, 1.0, R, 0.2, "call", n_paths=50_000, rng=seeded())
    euro = bs.call_price(40.0, K, 1.0, R, 0.2)
    assert res.early_exercise_share < 0.01
    assert abs(res.out_of_sample.price - euro) < 4 * res.out_of_sample.standard_error


def test_call_with_high_dividend_has_early_exercise_premium():
    q = 0.10
    res = price_american(40.0, K, 1.0, R, 0.2, "call", q=q, n_paths=50_000, rng=seeded())
    ref = bermudan_reference(40.0, 1.0, 0.2, 50, kind="call", q=q)
    assert res.out_of_sample.price > bs.call_price(40.0, K, 1.0, R, 0.2, q) + 0.1
    assert abs(res.out_of_sample.price - ref) < 4 * res.out_of_sample.standard_error + 0.01


def test_european_on_same_paths_matches_black_scholes():
    res = price_american(36.0, K, 1.0, R, 0.2, n_paths=50_000, rng=seeded())
    euro = bs.put_price(36.0, K, 1.0, R, 0.2)
    assert abs(res.european.price - euro) < 4 * res.european.standard_error


def test_error_falls_as_one_over_root_n():
    small = price_american(36.0, K, 1.0, R, 0.2, n_paths=10_000, rng=seeded())
    large = price_american(36.0, K, 1.0, R, 0.2, n_paths=160_000, rng=seeded())
    ratio = small.out_of_sample.standard_error / large.out_of_sample.standard_error
    assert ratio == pytest.approx(4.0, rel=0.1)


def test_antithetic_tightens_the_error_bar():
    plain = price_american(36.0, K, 1.0, R, 0.2, n_paths=50_000, rng=seeded())
    anti = price_american(36.0, K, 1.0, R, 0.2, n_paths=50_000, antithetic=True, rng=seeded())
    assert anti.out_of_sample.standard_error < plain.out_of_sample.standard_error


def test_more_exercise_dates_moves_toward_american():
    american = tree_price(36.0, K, 1.0, R, 0.2, n_steps=5000)
    coarse = bermudan_reference(36.0, 1.0, 0.2, 5)
    fine = bermudan_reference(36.0, 1.0, 0.2, 50)
    assert coarse < fine < american
