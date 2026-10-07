"""Tests for binomial.py."""

import math

import numpy as np
import pytest

from binomial import (
    american_price,
    crr_parameters,
    early_exercise_premium,
    european_price,
    exercise_boundary,
    risk_neutral_prob,
    terminal_prices,
)


# parameters

def test_crr_up_and_down_are_reciprocal():
    """u * d = 1, so an up move then a down move lands back on S0."""
    u, d = crr_parameters(sigma=0.2, dt=0.01)
    assert u * d == pytest.approx(1.0)


def test_crr_known_value():
    # sigma chosen so that u comes out at exactly 1.25 over a one-year step
    u, d = crr_parameters(sigma=math.log(1.25), dt=1.0)
    assert u == pytest.approx(1.25)
    assert d == pytest.approx(0.8)


def test_higher_vol_gives_a_wider_tree():
    u_calm, _ = crr_parameters(sigma=0.10, dt=1 / 252)
    u_wild, _ = crr_parameters(sigma=0.40, dt=1 / 252)
    assert u_wild > u_calm


#  risk-neutral measure

def test_risk_neutral_prob_hand_computed():
    # r = 0, u = 1.25, d = 0.8 gives p = (1 - 0.8) / (1.25 - 0.8) = 0.4444...
    p = risk_neutral_prob(r=0.0, q=0.0, dt=1.0, u=1.25, d=0.8)
    assert p == pytest.approx(0.2 / 0.45)


def test_risk_neutral_prob_is_a_probability():
    p = risk_neutral_prob(r=0.05, q=0.0, dt=1 / 252, u=1.02, d=1 / 1.02)
    assert 0.0 < p < 1.0


def test_arbitrage_inputs_are_rejected():
    """Riskless growth above the up move means the inputs are arbitrageable."""
    with pytest.raises(ValueError):
        risk_neutral_prob(r=0.50, q=0.0, dt=1.0, u=1.05, d=0.95)


#  terminal nodes

def test_terminal_prices_recombine():
    S = terminal_prices(S0=100.0, u=1.25, d=0.8, N=2)
    # two downs, one of each, two ups; the middle node is back at S0
    np.testing.assert_allclose(S, [64.0, 100.0, 156.25])


def test_terminal_prices_count():
    assert len(terminal_prices(S0=100.0, u=1.1, d=1 / 1.1, N=50)) == 51


#  pricing

def test_one_step_call_hand_computed():
    """One step with p = 4/9 and an up payoff of 25, so the price is 11.111."""
    price = european_price(S0=100.0, K=100.0, T=1.0, r=0.0,
                           sigma=math.log(1.25), N=1, kind="call")
    assert price == pytest.approx((4 / 9) * 25.0)


def test_put_call_parity_holds():
    """c - p = S0 - K*exp(-rT)."""
    args = dict(S0=100.0, K=95.0, T=1.0, r=0.05, sigma=0.2, N=500)
    c = european_price(**args, kind="call")
    p = european_price(**args, kind="put")
    assert c - p == pytest.approx(100.0 - 95.0 * math.exp(-0.05 * 1.0), abs=1e-6)


def test_converges_to_black_scholes():
    """The tree walks towards the closed-form call value of 10.4506 as N grows."""
    coarse = european_price(100.0, 100.0, 1.0, 0.05, 0.2, N=1, kind="call")
    fine = european_price(100.0, 100.0, 1.0, 0.05, 0.2, N=2000, kind="call")
    assert abs(fine - 10.4506) < abs(coarse - 10.4506)
    assert fine == pytest.approx(10.4506, abs=0.01)


def test_call_price_increases_with_volatility():
    """More vol, more optionality."""
    args = dict(S0=100.0, K=100.0, T=1.0, r=0.05, N=500, kind="call")
    assert (european_price(**args, sigma=0.30)
            > european_price(**args, sigma=0.15))


def test_call_price_increases_with_maturity():
    args = dict(S0=100.0, K=100.0, r=0.05, sigma=0.2, N=500, kind="call")
    assert european_price(**args, T=2.0) > european_price(**args, T=0.5)


#  American / exercise

def test_american_put_beats_european_put():
    args = dict(S0=90.0, K=100.0, T=1.0, r=0.05, sigma=0.2, N=500)
    assert american_price(**args, kind="put") > european_price(**args, kind="put")


def test_american_call_equals_european_without_dividends():
    """With q = 0 early exercise is never optimal, so the prices are identical."""
    args = dict(S0=100.0, K=95.0, T=1.0, r=0.05, sigma=0.25, N=500, q=0.0)
    assert american_price(**args, kind="call") == pytest.approx(
        european_price(**args, kind="call"), abs=1e-8
    )


def test_dividends_make_early_exercise_worth_something():
    """A big enough dividend yield makes early exercise on a call pay."""
    args = dict(S0=100.0, K=95.0, T=1.0, r=0.02, sigma=0.25, N=500, q=0.12)
    assert american_price(**args, kind="call") > european_price(**args, kind="call")


def test_deep_itm_american_put_is_worth_intrinsic():
    """Far enough in the money the price is just K - S."""
    price = american_price(S0=1.0, K=100.0, T=1.0, r=0.05, sigma=0.2,
                           N=500, kind="put")
    assert price == pytest.approx(99.0, abs=1e-6)


# early exercise boundary

def test_boundary_matches_the_hand_computed_four_step_tree():
    """Four steps, small enough to check every node by hand."""
    times, boundary = exercise_boundary(40.0, 40.0, 1.0, 0.05, 0.30, 4, "put")
    assert times == pytest.approx([0.0, 0.25, 0.50, 0.75, 1.0])
    assert np.isnan(boundary[0])
    assert np.isnan(boundary[1])
    assert boundary[2] == pytest.approx(29.633, abs=1e-3)
    assert boundary[3] == pytest.approx(34.428, abs=1e-3)
    assert boundary[4] == pytest.approx(40.0)


def test_no_early_exercise_boundary_for_a_non_dividend_call():
    """Never optimal without dividends, so there is no boundary before expiry."""
    _, boundary = exercise_boundary(100.0, 95.0, 1.0, 0.05, 0.25, 200,
                                    kind="call", q=0.0)
    assert np.all(np.isnan(boundary[:-1]))
    assert boundary[-1] == pytest.approx(95.0)


def test_dividends_create_a_call_boundary():
    """A fat dividend yield gives the call an exercise region."""
    _, boundary = exercise_boundary(100.0, 95.0, 1.0, 0.02, 0.25, 200,
                                    kind="call", q=0.12)
    assert np.any(~np.isnan(boundary[:-1]))
    # A call is only exercised in the money, so the boundary sits above K.
    finite = boundary[~np.isnan(boundary)]
    assert np.all(finite >= 95.0)


def test_put_boundary_stays_below_the_strike():
    """Exercising a put needs K - S > 0, so S* < K everywhere before expiry."""
    _, boundary = exercise_boundary(40.0, 40.0, 1.0, 0.05, 0.30, 200, "put")
    finite = boundary[:-1][~np.isnan(boundary[:-1])]
    assert finite.size > 0
    assert np.all(finite < 40.0)


def test_put_boundary_rises_toward_expiry():
    """S* climbs toward K, checked one parity class at a time."""
    N = 400
    _, boundary = exercise_boundary(40.0, 40.0, 1.0, 0.05, 0.30, N, "put")
    for parity in (0, 1):
        levels = boundary[parity::2]
        levels = levels[~np.isnan(levels)]
        assert levels.size > 10
        assert np.all(np.diff(levels) >= -1e-12)
    # the raw array does not rise monotonically, which is the sawtooth
    raw = boundary[~np.isnan(boundary)]
    assert np.any(np.diff(raw) < 0)


def test_premium_is_exactly_zero_for_a_non_dividend_call():
    assert early_exercise_premium(100.0, 95.0, 1.0, 0.05, 0.25, 300,
                                  kind="call", q=0.0) == pytest.approx(0.0, abs=1e-10)


def test_premium_is_positive_for_an_american_put():
    assert early_exercise_premium(90.0, 100.0, 1.0, 0.05, 0.2, 300, "put") > 0.0


def test_premium_grows_as_the_put_goes_deeper_in_the_money():
    """Deeper in the money, the exercise region is easier to reach."""
    args = dict(K=100.0, T=1.0, r=0.05, sigma=0.2, N=300, kind="put")
    assert (early_exercise_premium(S0=70.0, **args)
            > early_exercise_premium(S0=95.0, **args))
