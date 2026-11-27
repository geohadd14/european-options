"""Tests for greeks.py.

The important ones are the finite difference checks. Every Greek is a
derivative of the price, so bumping the price function and comparing the slope
against the closed form catches an algebra mistake that eyeballing never would.
The two calculations share no arithmetic beyond the price itself.
"""

import math

import pytest

from european_options.black_scholes import price
from european_options.greeks import all_greeks, delta, gamma, norm_pdf, rho, theta, vega

# A spread of cases rather than one: in the money, at the money, out of the
# money, short and long dated, with and without a dividend yield.
CASES = [
    dict(S0=100.0, K=100.0, T=1.00, r=0.05, sigma=0.20, q=0.00),
    dict(S0=120.0, K=100.0, T=0.50, r=0.03, sigma=0.35, q=0.00),
    dict(S0=80.0, K=100.0, T=2.00, r=0.05, sigma=0.20, q=0.02),
    dict(S0=100.0, K=90.0, T=0.25, r=0.01, sigma=0.45, q=0.04),
    dict(S0=50.0, K=100.0, T=1.50, r=0.06, sigma=0.15, q=0.00),
]
KINDS = ["call", "put"]


def central(f, x, h):
    """Slope of f at x by central difference."""
    return (f(x + h) - f(x - h)) / (2.0 * h)


# finite difference checks

@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kind", KINDS)
def test_delta_matches_a_bumped_price(case, kind):
    h = 1e-4 * case["S0"]
    numeric = central(lambda s: price(s, case["K"], case["T"], case["r"],
                                      case["sigma"], kind, case["q"]),
                      case["S0"], h)
    assert delta(kind=kind, **case) == pytest.approx(numeric, rel=1e-6)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kind", KINDS)
def test_gamma_matches_the_second_difference(case, kind):
    h = 1e-3 * case["S0"]
    f = lambda s: price(s, case["K"], case["T"], case["r"], case["sigma"],
                        kind, case["q"])
    numeric = (f(case["S0"] + h) - 2 * f(case["S0"]) + f(case["S0"] - h)) / (h * h)
    q = case["q"]
    args = {k: v for k, v in case.items() if k != "q"}
    assert gamma(**args, q=q) == pytest.approx(numeric, rel=1e-4)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kind", KINDS)
def test_vega_matches_a_bumped_volatility(case, kind):
    numeric = central(lambda s: price(case["S0"], case["K"], case["T"],
                                      case["r"], s, kind, case["q"]),
                      case["sigma"], 1e-6)
    args = {k: v for k, v in case.items() if k != "q"}
    assert vega(**args, q=case["q"]) == pytest.approx(numeric, rel=1e-6)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kind", KINDS)
def test_theta_matches_a_bumped_maturity(case, kind):
    """Note the minus. Calendar time moving forward means T shrinking."""
    numeric = -central(lambda t: price(case["S0"], case["K"], t, case["r"],
                                       case["sigma"], kind, case["q"]),
                       case["T"], 1e-6)
    assert theta(kind=kind, **case) == pytest.approx(numeric, rel=1e-5)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kind", KINDS)
def test_rho_matches_a_bumped_rate(case, kind):
    numeric = central(lambda x: price(case["S0"], case["K"], case["T"], x,
                                      case["sigma"], kind, case["q"]),
                      case["r"], 1e-6)
    assert rho(kind=kind, **case) == pytest.approx(numeric, rel=1e-6)


# relations that follow from put-call parity

@pytest.mark.parametrize("case", CASES)
def test_call_and_put_delta_differ_by_the_carry_factor(case):
    """Differentiate c - p = S0*e^(-qT) - K*e^(-rT) with respect to S0."""
    gap = delta(kind="call", **case) - delta(kind="put", **case)
    assert gap == pytest.approx(math.exp(-case["q"] * case["T"]))


@pytest.mark.parametrize("case", CASES)
def test_call_and_put_share_gamma_and_vega(case):
    """The parity relation has no S0 curvature and no sigma in it at all."""
    args = {k: v for k, v in case.items() if k != "q"}
    both = all_greeks(kind="call", **case), all_greeks(kind="put", **case)
    assert both[0]["gamma"] == pytest.approx(both[1]["gamma"])
    assert both[0]["vega"] == pytest.approx(both[1]["vega"])
    assert gamma(**args, q=case["q"]) == pytest.approx(both[0]["gamma"])


# behaviour worth knowing

def test_at_the_money_call_delta_is_above_a_half():
    """The one most people get wrong.

    At S0 = K the log term in d1 vanishes but (r - q + sigma^2/2)*T does not,
    so d1 > 0 and N(d1) > 0.5.
    """
    d = delta(S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, kind="call")
    assert d > 0.5
    assert d == pytest.approx(0.63683, abs=1e-5)


def test_at_the_money_call_delta_approaches_a_half_as_expiry_nears():
    """And it gets there slowly, like sqrt(T), which is why 0.5 is only ever a
    rule of thumb for something expiring soon.

    For small T, d1 = (r - q + sigma^2/2) * sqrt(T) / sigma, so the gap above a
    half is roughly n(0) * d1 and shrinks with sqrt(T). Quartering T should
    halve it.
    """
    atm = dict(S0=100.0, K=100.0, r=0.05, sigma=0.2, kind="call")
    deltas = [delta(T=t, **atm) for t in (1.0, 0.25, 0.01, 1e-6)]
    assert deltas == sorted(deltas, reverse=True)
    assert deltas[-1] == pytest.approx(0.5, abs=1e-3)

    wide = delta(T=0.01, **atm) - 0.5
    narrow = delta(T=0.0025, **atm) - 0.5
    assert wide / narrow == pytest.approx(2.0, rel=1e-3)


@pytest.mark.parametrize("case", CASES)
def test_delta_stays_inside_its_bounds(case):
    assert 0.0 <= delta(kind="call", **case) <= 1.0
    assert -1.0 <= delta(kind="put", **case) <= 0.0


def test_deep_in_the_money_call_delta_goes_to_the_carry_factor():
    d = delta(S0=1000.0, K=100.0, T=1.0, r=0.05, sigma=0.2, kind="call", q=0.03)
    assert d == pytest.approx(math.exp(-0.03), abs=1e-6)


def test_deep_out_of_the_money_call_delta_goes_to_zero():
    assert delta(S0=10.0, K=100.0, T=1.0, r=0.05, sigma=0.2, kind="call") < 1e-6


@pytest.mark.parametrize("case", CASES)
def test_gamma_and_vega_are_positive(case):
    args = {k: v for k, v in case.items() if k != "q"}
    assert gamma(**args, q=case["q"]) > 0.0
    assert vega(**args, q=case["q"]) > 0.0


def test_gamma_peaks_near_the_strike():
    args = dict(K=100.0, T=0.25, r=0.05, sigma=0.2)
    spots = [70.0, 85.0, 99.0, 115.0, 130.0]
    gammas = [gamma(S0=s, **args) for s in spots]
    assert gammas.index(max(gammas)) == 2


def test_an_at_the_money_call_loses_money_to_time():
    assert theta(S0=100.0, K=100.0, T=0.5, r=0.05, sigma=0.2, kind="call") < 0.0


def test_a_deep_in_the_money_european_put_can_have_positive_theta():
    """Its value is close to K*e^(-rT) - S0, and that discount unwinds as T falls."""
    assert theta(S0=20.0, K=100.0, T=2.0, r=0.08, sigma=0.15, kind="put") > 0.0


def test_call_rho_is_positive_and_put_rho_is_negative():
    args = dict(S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)
    assert rho(kind="call", **args) > 0.0
    assert rho(kind="put", **args) < 0.0


# plumbing

def test_norm_pdf_integrates_to_one_over_a_wide_grid():
    step = 0.001
    total = sum(norm_pdf(-10.0 + i * step) for i in range(20001)) * step
    assert total == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("fn", [delta, theta, rho])
def test_an_unknown_kind_is_rejected(fn):
    with pytest.raises(ValueError):
        fn(S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, kind="binary")


def test_all_greeks_agrees_with_the_individual_functions():
    args = dict(S0=110.0, K=100.0, T=0.75, r=0.04, sigma=0.25, q=0.01)
    bundle = all_greeks(kind="put", **args)
    no_q = {k: v for k, v in args.items() if k != "q"}
    assert bundle["price"] == pytest.approx(price(kind="put", **args))
    assert bundle["delta"] == pytest.approx(delta(kind="put", **args))
    assert bundle["gamma"] == pytest.approx(gamma(**no_q, q=args["q"]))
    assert bundle["vega"] == pytest.approx(vega(**no_q, q=args["q"]))
    assert bundle["theta"] == pytest.approx(theta(kind="put", **args))
    assert bundle["rho"] == pytest.approx(rho(kind="put", **args))


# the exported grid the web page reads

def test_the_exported_grid_still_matches_the_functions():
    """Catches a stale docs/greeks_data.js after the maths changes.

    The page holds no arithmetic of its own, so the only way it can be wrong is
    by shipping numbers from an older version of this module.
    """
    import json
    import os
    import re

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "greeks_data.js")
    if not os.path.exists(path):
        pytest.skip("no exported grid, run scripts/export_grid.py")

    with open(path) as f:
        raw = f.read()
    data = json.loads(re.sub(r"^window\.GREEKS_DATA\s*=\s*|;\s*$", "", raw.strip()))

    scale = {"price": 1.0, "delta": 1.0, "gamma": 1.0,
             "vega": 1 / 100.0, "theta": 1 / 365.0, "rho": 1 / 100.0}
    order = data["greeks"]

    # a spread of corners rather than the whole grid, which would be slow
    for kind in ("call", "put"):
        for vi in (0, 3, len(data["sigmas"]) - 1):
            for mi in (0, len(data["maturities"]) - 1):
                for si in (0, len(data["spots"]) // 2, len(data["spots"]) - 1):
                    expected = all_greeks(data["spots"][si], data["K"],
                                          data["maturities"][mi], data["r"],
                                          data["sigmas"][vi], kind, data["q"])
                    for gi, name in enumerate(order):
                        stored = data[kind][vi][mi][gi][si]
                        assert stored == pytest.approx(
                            round(expected[name] * scale[name], 6), abs=1e-9), \
                            f"{kind} {name} at spot {data['spots'][si]}"
