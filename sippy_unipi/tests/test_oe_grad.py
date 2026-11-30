"""Tests for the gradient-based OE identification"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.signal import lfilter

from sippy_unipi import system_identification
from sippy_unipi.io_grad import (
    _fit_oe,
    _levinson,
    _reflection_from_den,
    _residual_and_jacobian,
)


def _simulate_oe(u, numerator, denominator, theta=0):
    """Simulate a SISO/MISO OE model with an input delay."""
    u = np.atleast_2d(u)
    if u.shape[0] == 1 and u.shape[1] > 1:
        u = u.T
    numerator = np.atleast_2d(numerator)
    w = np.zeros(u.shape[0])
    for j in range(u.shape[1]):
        b = np.r_[np.zeros(theta + 1), numerator[j]]
        w += lfilter(b, [1.0], u[:, j])
    return lfilter([1.0], denominator, w)


def test_levinson_roundtrip():
    denominator = np.array([1.0, -1.2, 0.5, 0.1])
    reflection = _reflection_from_den(denominator)
    assert np.all(np.abs(reflection) < 1.0)
    assert_allclose(_levinson(reflection), denominator)
    assert np.max(np.abs(np.roots(denominator))) < 1.0


@pytest.mark.parametrize("stab_cons", [False, True])
def test_jacobian_matches_finite_differences(stab_cons):
    rng = np.random.default_rng(0)
    n = 100
    u = rng.normal(size=(n, 2))
    y = rng.normal(size=n)
    nb = np.array([2, 1])
    nf = 2
    theta = np.array([1, 0])
    x = 0.1 * rng.normal(size=int(np.sum(nb)) + nf)

    _, jacobian = _residual_and_jacobian(x, u, y, nb, nf, theta, stab_cons)
    numeric = np.zeros_like(jacobian)
    eps = 1e-6
    for k in range(x.size):
        xp = x.copy()
        xm = x.copy()
        xp[k] += eps
        xm[k] -= eps
        residual_p = _residual_and_jacobian(
            xp, u, y, nb, nf, theta, stab_cons
        )[0]
        residual_m = _residual_and_jacobian(
            xm, u, y, nb, nf, theta, stab_cons
        )[0]
        numeric[:, k] = (residual_p - residual_m) / (2 * eps)

    assert_allclose(jacobian, numeric, rtol=1e-5, atol=1e-5)


def test_fit_oe_recovers_model_and_respects_margin():
    rng = np.random.default_rng(1)
    n = 1500
    u = rng.normal(size=(n, 2))
    numerator = np.array([[0.4, -0.15], [0.2, 0.05]])
    denominator = np.array([1.0, -0.7, 0.15])
    y = _simulate_oe(u, numerator, denominator, theta=0)
    y += 0.01 * rng.normal(size=n)

    fitted_num, fitted_den, y_id, result = _fit_oe(
        u,
        y,
        np.array([2, 2]),
        2,
        np.array([0, 0]),
        max_iterations=100,
        stab_cons=True,
        stab_marg=0.95,
    )

    assert result.success
    assert np.max(np.abs(np.roots(fitted_den))) <= 0.95 + 1e-9
    assert np.linalg.norm(y_id - y) / np.linalg.norm(y) < 0.05
    assert np.allclose(
        fitted_num[:, :2],
        numerator,
        atol=0.1,
    )


@pytest.mark.parametrize("stab_cons", [False, True])
def test_fixed_siso_system_identification(stab_cons):
    rng = np.random.default_rng(2)
    n = 1200
    u = rng.normal(size=n)
    numerator = np.array([0.4, -0.1, 0.05])
    denominator = np.array([1.0, -0.8, 0.2])
    theta = 2
    y = _simulate_oe(u, numerator, denominator, theta=theta)
    y += 0.01 * rng.normal(size=n)

    model = system_identification(
        y,
        u,
        "OE",
        OE_orders=[3, 2, theta],
        OE_mod="GRAD",
        centering="None",
        stab_cons=stab_cons,
        max_iterations=100,
    )

    nrmse = np.linalg.norm(model.Yid.ravel() - y) / np.linalg.norm(y)
    assert nrmse < 0.05
    assert np.allclose(model.NUMERATOR[0][0][:theta], 0.0)
    assert_allclose(model.NUMERATOR[0][0][theta:], numerator, atol=0.05)
    if stab_cons:
        assert np.max(np.abs(np.roots(model.DENOMINATOR[0][0]))) < 1.0


def test_fixed_mimo_system_identification():
    rng = np.random.default_rng(3)
    n = 1200
    u = rng.normal(size=(2, n))
    denominator = np.array([1.0, -0.6, 0.15])
    numerators = np.array(
        [
            [[0.5, -0.2, 0.1], [0.2, 0.05, -0.02]],
            [[-0.1, 0.3, 0.05], [0.25, -0.1, 0.08]],
        ]
    )
    y = np.zeros((2, n))
    for i in range(2):
        for j in range(2):
            y[i] += _simulate_oe(u[j], numerators[i, j], denominator, theta=1)
    y += 0.01 * rng.normal(size=y.shape)

    model = system_identification(
        y,
        u,
        "OE",
        OE_orders=[3, 2, 1],
        OE_mod="GRAD",
        centering="None",
        stab_cons=True,
        max_iterations=100,
    )

    assert np.shape(model.NUMERATOR) == (2, 2, 4)
    assert np.shape(model.DENOMINATOR) == (2, 2, 5)
    assert_allclose(
        np.asarray(model.NUMERATOR)[:, :, 1:],
        numerators,
        atol=0.03,
    )
    for i in range(2):
        nrmse = np.linalg.norm(model.Yid[i] - y[i]) / np.linalg.norm(y[i])
        assert nrmse < 0.05
        assert np.max(np.abs(np.roots(model.DENOMINATOR[i][0]))) < 1.0


def test_ic_order_selection():
    rng = np.random.default_rng(4)
    n = 400
    u = rng.normal(size=n)
    numerator = np.array([0.7, -0.3, 0.1])
    denominator = np.array([1.0, -0.7, 0.2])
    y = _simulate_oe(u, numerator, denominator, theta=1)
    y += 0.02 * rng.normal(size=n)

    model = system_identification(
        y,
        u,
        "OE",
        IC="BIC",
        nb_ord=[2, 3],
        nf_ord=[1, 2],
        delays=[0, 1],
        OE_mod="GRAD",
        centering="None",
        stab_cons=True,
        max_iterations=40,
    )

    assert model.Yid.shape == (1, n)
    assert int(model.nb) >= 2
    assert int(model.nf) >= 1
    den = np.asarray(model.DENOMINATOR).ravel()
    assert np.max(np.abs(np.roots(den))) < 1.0


def test_fir_mode():
    rng = np.random.default_rng(5)
    n = 600
    u = rng.normal(size=n)
    numerator = np.array([0.5, -0.2, 0.1])
    theta = 1
    y = _simulate_oe(u, numerator, np.array([1.0]), theta=theta)
    y += 0.01 * rng.normal(size=n)

    model = system_identification(
        y,
        u,
        "OE",
        OE_orders=[3, 0, theta],
        OE_mod="GRAD",
        centering="None",
        stab_cons=True,
        max_iterations=40,
    )

    nrmse = np.linalg.norm(model.Yid.ravel() - y) / np.linalg.norm(y)
    assert nrmse < 0.05
    assert_allclose(model.NUMERATOR[0][0][theta:], numerator, atol=0.05)


def _identify_with_all_oe_solvers(y, u, orders, max_iterations=300):
    models = {}
    for oe_mod in ("OPT", "GRAD", "RLLS"):
        models[oe_mod] = system_identification(
            y,
            u,
            "OE",
            OE_orders=orders,
            OE_mod=oe_mod,
            centering="None",
            max_iterations=max_iterations,
        )
    return models


def test_grad_matches_opt_and_rlls_siso():
    """Noise-free SISO example: GRAD, OPT and RLLS identify the same system."""
    rng = np.random.default_rng(7)
    n = 600
    u = rng.normal(size=n)
    numerator = np.array([0.5, -0.2, 0.1])
    denominator = np.array([1.0, -0.8, 0.2])
    theta = 1
    y = _simulate_oe(u, numerator, denominator, theta=theta)

    models = _identify_with_all_oe_solvers(y, u, [3, 2, theta])

    y_norm = np.linalg.norm(y)
    for oe_mod, fit_tol in (("OPT", 1e-6), ("GRAD", 1e-8), ("RLLS", 5e-3)):
        yid = np.asarray(models[oe_mod].Yid, dtype=float).ravel()
        nrmse = np.linalg.norm(yid - y) / y_norm
        assert nrmse < fit_tol, f"{oe_mod}: NRMSE={nrmse:.2e}"

    grad_num = np.asarray(models["GRAD"].NUMERATOR, dtype=float).ravel()
    grad_den = np.asarray(models["GRAD"].DENOMINATOR, dtype=float).ravel()
    assert_allclose(grad_num[theta : theta + 3], numerator, atol=1e-6)
    assert_allclose(grad_den[:3], denominator, atol=1e-6)
    for oe_mod in ("OPT", "RLLS"):
        num = np.asarray(models[oe_mod].NUMERATOR, dtype=float).ravel()
        den = np.asarray(models[oe_mod].DENOMINATOR, dtype=float).ravel()
        tol = 1e-6 if oe_mod == "OPT" else 5e-3
        assert_allclose(num, grad_num, atol=tol)
        assert_allclose(den, grad_den, atol=tol)


def test_grad_matches_opt_and_rlls_mimo():
    """Noise-free MIMO example: GRAD, OPT and RLLS identify the same system."""
    rng = np.random.default_rng(8)
    n = 600
    u = rng.normal(size=(2, n))
    denominator = np.array([1.0, -0.6, 0.15])
    numerators = np.array(
        [[[0.5, -0.2], [0.2, 0.05]], [[-0.1, 0.3], [0.25, -0.1]]]
    )
    y = np.zeros((2, n))
    for i in range(2):
        for j in range(2):
            y[i] += _simulate_oe(u[j], numerators[i, j], denominator, theta=1)

    models = _identify_with_all_oe_solvers(y, u, [2, 2, 1])

    y_norm = np.linalg.norm(y, axis=1)
    for oe_mod, fit_tol in (("OPT", 1e-6), ("GRAD", 1e-8), ("RLLS", 5e-3)):
        yid = np.asarray(models[oe_mod].Yid, dtype=float)
        for i in range(2):
            nrmse = np.linalg.norm(yid[i] - y[i]) / y_norm[i]
            assert nrmse < fit_tol, f"{oe_mod} out {i}: NRMSE={nrmse:.2e}"

    grad_num = np.asarray(models["GRAD"].NUMERATOR, dtype=float)
    grad_den = np.asarray(models["GRAD"].DENOMINATOR, dtype=float)
    for i in range(2):
        for j in range(2):
            assert_allclose(grad_num[i][j][1:3], numerators[i, j], atol=1e-6)
            assert_allclose(grad_den[i][j][:3], denominator, atol=1e-6)
    for oe_mod in ("OPT", "RLLS"):
        num = np.asarray(models[oe_mod].NUMERATOR, dtype=float)
        den = np.asarray(models[oe_mod].DENOMINATOR, dtype=float)
        tol = 1e-6 if oe_mod == "OPT" else 5e-3
        assert_allclose(num, grad_num, atol=tol)
        assert_allclose(den, grad_den, atol=tol)
