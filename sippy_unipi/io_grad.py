"""Gradient-based Output-Error (OE) identification.

This module implements OE identification by minimizing the simulation error
directly with :func:`scipy.optimize.least_squares`.  In contrast to the
optimization-based ``OPT`` mode, which builds a multiple-shooting NLP with one
optimization variable per sample, here the optimization variables are only the
transfer-function coefficients.  This keeps the problem small even for long
time series.

The denominator can be parameterized in two ways:

* ``stab_cons=True``: reflection coefficients mapped to a stable denominator
  through the Levinson recursion.  Stability (with an optional margin) is
  guaranteed by construction.
* ``stab_cons=False``: the denominator coefficients are optimized directly,
  matching the semantics of SIPPY's other optimization-based methods.

The resulting model has the usual OE form

    y(k) = B(q) / F(q) * u(k) + e(k)
"""

import sys
from itertools import product

import control.matlab as cnt
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

from .functionset import information_criterion


def _input_lag_matrix(u, nb, theta):
    """Build per-input regressors with individual orders and delays."""
    n, m = u.shape
    total = int(np.sum(nb))
    out = np.zeros((n, total))
    col = 0
    for j in range(m):
        for lag in range(nb[j]):
            start = theta[j] + lag + 1
            if start < n:
                out[start:, col] = u[: n - start, j]
            col += 1
    return out


def _fir_ls(u, y, nb, theta):
    """Ordinary least-squares FIR estimate with ``nb`` taps per input."""
    x = _input_lag_matrix(u, nb, theta)
    start = max(int(np.max(nb + theta)), 1)
    coef, *_ = np.linalg.lstsq(x[start:], y[start:], rcond=None)
    return coef


def _arx_ls(u, y, nb, nf, theta):
    """Equation-error ARX estimate, used only as an optional initialization."""
    regressors = [_input_lag_matrix(u, nb, theta)]
    if nf:
        regressors.insert(
            0, _input_lag_matrix(y[:, None], np.array([nf]), np.array([1]))
        )
    x = np.hstack(regressors)
    start = max(int(np.max(nb + theta)), nf, 1)
    coef, *_ = np.linalg.lstsq(x[start:], y[start:], rcond=None)
    denominator = np.r_[1.0, -coef[:nf]]
    numerator = coef[nf:]
    return numerator, denominator


def _levinson(reflection):
    """Convert reflection coefficients to a monic all-pole denominator."""
    denominator = np.array([1.0])
    for i, k in enumerate(reflection):
        order = i + 1
        updated = np.r_[denominator, 0.0]
        for j in range(1, order):
            updated[j] = denominator[j] + k * denominator[order - j]
        updated[order] = k
        denominator = updated
    return denominator


def _reflection_from_den(denominator):
    """Inverse Levinson: monic denominator -> reflection coefficients."""
    q = len(denominator) - 1
    a = np.asarray(denominator[1:], dtype=float).copy()
    reflection = np.zeros(q)
    for i in range(q, 0, -1):
        k = a[i - 1]
        reflection[i - 1] = k
        if i > 1:
            scale = 1.0 - k * k
            if abs(scale) < 1e-15:
                raise ValueError("denominator lies on the stability boundary")
            previous = np.zeros(i - 1)
            for j in range(1, i):
                previous[j - 1] = (a[j - 1] - k * a[i - j - 1]) / scale
            a[: i - 1] = previous
    return reflection


def _simulate_coeffs(u, numerators, denominator):
    """Simulate ``sum_j B_j(q)/F(q) u_j`` without noise feedback."""
    w = np.zeros(len(u))
    for j in range(u.shape[1]):
        w += lfilter(np.r_[0.0, numerators[j]], [1.0], u[:, j])
    return lfilter([1.0], denominator, w)


def _jacobian_den_wrt_reflection(reflection, eps=1e-7):
    """Finite-difference Jacobian of the denominator w.r.t. reflections."""
    q = len(reflection)
    base = _levinson(reflection)[1:]
    jac = np.zeros((q, q))
    for i in range(q):
        shifted = reflection.copy()
        shifted[i] += eps
        jac[:, i] = (_levinson(shifted)[1:] - base) / eps
    return jac


def _full_numerators(b_flat, nb, theta):
    """Expand flat per-input numerator coefficients to SIPPY's delay layout."""
    m = len(nb)
    b_len = int(np.max(nb + theta)) if m else 0
    numerators = np.zeros((m, b_len))
    col = 0
    for j in range(m):
        numerators[j, theta[j] : theta[j] + nb[j]] = b_flat[col : col + nb[j]]
        col += nb[j]
    return numerators


def _unpack(x, nb, nf, theta, stab_cons, radius):
    """Map optimization variables to numerator and denominator coefficients."""
    n_b = int(np.sum(nb))
    numerators = _full_numerators(x[:n_b], nb, theta)

    reflection = None
    if nf:
        if stab_cons:
            reflection = np.tanh(x[n_b:])
            denominator = _levinson(reflection)
            denominator = denominator * radius ** np.arange(nf + 1)
        else:
            denominator = np.r_[1.0, x[n_b:]]
    else:
        denominator = np.array([1.0])
    return numerators, denominator, reflection


def _residual_and_jacobian(
    x, u, y, nb, nf, theta, stab_cons=False, radius=1.0
):
    """Return simulation-error residual and its analytic Jacobian."""
    m = u.shape[1]
    n = len(y)
    n_b = int(np.sum(nb))
    numerators, denominator, reflection = _unpack(
        x, nb, nf, theta, stab_cons, radius
    )
    y_hat = _simulate_coeffs(u, numerators, denominator)
    residual = y_hat - y

    jac = np.zeros((n, n_b + nf))
    col = 0
    for j in range(m):
        filtered_u = lfilter([1.0], denominator, u[:, j])
        for lag in range(nb[j]):
            shift = theta[j] + lag + 1
            if shift < n:
                jac[shift:, col] = filtered_u[: n - shift]
            col += 1

    if nf:
        filtered_y = lfilter([1.0], denominator, y_hat)
        jac_f = np.zeros((n, nf))
        for lag in range(1, nf + 1):
            if lag < n:
                jac_f[lag:, lag - 1] = -filtered_y[: n - lag]

        if stab_cons:
            df_dk = _jacobian_den_wrt_reflection(reflection)
            scale = radius ** np.arange(1, nf + 1)
            dk_dz = 1.0 - reflection**2
            jac[:, n_b:] = jac_f @ (scale[:, None] * df_dk * dk_dz[None, :])
        else:
            jac[:, n_b:] = jac_f
    return residual, jac


def _initial_guess(u, y, nb, nf, theta, stab_cons):
    """Build an FIR- or ARX-based initial guess for the OE optimization."""
    numerator = _fir_ls(u, y, nb, theta)
    denominator = np.ones(nf + 1)

    if nf:
        numerator_arx, denominator_arx = _arx_ls(u, y, nb, nf, theta)
        roots = np.roots(denominator_arx)
        try:
            reflection = (
                _reflection_from_den(denominator_arx)
                if len(roots) == 0 or np.max(np.abs(roots)) < 1.0
                else None
            )
        except ValueError:
            reflection = None

        if reflection is not None and np.all(np.abs(reflection) < 1.0):
            numerators_fir = _full_numerators(numerator, nb, theta)
            numerators_arx = _full_numerators(numerator_arx, nb, theta)
            error_fir = np.linalg.norm(
                _simulate_coeffs(u, numerators_fir, [1.0]) - y
            )
            error_arx = np.linalg.norm(
                _simulate_coeffs(u, numerators_arx, denominator_arx) - y
            )
            if error_arx < error_fir:
                numerator = numerator_arx
                denominator = denominator_arx
                reflection_init = reflection
            else:
                reflection_init = None
        else:
            reflection_init = None

        if stab_cons:
            if reflection_init is None:
                reflection_init = np.zeros(nf)
            x_f = np.arctanh(np.clip(reflection_init, -0.9999, 0.9999))
        else:
            x_f = denominator[1:]
    else:
        x_f = np.zeros(0)
    return np.r_[numerator, x_f]


def _fit_oe(
    u,
    y,
    nb,
    nf,
    theta,
    max_iterations=200,
    stab_cons=False,
    stab_marg=1.0,
):
    """Fit an OE model by minimizing the simulation error.

    Parameters
    ----------
    u : ndarray
        Input data with shape ``(samples, inputs)``.
    y : ndarray
        Output data with shape ``(samples,)``.
    nb : ndarray
        Numerator order for each input.
    nf : int
        Common denominator order.
    theta : ndarray
        Input delay for each input.
    max_iterations : int
        Maximum number of function evaluations passed to ``least_squares``.
    stab_cons : bool
        If True, parameterize the denominator by reflection coefficients so
        that the identified model is stable by construction.
    stab_marg : float
        Stability margin used when ``stab_cons`` is True.  Values larger than
        one are treated as the unit circle.
    """
    u = np.asarray(u, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    m = u.shape[1]
    nb = np.asarray(nb, dtype=int).ravel()
    theta = np.asarray(theta, dtype=int).ravel()
    nf = int(nf)

    if nb.size != m or theta.size != m:
        raise ValueError("nb and theta must have one entry per input")
    if m == 0:
        raise ValueError("at least one input is required")
    if np.any(nb < 0) or np.any(theta < 0):
        raise ValueError("nb and theta must be non-negative")
    if int(np.sum(nb)) == 0:
        raise ValueError("at least one numerator coefficient is required")
    if len(y) != u.shape[0]:
        raise ValueError("input and output lengths must match")
    if nf < 0:
        raise ValueError("nf must be non-negative")

    n_b = int(np.sum(nb))
    radius = 1.0
    if stab_cons and stab_marg < 1.0:
        radius = max(float(stab_marg), 1e-6)

    x0 = _initial_guess(u, y, nb, nf, theta, stab_cons)

    def residual(x):
        return _residual_and_jacobian(
            x, u, y, nb, nf, theta, stab_cons, radius
        )[0]

    def jacobian(x):
        return _residual_and_jacobian(
            x, u, y, nb, nf, theta, stab_cons, radius
        )[1]

    if stab_cons and nf:
        lower = np.r_[np.full(n_b, -np.inf), np.full(nf, -6.0)]
        upper = np.r_[np.full(n_b, np.inf), np.full(nf, 6.0)]
        bounds = (lower, upper)
    else:
        bounds = (-np.inf, np.inf)

    result = least_squares(
        residual,
        x0,
        jac=jacobian,
        method="trf",
        bounds=bounds,
        max_nfev=max(1, int(max_iterations)),
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10,
    )
    numerators, denominator, _ = _unpack(
        result.x, nb, nf, theta, stab_cons, radius
    )
    y_id = _simulate_coeffs(u, numerators, denominator)
    return numerators, denominator, y_id, result


def select_order_GEN(
    id_method,
    y,
    u,
    ystd,
    ustd,
    tsample=1.0,
    na_ord=[0, 5],
    nb_ord=[1, 5],
    nc_ord=[0, 5],
    nd_ord=[0, 5],
    nf_ord=[0, 5],
    delays=[0, 5],
    method="AIC",
    max_iterations=200,
    st_m=1.0,
    st_c=False,
):
    """Select OE orders with an information criterion (SISO).

    This mirrors :func:`io_opt.select_order_GEN` but uses the gradient-based
    fitter from this module.
    """
    na_min, na_max = min(na_ord), max(na_ord) + 1
    nb_min, nb_max = min(nb_ord), max(nb_ord) + 1
    nc_min, nc_max = min(nc_ord), max(nc_ord) + 1
    nd_min, nd_max = min(nd_ord), max(nd_ord) + 1
    nf_min, nf_max = min(nf_ord), max(nf_ord) + 1
    theta_min, theta_max = min(delays), max(delays) + 1

    sum_ords = np.sum(
        [
            na_min,
            na_max,
            nb_min,
            nb_max,
            nc_min,
            nc_max,
            nd_min,
            nd_max,
            nf_min,
            nf_max,
            theta_min,
            theta_max,
        ]
    )
    valid_orders = (
        (
            np.issubdtype(np.asarray(sum_ords).dtype, np.signedinteger)
            or np.issubdtype(np.asarray(sum_ords).dtype, np.unsignedinteger)
        )
        and na_min >= 0
        and nb_min > 0
        and nc_min >= 0
        and nd_min >= 0
        and nf_min >= 0
        and theta_min >= 0
    )
    if not valid_orders:
        sys.exit(
            "Error! na, nc, nd, nf, theta must be positive integers, "
            "nb must be strictly positive integer"
        )
    if y.size != u.size:
        sys.exit("Error! y and u must have the same length")

    IC_old = np.inf
    na_best = nb_best = nc_best = nd_best = nf_best = theta_best = None
    order_ranges = [
        range(na_min, na_max),
        range(nb_min, nb_max),
        range(nc_min, nc_max),
        range(nd_min, nd_max),
        range(nf_min, nf_max),
        range(theta_min, theta_max),
    ]
    for i_a, i_b, i_c, i_d, i_f, i_t in product(*order_ranges):
        _, _, _, _, Vn, _, _ = GEN_MISO_id(
            id_method,
            y,
            u,
            ystd,
            ustd,
            i_a,
            np.array([i_b]),
            i_c,
            i_d,
            i_f,
            np.array([i_t]),
            max_iterations,
            st_m,
            st_c,
        )
        criterion = information_criterion(
            i_a + i_b + i_c + i_d + i_f,
            y.size - max(i_a, i_b + i_t, i_c, i_d, i_f),
            Vn * 2,
            method,
        )
        if criterion < IC_old:
            na_best = i_a
            nb_best = i_b
            nc_best = i_c
            nd_best = i_d
            nf_best = i_f
            theta_best = i_t
            IC_old = criterion

    print(
        "suggested orders are: Na=",
        na_best,
        "; Nb=",
        nb_best,
        "; Nc=",
        nc_best,
        "; Nd=",
        nd_best,
        "; Nf=",
        nf_best,
        "; Delay: ",
        theta_best,
    )

    DEN, NUM, _, _, Vn, y_id, _ = GEN_MISO_id(
        id_method,
        y,
        u,
        ystd,
        ustd,
        na_best,
        np.array([nb_best]),
        nc_best,
        nd_best,
        nf_best,
        np.array([theta_best]),
        max_iterations,
        st_m,
        st_c,
    )
    NUM = NUM[0]
    DEN = DEN[0]
    Y_id = np.atleast_2d(y_id)

    G = cnt.tf(NUM, DEN, tsample)
    H = cnt.tf(1.0, 1.0, tsample)

    if max(np.abs(cnt.poles(G))) > 1.0:
        print("Warning: One of the identified systems is not stable")

    return (
        na_best,
        nb_best,
        nc_best,
        nd_best,
        nf_best,
        theta_best,
        G,
        H,
        NUM,
        DEN,
        Vn,
        Y_id,
    )


def GEN_MISO_id(
    id_method,
    y,
    u,
    ystd,
    ustd,
    na,
    nb,
    nc,
    nd,
    nf,
    theta,
    max_iterations,
    st_m,
    st_c,
):
    """Gradient-based OE identification for one output and several inputs."""
    if id_method != "OE":
        raise ValueError("io_grad supports only the OE model structure")
    if int(na) or int(nc) or int(nd):
        raise ValueError("OE requires na=nc=nd=0")

    y = np.asarray(y, dtype=float).ravel()
    u = np.atleast_2d(np.asarray(u, dtype=float))
    ylength = y.size
    nb = np.asarray(nb, dtype=int).ravel()
    theta = np.asarray(theta, dtype=int).ravel()
    nf = int(nf)
    ustd = np.asarray(ustd, dtype=float).ravel()
    ystd = float(np.asarray(ystd).ravel()[0])

    numerators, denominator, y_id, _ = _fit_oe(
        u.T, y, nb, nf, theta, max_iterations, st_c, st_m
    )

    udim = u.shape[0]
    val_g = max(int(np.max(nb + theta)), nf)
    NUM = np.zeros((udim, val_g))
    DEN = np.zeros((udim, val_g + 1))
    for j in range(udim):
        NUM[j, theta[j] : theta[j] + nb[j]] = (
            numerators[j, theta[j] : theta[j] + nb[j]] * ystd / ustd[j]
        )
        DEN[j, : nf + 1] = denominator

    NUMH = np.ones((1, 1))
    DENH = np.ones((1, 1))
    Vn = (np.linalg.norm(y_id - y, 2) ** 2) / (2 * ylength)
    Reached_max = False
    return DEN, NUM, NUMH, DENH, Vn, y_id * ystd, Reached_max


def GEN_MIMO_id(
    id_method,
    y,
    u,
    ystd,
    ustd,
    na,
    nb,
    nc,
    nd,
    nf,
    theta,
    tsample,
    max_iterations,
    st_m,
    st_c,
):
    """Gradient-based OE identification in MIMO form (MISO per output)."""
    na = np.asarray(na, dtype=int).ravel()
    nb = np.asarray(nb, dtype=int)
    nc = np.asarray(nc, dtype=int).ravel()
    nd = np.asarray(nd, dtype=int).ravel()
    nf = np.asarray(nf, dtype=int).ravel()
    theta = np.asarray(theta, dtype=int)
    y = np.atleast_2d(np.asarray(y, dtype=float))
    u = np.atleast_2d(np.asarray(u, dtype=float))
    ystd = np.asarray(ystd, dtype=float)
    ustd = np.asarray(ustd, dtype=float)

    ydim, ylength = y.shape
    udim, ulength = u.shape
    if (
        ydim != na.size
        or ydim != nc.size
        or ydim != nd.size
        or ydim != nf.size
    ):
        raise ValueError("na, nc, nd and nf must have one entry per output")
    if nb.shape != (ydim, udim) or theta.shape != (ydim, udim):
        raise ValueError("nb and theta must have shape (outputs, inputs)")
    if ulength != ylength:
        raise ValueError("input and output lengths must match")

    Vn_tot = 0.0
    NUMERATOR = []
    DENOMINATOR = []
    DENOMINATOR_H = []
    NUMERATOR_H = []
    Y_id = np.zeros((ydim, ylength))
    for i in range(ydim):
        DEN, NUM, NUMH, DENH, Vn, y_id, _ = GEN_MISO_id(
            id_method,
            y[i, :],
            u,
            ystd[i],
            ustd,
            na[i],
            nb[i, :],
            nc[i],
            nd[i],
            nf[i],
            theta[i, :],
            max_iterations,
            st_m,
            st_c,
        )
        DENOMINATOR.append(DEN.tolist())
        NUMERATOR.append(NUM.tolist())
        NUMERATOR_H.append(NUMH.tolist())
        DENOMINATOR_H.append(DENH.tolist())
        Vn_tot += Vn
        Y_id[i, :] = y_id

    G = cnt.tf(NUMERATOR, DENOMINATOR, tsample)
    H = cnt.tf(NUMERATOR_H, DENOMINATOR_H, tsample)

    if max(np.abs(cnt.poles(G))) > 1.0:
        print("Warning: One of the identified systems is not stable")

    return (
        DENOMINATOR,
        NUMERATOR,
        DENOMINATOR_H,
        NUMERATOR_H,
        G,
        H,
        Vn_tot,
        Y_id,
    )
