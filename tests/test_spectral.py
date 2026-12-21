"""Pure functions of the spectral measure and of Lanczos coefficients."""
import numpy as np
import pytest

from lazynqs import spectral


def lanczos_of_diagonal(d, v, k):
    """Plain Lanczos coefficients of diag(d) started from v (full reorthogonalisation)."""
    Q = [v / np.linalg.norm(v)]
    al, be = [], []
    for j in range(k):
        w = d * Q[-1]
        al.append(float(Q[-1] @ w))
        for q in Q:
            w -= (q @ w) * q
        be.append(float(np.linalg.norm(w)))
        Q.append(w / be[-1])
    return np.array(al), np.array(be)


def test_time_grid():
    t = spectral.time_grid()
    assert t[0] == 1 and np.isclose(t[-1], 1e7) and len(t) == 351
    assert np.isclose(spectral.time_grid(1e8)[-1], 1e9)
    assert spectral.horizon_suffix(1e6) == '' and spectral.horizon_suffix(1e8) == '.T8'


def test_window_slope_of_power_law():
    t = spectral.time_grid()
    assert abs(spectral.window_slope(t, 3.0 * t**-1.37, 1e2, 1e4) - 1.37) < 1e-12


def test_quadrature_is_exact_for_few_modes():
    rng = np.random.default_rng(0)
    d = np.sort(rng.uniform(0.01, 1, 6))
    v = rng.normal(size=6)
    al, be = lanczos_of_diagonal(d, v, 6)
    for driver in ('ql', 'lapack'):
        th, w, om_max = spectral.quadrature(al, be, q0=float(v @ v), driver=driver)
        assert np.allclose(th, d, atol=1e-12) and np.allclose(w, v**2, atol=1e-12) and np.isclose(om_max, d[-1])
    taus = np.array([0., 1., 10.])
    El, om = spectral.curve_from_coefficients(al, be, float(v @ v), 4, taus)
    assert np.allclose(El, [np.sum(v**2 * np.exp(-4 * d / d[-1] * t)) / 4 for t in taus], rtol=1e-11)


def test_drivers_agree():
    rng = np.random.default_rng(1)
    d = rng.uniform(0, 1, 400)**3
    al, be = lanczos_of_diagonal(d, rng.normal(size=400), 120)
    a, wa = spectral.ritz(al, be, driver='ql')
    b, wb = spectral.ritz(al, be, driver='lapack')
    assert np.allclose(a, b, atol=1e-13) and np.allclose(wa, wb, atol=1e-12)
    with pytest.raises(ValueError):
        spectral.ritz(al, be, driver='other')


def test_power_law_spectrum_gives_power_law_decay():
    """P(omega) ~ omega^beta  =>  E(tau) ~ tau^-beta, and the grid fit of beta recovers it."""
    beta = 1.3
    oo = np.logspace(-9, 0, 4000)
    P = oo**beta
    p = np.diff(np.r_[0, P])
    meta, El = spectral.summarise(oo, p, 1.0, 1, spectral.time_grid())
    assert abs(meta['beta_floor'] - beta) < 0.01 and abs(meta['beta'] - beta) < 0.01 and abs(meta['beta_mode'] - beta) < 0.01
    assert abs(meta['fits']['100-10000'] - beta) < 0.01
