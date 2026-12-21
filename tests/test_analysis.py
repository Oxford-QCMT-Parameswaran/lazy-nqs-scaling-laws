"""Exponent extraction and size extrapolation on synthetic curves and on Lanczos runs written by lazynqs.lanczos."""
import numpy as np

from lazynqs import analysis, lanczos


def test_local_exponent_and_window_of_a_power_law():
    t = analysis.COMMON_GRID
    record = dict(tl=t, El=2.0 * t**-0.8)
    centres, b = analysis.local_exponent(t, record['El'])
    inside = (centres > 10) & (centres < 1e8) & np.isfinite(b)
    assert inside.sum() > 100 and np.allclose(b[inside], 0.8, atol=1e-10)
    assert abs(analysis.window(record, 1e2, 1e4) - 0.8) < 1e-10
    assert np.allclose(analysis.at_tau(record, (100., 1e4)), 0.8, atol=1e-10)


def test_window_is_nan_where_the_curve_is_not_valid():
    t = analysis.COMMON_GRID
    El = t**-1.0
    El[t > 3e3] = np.nan
    assert np.isnan(analysis.window(dict(tl=t, El=El), 1e2, 1e4))
    assert np.isfinite(analysis.window(dict(tl=t, El=El), 1e1, 1e3))


def test_size_fits_recover_the_limit():
    Ns = np.arange(12, 30, 2)
    f, values = analysis.usable_fits(Ns, 0.9 + 40.0 * Ns**-2.5)
    assert abs(f['power'] - 0.9) < 1e-3 and abs(f['power_p'] - 2.5) < 0.05
    f, values = analysis.usable_fits(Ns, 0.9 + 3.0 * np.exp(-Ns / 5.0))
    assert abs(f['expo'] - 0.9) < 1e-3 and abs(f['expo_xi'] - 5.0) < 0.05
    assert len(analysis.size_fits([14, 16, 18], [1.0, 1.1, 1.2])) == 2      # fewer than 4 sizes: no fit


def test_aitken():
    Ns = [20, 22, 24, 26]
    assert abs(analysis.aitken(Ns, np.array([1 + 0.5**k for k in range(4)])) - 1) < 1e-12
    assert analysis.aitken(Ns, np.array([1.0, 1.2, 1.1, 1.3])) is None      # not monotonic


def test_load_stored_runs(tmp_path):
    """Loading keeps one record per size, with a valid range and nan beyond it."""
    subset = tmp_path / 'lanczos_cpu'
    for N in (10, 12):
        lanczos.run('tfim', N, [1.0], ['h4_poly3_relu'], subset, kmax=2000, threads=2, log=lambda s: None)
    D = analysis.load([subset], tmp_path / 'cache')
    R = D[('tfim', 1.0, 'h4_poly3_relu')]
    assert sorted(R) == [10, 12]
    for d in R.values():
        assert d['tau_valid'] >= 1e6 and not d['partial'] and not d['gpu']
        assert np.all(np.isnan(d['El'][d['tl'] > d['tau_valid']]))
        assert abs(analysis.window(d, 1e2, 1e4) - d['fits']['100-10000']) < 1e-6
    again = analysis.load([subset], tmp_path / 'cache')      # second call reads the cache
    assert np.array_equal(again[('tfim', 1.0, 'h4_poly3_relu')][12]['El'], R[12]['El'], equal_nan=True)
