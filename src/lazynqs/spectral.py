"""Linearised learning curves from a spectral measure: pure functions of small arrays (no problem state, no compiled state).

The linearised frozen-kernel flow near the ground state is  d(delta)/d(tau) = -2 K B delta,  E - E0 = delta^T B delta,
with B = D (H - E0) D the VMC metric (D = diag psi*).  With the modes omega_i of M = B^1/2 K B^1/2 and the weights
c_i^2 of the start u0 = B^1/2 e0 (e0 = f(0) - log psi* = -log psi*) on them,

    E_lin(tau) = (1/N) sum_i c_i^2 exp(-4 omega_i tau),          q0 = sum_i c_i^2 = e0^T B e0.

The measure (omega_i, c_i^2) is either explicit (dense diagonalisation) or a Gauss quadrature: K B is self-adjoint in the
B inner product, and k Lanczos steps for K B in that inner product started from e0 give a tridiagonal matrix (diagonal alpha,
off-diagonal beta) whose eigenvalues theta_j (Ritz values) and squared first eigenvector components, times q0, are nodes
and weights of a k-point quadrature of the measure.

Times are in units of 1/omega_max (the largest mode carrying weight):  E_lin(t) = (1/N) sum_j W_j exp(-4 (theta_j/omega_max) t).
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal

# windows of tau * omega_max in which the slope of ln E_lin against ln tau is recorded with every run
WINDOWS = ((1e1, 1e2), (1e2, 1e3), (1e3, 1e4), (1e4, 1e5), (1e5, 1e6), (1e2, 1e4), (1e3, 1e5))
REACH_LEVELS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8)


def time_grid(tmax=1e6):
    """Logarithmic grid of tau * omega_max (50 points per decade) from 1 to one decade beyond tmax (at least 1e7)."""
    return 10**np.arange(0, 7.001 if tmax <= 1e6 else np.log10(tmax) + 1.001, .02)


def horizon_suffix(tmax):
    """File-name suffix of runs with a time horizon beyond 1e6: '.T8' for tmax = 1e8."""
    return '' if tmax <= 1e6 else f'.T{int(round(np.log10(tmax)))}'


def window_slope(t, e, lo, hi):
    """Exponent b of E ~ t^-b from a straight-line fit of ln E against ln t for lo <= t <= hi (nan with fewer than 4 points)."""
    m = (t >= lo) & (t <= hi) & (e > 0)
    return float(-np.polyfit(np.log(t[m]), np.log(e[m]), 1)[0]) if m.sum() >= 4 else float('nan')


def cumulative_power_grid(oo, p, lo=1e-5, hi=1e-1, points=41):
    """Cumulative target power P(omega) = sum_{omega_i < omega} p_i on a logarithmic grid of omega / omega_max."""
    g = np.logspace(np.log10(lo), np.log10(hi), points)
    return g, np.array([float(p[oo < x].sum()) for x in g])


def grid_beta(oo, p, floor=0.0, lo=1e-5, hi=1e-1):
    """Exponent beta of P(omega) ~ omega^beta: straight-line fit of log P on a 41-point logarithmic grid of
    omega / omega_max in [lo, hi], using the grid points with P above `floor` (nan with fewer than 4)."""
    g, Pg = cumulative_power_grid(oo, p, lo, hi)
    ok = Pg > floor
    return float(np.polyfit(np.log10(g[ok]), np.log10(Pg[ok]), 1)[0]) if ok.sum() >= 4 else float('nan')


def mode_beta(oo, p):
    """beta from a fit through the cumulative power at the modes themselves (omega / omega_max in [1e-5, 1e-1])."""
    order = np.argsort(oo)
    oo_s = oo[order]
    Pc = np.cumsum(p[order])
    win = (oo_s >= 1e-5) & (oo_s <= 1e-1) & (Pc > 0)
    return float(np.polyfit(np.log(oo_s[win]), np.log(Pc[win]), 1)[0]) if win.sum() >= 4 else float('nan')


def energy_curve(oo, w, taus, N):
    """E_lin(t) = sum_j w_j exp(-4 oo_j t) / N on the times `taus` (oo = omega / omega_max, t = tau * omega_max)."""
    return np.array([np.sum(w * np.exp(-4 * oo * t)) / N for t in taus])


def ritz(alpha, beta, k=None, driver='ql'):
    """Ritz values (ascending) and squared first eigenvector components of the leading k x k Lanczos tridiagonal.

    driver 'ql': implicit QL on the first row only (numba, O(k) memory; LAPACK stev if it fails to converge) -- used by the
    CPU runs and all analysis.  driver 'lapack': scipy eigh_tridiagonal with full eigenvectors (O(k^2) memory, k up to
    ~24 000) -- used on the GPU nodes, where numba is not installed."""
    k = len(alpha) if k is None else k
    a = np.ascontiguousarray(alpha[:k], dtype=float)
    b = np.ascontiguousarray(beta[:max(k - 1, 0)], dtype=float)
    if driver == 'lapack':
        d, V = eigh_tridiagonal(a, b)
        return d, V[0]**2
    if driver != 'ql':
        raise ValueError(driver)
    from .tridiag import gauss_tridiag
    d, z, ok = gauss_tridiag(a, b)
    if not ok:
        d, V = eigh_tridiagonal(a, b, lapack_driver='stev')
        z = V[0]
    order = np.argsort(d)
    return d[order], z[order]**2


def quadrature(alpha, beta, q0, k=None, driver='ql'):
    """Quadrature of the spectral measure from Lanczos coefficients: (theta, W, omega_max) with theta >= 0 ascending,
    W summing to q0, and omega_max the largest node carrying weight."""
    th, w = ritz(alpha, beta, k, driver)
    w = q0 * w
    th = np.clip(th, 0, None)
    return th, w, float(th[w > 1e-13 * q0].max())


def curve_from_coefficients(alpha, beta, q0, N, taus, k=None, om_max=None, driver='ql'):
    """E_lin on `taus` (units of 1/omega_max) from the first k Lanczos coefficients; returns (E_lin, omega_max).
    Passing om_max fixes the unit of time (to compare different k on the same axis)."""
    th, w, om = quadrature(alpha, beta, q0, k, driver)
    om_max = om if om_max is None else om_max
    return energy_curve(th / om_max, w, taus, N), om_max


def summarise(oo, w, q0, N, taus):
    """Summary of a curve from its spectral measure (oo = omega / omega_max, weights w summing to q0).

    Returns (meta, E_lin): meta holds q0, E_lin(0), beta (grid fit, all grid points with P > 0), beta_floor (grid points with
    P > 1e-10), beta_mode, the window slopes `fits`, the times at which E_lin has fallen to given fractions, and samples
    of P and E_lin."""
    p = w / q0
    El = energy_curve(oo, w, taus, N)
    E_start = q0 / N
    fits = {f'{lo:g}-{hi:g}': window_slope(taus, El, lo, hi) for lo, hi in WINDOWS}
    reach = {f'{lv:g}': (float(taus[np.argmax(El < lv * E_start)]) if np.any(El < lv * E_start) else None) for lv in REACH_LEVELS}
    _, Pg = cumulative_power_grid(oo, p)
    meta = dict(q0=float(q0), E_lin0=float(E_start), beta=grid_beta(oo, p / p.sum()), beta_floor=grid_beta(oo, p, floor=1e-10), beta_mode=mode_beta(oo, p),
                fits=fits, tau_reach_rel=reach, P_grid=Pg.tolist(), E_lin={f'{t:g}': float(e) for t, e in zip(taus[::50], El[::50])})
    return meta, El


def analyse_coefficients(alpha, beta, q0, N, taus=None, driver='ql'):
    """Curve and summary from Lanczos coefficients: (meta, E_lin) with meta as in `summarise` plus om_max."""
    taus = time_grid() if taus is None else taus
    th, w, om_max = quadrature(np.asarray(alpha), np.asarray(beta), q0, driver=driver)
    meta, El = summarise(th / om_max, w, q0, N, taus)
    return dict(om_max=om_max, **meta), El
