"""Analysis of stored Lanczos runs: curves on a common time grid, exponents, power spectrum and size extrapolation.

A run is a pair <problem>/<kernel>.json + .npz written by lazynqs.lanczos or lazynqs.gpu.  All exponents are
recomputed here from the stored Lanczos coefficients (al, be), so they do not depend on the time grid of the run.
"""
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from . import spectral

COMMON_GRID = 10**np.arange(0, 9.001, .02)      # tau * omega_max; each curve is valid up to its own tau_valid
AGREE_TOL = 0.03                                 # two sizes "agree" if their local exponents differ by less than this
FIXED_TAUS = (10., 30., 100., 300., 1e3, 3e3, 1e4, 3e4, 1e5)
WINDOWS = ((10, 1e3), (1e2, 1e4), (1e3, 1e5), (10, 1e5))


# ---------------------------------------------------------------- loading
def load(sources, cache_dir, include_partial=True):
    """All runs in the folders `sources` (in order), as D[(model, par, kernel)][N] = record.

    A record is the stored summary plus El on COMMON_GRID, tau_valid, npz (path), partial and gpu flags.  tau_valid is the range
    in which E_lin is converged in the Lanczos order: the curves from k and from 0.7 k steps agree to 1 %; later times are
    set to nan.  Per (problem, kernel, N) the file with the longest valid range is kept (longer horizons are files
    <kernel>.T8.json; a source listed earlier wins ties).  Stage results of unfinished runs (<kernel>.partial.json) are used
    only where no final file exists.  Curves are cached in cache_dir, keyed by the modification time of the npz file."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    D = {}
    for source in map(Path, sources):
        for path in sorted(source.glob('*/*.json')):
            if path.name.endswith('.partial.json') and (not include_partial or (path.parent / path.name.replace('.partial.json', '.json')).exists()):
                continue
            npz = path.with_suffix('.npz')
            if not npz.exists():
                continue
            try:
                d = json.loads(path.read_text())
            except Exception:      # file being written
                continue
            cached = cache_dir / f'{source.name}__{path.parent.name}__{path.stem}.npz'
            stamp = npz.stat().st_mtime
            if cached.exists() and float(np.load(cached)['stamp']) == stamp:
                z = np.load(cached)
                El, tau_valid = z['El'], float(z['tau_valid'])
            else:
                try:
                    z = np.load(npz)
                    al, be = z['al'], z['be']
                except Exception:
                    continue
                El, tau_valid = converged_curve(al, be, d['q0'], d['N'])
                np.savez(cached, El=El, tau_valid=tau_valid, stamp=stamp)
            d.update(tau_valid=tau_valid, El=El, tl=COMMON_GRID, npz=str(npz), partial=path.name.endswith('.partial.json'), gpu=d.get('method') == 'lanczos-gpu')
            R = D.setdefault((d['model'], d['par'], d['name']), {})
            if d['N'] not in R or tau_valid > R[d['N']]['tau_valid']:
                R[d['N']] = d
    return D


def converged_curve(al, be, q0, N, taus=COMMON_GRID, om_max=None):
    """E_lin on `taus` with the times beyond tau_valid set to nan; tau_valid is the last time up to which the curves from k
    and from 0.7 k Lanczos steps agree to 1 % (compared where E_lin > 1e-13 E_lin(0)).
    `taus` are in units of 1/omega_max of this kernel, or of the given om_max (to put several kernels on one time axis)."""
    k = len(al)
    El, om_max = spectral.curve_from_coefficients(al, be, q0, N, taus, k, om_max)
    Et, _ = spectral.curve_from_coefficients(al, be, q0, N, taus, int(0.7 * k), om_max)
    with np.errstate(all='ignore'):
        bad = ~(np.abs(Et / El - 1) < 0.01) & (El > 1e-13 * El[0])
    n_valid = int(np.argmax(bad)) if bad.any() else len(taus)
    tau_valid = float(taus[n_valid - 1]) if n_valid else 0.0
    El = El.copy()
    El[n_valid:] = np.nan
    return El, tau_valid


# ---------------------------------------------------------------- exponents of a curve
def local_exponent(t, e, half=.25):
    """Local exponent b(tau) = -dlnE/dln(tau) from straight-line fits over +-half decades, on a grid of 20 centres per decade.
    A centre is nan unless its whole window is valid (finite and above 1e-12 E(0))."""
    lt = np.log10(t)
    centres = np.arange(lt[0] + half, lt[-1] - half + 1e-9, .05)
    out = np.full(len(centres), np.nan)
    for i, c in enumerate(centres):
        m = (lt >= c - half) & (lt <= c + half)
        valid = m & (e > 1e-12 * e[0])
        if valid.sum() == m.sum() and m.sum() >= 6:
            out[i] = -np.polyfit(np.log(t[m]), np.log(e[m]), 1)[0]
    return 10**centres, out


def window(d, lo, hi):
    """Slope b of ln E_lin against ln tau for lo <= tau * omega_max <= hi of a record (nan unless the whole window is valid)."""
    t, e = d['tl'], d['El']
    m = (t >= lo) & (t <= hi)
    return float(-np.polyfit(np.log(t[m]), np.log(e[m]), 1)[0]) if np.all(e[m] > 1e-12 * e[0]) else float('nan')


def at_tau(d, taus=FIXED_TAUS):
    """Local exponent of a record at fixed times."""
    t, b = local_exponent(d['tl'], d['El'])
    return [float(np.interp(np.log10(x), np.log10(t), b)) for x in taus]


def converged(R, tol=AGREE_TOL):
    """Size-converged part of the local exponent of the records R[N]: the time (from tau = 3) up to which the two largest
    sizes agree within tol, and the exponent of the largest size there.  None if they never agree."""
    Ns = sorted(R)
    if len(Ns) < 2:
        return None
    a, b = R[Ns[-2]], R[Ns[-1]]
    ta, ba = local_exponent(a['tl'], a['El'])
    tb, bb = local_exponent(b['tl'], b['El'])
    idx = np.flatnonzero(ta >= 3)
    good = np.abs(ba - bb)[idx] < tol
    n_agree = int(np.argmin(good)) if not good.all() else len(idx)      # number of leading grid points (from tau = 3) that agree
    if n_agree == 0:
        return None
    i = idx[n_agree - 1]
    tau_conv = float(ta[i])
    last_half_decade = (tb >= tau_conv / 10**0.5) & (tb <= tau_conv)
    whole = (tb >= 3) & (tb <= tau_conv)
    return dict(N_pair=(Ns[-2], Ns[-1]), tau_conv=tau_conv, b_at=float(bb[i]), b_last_half_decade=float(np.nanmean(bb[last_half_decade])),
                b_min_conv=float(np.nanmin(bb[whole])), b_max_conv=float(np.nanmax(bb[whole])))


# ---------------------------------------------------------------- size dependence
def aitken(Ns, y):
    """Limit of a sequence in N from its last three equally spaced terms, if the steps shrink monotonically (else None)."""
    if len(y) < 3 or not np.all(np.isfinite(y[-3:])) or (Ns[-1] - Ns[-2]) != (Ns[-2] - Ns[-3]):
        return None
    d1, d2 = y[-2] - y[-3], y[-1] - y[-2]
    if abs(d2) < 2e-3 and abs(d1) < 5e-3:
        return float(y[-1])
    if d1 * d2 <= 0 or abs(d2) >= 0.92 * abs(d1):
        return None
    return float(y[-1] + d2 * (d2 / d1) / (1 - d2 / d1))


def fixed_tau(R):
    """Local exponent b(tau; N) at the times FIXED_TAUS for even N, with the Aitken limit where the sequence converges."""
    Ns = [n for n in sorted(R) if n % 2 == 0]
    table = np.array([at_tau(R[n]) for n in Ns]) if Ns else np.zeros((0, len(FIXED_TAUS)))
    out = {}
    for j, tau in enumerate(FIXED_TAUS):
        y = table[:, j]
        out[f'{tau:g}'] = dict(N=Ns, b=[float(x) for x in y], limit=aitken(Ns, y), last_step=float(y[-1] - y[-2]) if len(y) > 1 else None)
    return out


def size_fits(Ns, y, nmin=14):
    """Extrapolations of an exponent y(N) to N -> infinity from the sizes N >= nmin (at least 4 needed):

        power: b_inf + a N^-p        expo: b_inf + a exp(-N / xi)        1/N, 1/N^2: straight lines through the 4 largest sizes

    Returns a dict with the sizes and values used and, per fit that succeeded, b_inf (and p or xi, and the rms residual)."""
    Ns = np.array(Ns, float)
    y = np.array(y, float)
    ok = np.isfinite(y) & (Ns >= nmin)
    Ns, y = Ns[ok], y[ok]
    out = dict(N=Ns.astype(int).tolist(), b=y.tolist())
    if len(Ns) < 4:
        return out
    for name, power in (('1/N', 1), ('1/N^2', 2)):
        c = np.polyfit(Ns[-4:]**-float(power), y[-4:], 1)
        out[name] = float(c[1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            (bi, a, p), _ = curve_fit(lambda n, bi, a, p: bi + a * n**-p, Ns, y, p0=(y[-1] - .1, 10, 1.5), bounds=([-5, -1e6, .3], [10, 1e6, 8]), maxfev=20000)
            out.update(power=float(bi), power_p=float(p), power_rms=float(np.sqrt(np.mean((bi + a * Ns**-p - y)**2))))
        except Exception:
            pass
        try:
            (bi, a, xi), _ = curve_fit(lambda n, bi, a, xi: bi + a * np.exp(-n / xi), Ns, y, p0=(y[-1] - .05, 5, 4), bounds=([-5, -1e6, .5], [10, 1e6, 200]), maxfev=20000)
            out.update(expo=float(bi), expo_xi=float(xi), expo_rms=float(np.sqrt(np.mean((bi + a * np.exp(-Ns / xi) - y)**2))))
        except Exception:
            pass
    return out


def usable_fits(Ns, y):
    """size_fits and the list of usable extrapolations: the free power law if 0.5 < p < 7.5 and the exponential if xi < 60
    (a fit whose exponent runs to its bound is discarded)."""
    f = size_fits(Ns, y)
    values = []
    if 'power' in f and 0.5 < f['power_p'] < 7.5:
        values.append(f['power'])
    if 'expo' in f and f['expo_xi'] < 60:
        values.append(f['expo'])
    return f, values


# ---------------------------------------------------------------- power spectrum
def spectrum(d):
    """Quadrature of the target power spectrum of a record: (omega / omega_max, weights normalised to 1)."""
    z = np.load(d['npz'])
    th, w, om_max = spectral.quadrature(z['al'], z['be'], 1.0)
    return th / om_max, w / w.sum()


def cumulative(oo, p):
    """Cumulative power P at the nodes, sorted by omega (midpoint rule at the quadrature nodes)."""
    order = np.argsort(oo)
    oo, p = oo[order], p[order]
    return oo, np.cumsum(p) - p / 2


def local_slope(x, y, half=.25):
    """Local slope dln y / dln x over +-half decades on a grid of 20 centres per decade of x in [1e-6, 1)."""
    lx = np.log10(x)
    centres = np.arange(-6, 0, .05)
    out = np.full(len(centres), np.nan)
    for i, c in enumerate(centres):
        m = (lx >= c - half) & (lx <= c + half) & (y > 1e-13)
        if m.sum() >= 8:
            out[i] = np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0]
    return 10**centres, out
