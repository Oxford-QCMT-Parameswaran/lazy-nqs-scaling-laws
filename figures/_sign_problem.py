"""Shared by Figs. 8 and 12: the chain with a sign problem, Eq. (G6) (Appendix G 2): N = 16, open, phi = 30 degrees, learned by the
cosine CNN h3_exp0.6_cos without biases, with separate amplitude and phase networks.

Reads data/sign_problem/infinite_width_N16.npz (infinite-width modes) and finite_width_N16.npz (frozen networks of width C), written
by compute/sign_problem/collect.py.
"""
from functools import lru_cache

import numpy as np

import style

T = 10**np.arange(-1, 9.0001, 0.05)                                  # t = tau omega_max
START = 1e3                                                          # the fits of Fig. 8(d) start here ...
T_FIT_MAX = 1e8                                                      # ... and end at the end of the valid C = 32 curve, at most here
RISE_MIN = 0.13                                                      # width-limited: E_C / E_inf rises by this many decades per decade
AWIN = (2.5e-5, 2.5e-2)                                              # window of the fits of P(omega) and N(omega), Fig. 8(a)
INK, MUTED, RED = '#1f1f1f', '#8a8a8a', '#d1392b'
BLUES = {32: '#84b9f3', 128: '#338ced', 512: '#1b64be'}
TEAL, BLUE = '#00b894', '#257de0'
SMALL = {'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
         'ytick.major.width': 0.6, 'legend.frameon': False, 'legend.fontsize': 6.5, 'lines.linewidth': 1.4, 'axes.labelpad': 2}


@lru_cache(maxsize=None)
def _data():
    inf = dict(np.load(style.DATA / 'sign_problem' / 'infinite_width_N16.npz'))
    fin = dict(np.load(style.DATA / 'sign_problem' / 'finite_width_N16.npz'))
    assert np.array_equal(inf['J'], fin['J']) and np.array_equal(fin['t'], T)
    return inf, fin


def couplings():
    return [float(J) for J in _data()[0]['J']]


N = int(_data()[0]['N'])


class Spectrum:
    """The infinite-width flow of one coupling: modes, target weights and batch-noise weights."""

    def __init__(self, J):
        inf, _ = _data()
        i = couplings().index(J)
        self.J, self.om_max = J, float(inf['om_max'][i])
        self.x = np.clip(inf['omega'][i], 0, None) / self.om_max     # ascending
        self.weights = {name: inf[f'weights_{name}'][i] for name in ('local', 'principal')}
        self.q0 = {name: float(inf[f'q0_{name}'][i]) for name in ('local', 'principal')}
        self.noise = [(np.clip(inf[f'omega{s}'][i], 0, None) / self.om_max, inf[f'noise{s}'][i]) for s in ('', '_odd')]

    def missing(self, target):
        """Weight of the modes below the Walsh truncation (not learned on the times shown)."""
        return max(self.q0[target] - self.weights[target].sum(), 0.0)

    def cumulative(self, target='local'):
        """x and P(x): share of the target in modes with rate up to x."""
        return self.x, (self.missing(target) + np.cumsum(self.weights[target])) / (self.missing(target) + self.weights[target].sum())

    def rank(self):
        """x and N(x), the number of modes with rate at least x."""
        return self.x[::-1], np.arange(1, len(self.x) + 1, dtype=float)

    def exponents(self, target='local'):
        x, P = self.cumulative(target)
        xs, K = self.rank()
        return dict(beta=fit(x, P, *AWIN), alpha=-1 / fit(xs, K, *AWIN))

    def energy(self, target='local'):
        """(E - E0)/N of the infinite-width kernel on T."""
        return (np.exp(-4 * np.outer(T, self.x)) @ self.weights[target] + self.missing(target)) / N

    def noise_kernel(self):
        """The batch-noise kernel Nk(t) of Sec. IV A on T."""
        return sum(4 * np.exp(-4 * np.outer(T, x)) @ (x * w) for x, w in self.noise) / self.om_max


def frozen(J, C):
    """(E - E0)/N of the frozen network of width C on T (NaN after its last valid time)."""
    _, fin = _data()
    return fin['E'][couplings().index(J), list(fin['C']).index(C)]


def fit(x, y, lo, hi):
    """Slope of log y against log x on lo <= x <= hi."""
    k = (x >= lo) & (x <= hi) & np.isfinite(y) & (y > 0)
    return float(np.polyfit(np.log(x[k]), np.log(y[k]), 1)[0]) if k.sum() > 3 else float('nan')


def powerlaw(x, y, lo, hi):
    k = (x >= lo) & (x <= hi) & np.isfinite(y) & (y > 0)
    p = np.polyfit(np.log(x[k]), np.log(y[k]), 1)
    return lambda u: np.exp(np.polyval(p, np.log(u)))


def fit_end(Ef):
    """End of the fit window: the last valid time of the C = 32 curve, at most T_FIT_MAX."""
    end = T_FIT_MAX
    if Ef is not None and np.isfinite(Ef).any():
        end = min(end, T[np.isfinite(Ef)][-1])
    return end


def at(t, E):
    """E at the time t, interpolated on the log-log grid."""
    ok = np.isfinite(E) & (E > 0)
    return float(np.exp(np.interp(np.log(t), np.log(T[ok]), np.log(E[ok]))))


def analyse(J):
    """Everything Fig. 8 draws for one coupling; the three exponents of panel (d) on one window, t = START to fit_end."""
    s = Spectrum(J)
    Ei = s.energy()
    Ef = {C: frozen(J, C) for C in BLUES}
    ref = Ef[32]
    win = (START, fit_end(ref))
    Nk = s.noise_kernel()
    d = dict(spectrum=s, Ei=Ei, Ef=Ef, Nk=Nk, win=win, task=-fit(T, Ei, *win), batch=-fit(T, Nk, *win), **s.exponents())
    d['width'] = -fit(T, ref - Ei, *win)
    d['rise'] = d['task'] - d['width']
    d['width_limited'] = bool(d['rise'] >= RISE_MIN)
    return d
