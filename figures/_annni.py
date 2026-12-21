"""Helpers shared by the ANNNI figures (Figs. 9, 10 and 14): style, loading of data/annni, and the rules for the fits.

The model is the ANNNI chain of Eq. (H1) (open, N = 16 sites in Figs. 9 and 14), learned by the three-layer cosine CNN with the
power-law filter T_rr' ~ 1/(1 + |r - r'|^2) (Appendix H).  Every curve is drawn against the number of parameter updates
("steps"): for gradient flows (infinite-width and frozen kernels, the trained network) the number of plain gradient-descent steps
at the stability limit, tau * omega_max with omega_max the largest rate of the kernel in question; for MinSR its own steps.
"""
import numpy as np
import matplotlib.pyplot as plt

import style

DATA = style.DATA / 'annni'
N = 16
SWEEP = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)            # the couplings of Figs. 9(d) and 14
T = 10**np.arange(-1, 9.0001, 0.05)                           # tau * omega_max of the infinite-width kernel

INK, MUTED = '#1f1f1f', '#8a8a8a'
BLUE, BLUE_L = '#257de0', '#84b9f3'
ORANGE, PURPLE = '#f47230', '#a2349b'
RC = {'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
      'ytick.major.width': 0.6, 'legend.frameon': False, 'legend.fontsize': 6.5, 'lines.linewidth': 1.4, 'axes.labelpad': 2}
STYLE = {'infinite': dict(color=INK, lw=1.8, label=r'$C=\infty$ NTK', zorder=6),
         'frozen_C64': dict(color=BLUE_L, lw=1.2, label=r'$C=64$ NTK'),
         'frozen_C128': dict(color=BLUE, lw=1.4, label=r'$C=128$ NTK'),
         'grad_desc': dict(color=ORANGE, lw=1.4, label=r'Grad.\ desc.'),
         'minsr': dict(color=PURPLE, lw=1.4, label=r'MinSR, $B=256$')}
GRADIENT_FLOWS = ('infinite', 'frozen_C64', 'frozen_C128', 'grad_desc')

WIN = (1e5, 1e6)                                    # MinSR fit window (clipped to the end of the run)
WIDE_START, WIDE_END, E_FLOOR = 1e5, 1e8, 1e-12     # gradient flows: from 1e5 steps to the end of the data, at most 1e8, above 1e-12
FLOOR_RISE = 1.5                                    # a record this far above the running minimum marks the float32 floor
SPIKE = 2.0                                         # MinSR fits leave out isolated records this far above both neighbours


def setup():
    """Matplotlib settings of the figures (with the paper's LaTeX typesetting)."""
    plt.rcParams.update(RC)
    style.apply()


# ---------------------------------------------------------------- data
def infinite(J):
    """(E on T, omega_max) of the infinite-width kernel at N = 16: all modes of the linearised flow (data/annni/infinite_width_N16.npz),
    E(tau) = sum_k c2_k exp(-4 omega_k tau) / N with the rates omega_k in units of omega_max."""
    z = np.load(DATA / 'infinite_width_N16.npz')
    i = int(np.flatnonzero(z['J'] == J)[0])
    oo, c2 = z['omega'][i], z['c2'][i]
    keep = c2 > 0
    return np.array([np.sum(c2[keep] * np.exp(-4 * oo[keep] * t)) for t in T]) / N, float(z['om_max'][i])


def frozen(J, C):
    """(steps, E) of the frozen empirical NTK of the width-C network at initialisation (nan where the Lanczos quadrature has not converged)."""
    z = np.load(DATA / 'frozen_ntk_N16.npz')
    i = int(np.flatnonzero(z['J'] == J)[0])
    return z[f'steps_C{C}'][i], z[f'energy_error_C{C}'][i]


def floor_cut(E, stochastic, rise=FLOOR_RISE, deep=1e-9):
    """Index of the first record at the float32 precision floor (len(E) without one).  A gradient flow cannot raise the energy, so
    its first record `rise` times above the running minimum marks the floor; MinSR has real transient spikes, so there only a rise
    that is never recovered, with the running minimum already below `deep`, counts."""
    Ec = np.where(np.isfinite(E) & (E > 0), E, np.inf)
    rm = np.minimum.accumulate(Ec)
    up = np.flatnonzero(Ec > rise * rm)
    if stochastic:
        up = [i for i in up if rm[i] < deep and np.min(Ec[i:]) >= rm[i]]
    return int(up[0]) if len(up) else len(E)


def plain_steps(tau, stiffness):
    """Plain gradient-descent steps at the stability limit equivalent to a gradient flow: d(steps) = d(tau) * lambda_max / 2, with
    lambda_max the measured largest rate (stiffness) of the network along the flow."""
    i0 = np.flatnonzero(np.isfinite(stiffness))
    lam = np.where(np.isfinite(stiffness), stiffness, stiffness[i0[0]]) if len(i0) else np.full_like(tau, 2.0)
    return np.cumsum(np.r_[tau[0], np.diff(tau)] * lam / 2)


def trained(J, kind):
    """(steps, E) of the trained network (kind 'grad_desc' or 'minsr'), up to the float32 floor; None if there is no run."""
    f = DATA / 'trained_N16' / f"J{J:g}_{'minsr_B256' if kind == 'minsr' else kind}.npz"
    if not f.exists():
        return None
    d = dict(np.load(f))
    E = d['energy_error']
    ok = (d['tau'] > 0) & (np.arange(len(E)) < floor_cut(E, stochastic=kind == 'minsr'))
    if ok.sum() <= 2:
        return None
    d = {k: v[ok] for k, v in d.items()}
    return (d['step'] if kind == 'minsr' else plain_steps(d['tau'], d['stiffness'])), d['energy_error']


def monotone(x, E):
    """A gradient flow cannot raise the energy: records above the lowest earlier one are integration or recording artefacts and
    are dropped (never used for MinSR)."""
    x, E = np.asarray(x), np.asarray(E, dtype=float)
    Ec = np.where(np.isfinite(E) & (E > 0), E, np.inf)
    keep = Ec <= np.minimum.accumulate(Ec) * (1 + 1e-9)
    return x[keep], E[keep]


def curves(J):
    """{series: (steps, E)} at coupling J, in the drawing order of Fig. 9."""
    Ei, omd = infinite(J)
    c = {'infinite': (T, Ei)}
    for C in (64, 128):
        c[f'frozen_C{C}'] = frozen(J, C)
    for kind in ('grad_desc', 'minsr'):
        r = trained(J, kind)
        if r is not None:
            c[kind] = r
    return {k: (monotone(*v) if k in GRADIENT_FLOWS else v) for k, v in c.items()}


# ---------------------------------------------------------------- fits
def fit(x, y, lo, hi):
    k = (x >= lo) & (x <= hi) & np.isfinite(y) & (y > 0)
    return float(np.polyfit(np.log(x[k]), np.log(y[k]), 1)[0]) if k.sum() > 3 else float('nan')


def despike(x, E, factor=SPIKE):
    """(x, E) without isolated spikes: records more than `factor` times both neighbours (only for the fits)."""
    keep = np.ones(len(E), bool)
    keep[1:-1] = ~((E[1:-1] > factor * E[:-2]) & (E[1:-1] > factor * E[2:]))
    return x[keep], E[keep]


def late_slope(x, E):
    """MinSR: slope on WIN, clipped to the end of the run (at least 0.3 decades; every run of the paper covers all of WIN)."""
    ok = np.isfinite(E) & (E > 0) & (x > 0)
    x, E = despike(x[ok], E[ok])
    if not len(x) or x[-1] < WIN[0] * 10**0.3:
        return float('nan')
    return -fit(x, E, WIN[0], min(WIN[1], x[-1]))


def wide_fit(x, E):
    """Gradient flows: (slope, lo, hi) of E(x) from WIDE_START to the end of the data (at most WIDE_END, above E_FLOOR), at least
    0.3 decades; None otherwise."""
    ok = np.isfinite(E) & (E > 0) & (x > 0)
    x, E = x[ok], E[ok]
    if not len(x):
        return None
    lo, hi = WIDE_START, min(WIDE_END, x[-1])
    low = x[(E < E_FLOOR) & (x >= lo)]
    if len(low):
        hi = min(hi, low[0])
    m = (x >= lo) & (x <= hi)
    if hi < lo * 10**0.3 or m.sum() < 3:
        return None
    return float(-np.polyfit(np.log(x[m]), np.log(E[m]), 1)[0]), lo, float(hi)


def series_slope(c, key):
    """Late-time slope of one series as in Fig. 9(d): MinSR on WIN, the gradient flows on the wide window."""
    x, E = c[key]
    if key == 'minsr':
        return late_slope(x, E)
    f = wide_fit(x, E)
    return f[0] if f else float('nan')


def window(t, E, lo, hi):
    """Slope -d ln E / d ln t on lo <= t <= hi (nan unless E > 1e-12 E(0) on the whole window)."""
    m = (t >= lo) & (t <= hi)
    return float(-np.polyfit(np.log(t[m]), np.log(E[m]), 1)[0]) if np.all(E[m] > 1e-12 * E[0]) else float('nan')
