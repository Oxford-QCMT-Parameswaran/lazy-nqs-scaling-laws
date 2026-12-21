"""Shared by the figures of the pinned TFIM chain (Figs. 1, 3, 4, 5, 6, 11, 13): loaders of data/tfim_chain/, the fits of the
exponents, colours and sizes.

The chain is the transverse-field Ising chain with its left end pinned (Eq. (30)), N = 16 spins unless stated otherwise; the network
has three hidden layers, cosine activation, an exponential filter s = 0.6 and a bias in every layer.  Times: t = tau omega_max with
omega_max the largest rate of the infinite-width kernel ("steps" for a gradient flow: plain gradient steps at the stability limit);
energies: the energy error per site (E - E0)/N.  The files are described in compute/tfim_chain/collect.py.
"""
import numpy as np
import matplotlib.pyplot as plt

import style

N = 16
T = 10**np.arange(-1, 9.0001, 0.05)                 # time grid t of the frozen-kernel curves (and of the fits of Figs. 3, 6, 11)
TLO = 10.0                                          # start of the fit windows of Figs. 3(d), 6 and 11
AWIN = (2.5e-5, 2.5e-2)                             # window of the spectral fits of Fig. 3(a), in omega / omega_max
JD = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5, 2, 3, 4)   # couplings of Figs. 3(d), 6, 11
JNET = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 1, 1.1, 1.2, 1.3, 1.5, 2, 3, 4)                         # trained networks, Figs. 4, 13
JINF = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2, 3, 4)  # N = 16 flows

INK, MUTED = '#1f1f1f', '#8a8a8a'
BLUE = '#257de0'
ORANGE = '#f47230'
PURPLE = '#a2349b'
TEAL = '#00b894'
BLUES = {32: '#84b9f3', 128: '#338ced', 512: '#1b64be', 2048: '#0e3d7e', 8192: '#071f45'}       # ordinal ramp of the widths
RC = {'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
      'ytick.major.width': 0.6, 'legend.frameon': False, 'legend.fontsize': 6.5, 'lines.linewidth': 1.4, 'axes.labelpad': 2}


def setup():
    """Sizes and typesetting of these figures."""
    plt.rcParams.update(RC)
    style.apply()


_DATA = {}


def load(name):
    """The arrays of data/tfim_chain/<name> (read once)."""
    if name not in _DATA:
        with np.load(style.DATA / 'tfim_chain' / name) as z:
            _DATA[name] = {k: z[k] for k in z.files}
    return _DATA[name]


# ------------------------------------------------------------------------------------------------------------- infinite width
def infinite_flow(J, n=N):
    """(t, E, omega_max, tau_converged) of the infinite-width flow at size n within its converged range, or None."""
    d, k = load('infinite_width.npz'), f'N{n}_J{J:g}'
    if f'{k}_t' not in d:
        return None
    return d[f'{k}_t'], d[f'{k}_E'], float(d[f'{k}_omega_max']), float(d[f'{k}_tau_converged'])


def infinite(J):
    """(E on T, omega_max) of the infinite-width kernel at N = 16 (log-log interpolation of its flow, nan outside), or (None, None)."""
    r = infinite_flow(J)
    if r is None:
        return None, None
    t, E, om, _ = r
    return np.exp(np.interp(np.log(T), np.log(t), np.log(E), left=np.nan, right=np.nan)), om


def dense_spectrum():
    """(omega / omega_max, target weight) of all modes of the infinite-width kernel, N = 16, J = 0.5."""
    d = load('dense_spectrum_N16_J0.5.npz')
    return d['omega'], d['target_weight']


def target_cumulative(oo, c2):
    """Rates (ascending) and P(omega): the target weight in the modes with rate below omega, normalised to 1."""
    o = np.argsort(oo)
    oo, c2 = oo[o], c2[o]
    keep = oo > 0
    return oo[keep], np.cumsum(c2[keep]) / c2[keep].sum()


def rank_count(oo):
    """Rates in decreasing order and the number of modes faster than each, N(omega)."""
    xs = np.sort(oo[oo > 0])[::-1]
    return xs, np.arange(1, len(xs) + 1, dtype=float)


def spectral_exponents():
    """beta (slope of P(omega)) and alpha (N(omega) ~ omega^(-1/alpha)) on AWIN, from the dense spectrum at J = 0.5."""
    oo, c2 = dense_spectrum()
    x, P = target_cumulative(oo, c2)
    xs, K = rank_count(oo)
    return dict(beta=fit(x, P, *AWIN), alpha=-1 / fit(xs, K, *AWIN), N=N)


# ------------------------------------------------------------------------------------------------------------- finite width
def frozen(J, net):
    """E on T of the frozen network `net` at initialisation (t in the time unit of the infinite-width kernel), nan where the
    Lanczos curve is not converged; None without data."""
    d, k = load('frozen_kernels.npz'), f'J{J:g}_{net}'
    if f'{k}_t' not in d:
        return None
    t, E = d[f'{k}_t'], d[f'{k}_E']
    assert np.array_equal(t, T[:len(t)])
    out = np.full(len(T), np.nan)
    out[:len(t)] = E
    return out


def frozen_meta(J, net):
    """(omega_max of the network's own kernel, number of parameters)."""
    d, k = load('frozen_kernels.npz'), f'J{J:g}_{net}'
    return float(d[f'{k}_omega_max']), int(d[f'{k}_n_params'])


def frozen_steps(J, net, omd):
    """(steps, E) of the frozen network: a plain gradient step at its own stability limit advances t by omega_max(inf) /
    omega_max(net); None without data."""
    E = frozen(J, net)
    return None if E is None else (T * frozen_meta(J, net)[0] / omd, E)


def noise_kernel(J):
    """(t, N_k(t)) of the finite-batch theory within its converged range, or None."""
    d = load('noise_kernels.npz')
    return (d[f'J{J:g}_t'], d[f'J{J:g}_Nk']) if f'J{J:g}_t' in d else None


# ------------------------------------------------------------------------------------------------------------- trained networks
def run(J, key):
    """Columns of a training run of the C = 128 network: key 'gradient_descent' or 'minsr_B<B>_lambda<1e-4|1e-5|1e-6>'; None
    without data."""
    d, p = load('trained_networks.npz'), f'J{J:g}_{key}_'
    cols = {c: d[p + c] for c in ('step', 'tau', 'stiffness', 'energy_error') if p + c in d}
    return cols or None


def plain_steps(d):
    """Number of plain gradient steps of a gradient flow at its local stability limit: each advances tau by 2 / stiffness."""
    t, st = d['tau'], d['stiffness']
    i0 = np.flatnonzero(np.isfinite(st))
    lam = np.where(np.isfinite(st), st, st[i0[0]]) if len(i0) else np.full_like(t, 2.0)
    return np.cumsum(np.r_[t[0], np.diff(t)] * lam / 2)


def monotone(x, E):
    """A gradient flow cannot raise the energy: records above the lowest earlier one are integration or recording artefacts and
    are dropped (exact kernel flows are unchanged; never used for MinSR)."""
    x, E = np.asarray(x), np.asarray(E, dtype=float)
    Ec = np.where(np.isfinite(E) & (E > 0), E, np.inf)
    keep = Ec <= np.minimum.accumulate(Ec) * (1 + 1e-9)
    return x[keep], E[keep]


DETERMINISTIC = ('infinite', 'frozen_C128', 'ntk_gd')


def curves(J):
    """The learning curves of Figs. 1(a), 4 and 13 at coupling J, against steps: infinite-width NTK ('infinite'), frozen C = 128 NTK
    ('frozen_C128'), the network trained by gradient flow ('ntk_gd') and MinSR with lambda = 1e-4, B = 256 and 1024 ('minsr_M256',
    'minsr_M1024')."""
    c = {}
    inf = infinite_flow(J)
    if inf is None:
        return c
    t, E, omd, _ = inf
    c['infinite'] = (t, E)
    fz = frozen_steps(J, 'C128', omd)
    if fz is not None:
        c['frozen_C128'] = fz
    gd = run(J, 'gradient_descent')
    if gd is not None:
        c['ntk_gd'] = (plain_steps(gd), gd['energy_error'])
    for M in (256, 1024):
        d = run(J, f'minsr_B{M}_lambda1e-4')
        if d is None:
            continue
        c[f'minsr_M{M}'] = (d['step'], d['energy_error'])
    return {k: (monotone(*v) if k in DETERMINISTIC else v) for k, v in c.items()}


# ------------------------------------------------------------------------------------------------------------- fits
def fit(x, y, lo, hi):
    """Slope of the least-squares straight line of log y against log x on lo <= x <= hi (nan with fewer than four points)."""
    k = (x >= lo) & (x <= hi) & np.isfinite(y) & (y > 0)
    return float(np.polyfit(np.log(x[k]), np.log(y[k]), 1)[0]) if k.sum() > 3 else float('nan')


def at(x, E, q):
    """Log-log interpolation of a curve at q; nan outside it."""
    ok = np.isfinite(E) & (E > 0) & (x > 0)
    x, E = np.asarray(x, float)[ok], np.asarray(E, float)[ok]
    return np.exp(np.interp(np.log(q), np.log(x), np.log(E), left=np.nan, right=np.nan)) if len(x) > 1 else np.full(np.shape(q), np.nan)


T_FIT_MAX, E_FLOOR = 1e8, 1e-12


def fit_end(Ei, Ef=None):
    """End of the fit window of the exponents of Fig. 3(d) at one coupling (they start at t = 10): the end of the data (infinite
    width converged, finite width valid), at most 1e8, and before E_inf falls below 1e-12 (the float64 floor, reached early at
    small J)."""
    ok = np.isfinite(Ei)
    end = min(T_FIT_MAX, T[ok][-1])
    if Ef is not None and np.isfinite(Ef).any():
        end = min(end, T[np.isfinite(Ef)][-1])
    low = T[ok & (Ei < E_FLOOR)]
    return min(end, low[0]) if len(low) else end


RISE_MIN = 0.13     # width-limited where E_C / E_inf rises by at least this many decades per decade of t on the fit window


WIN = (1e5, 1e6)    # window of the late-time MinSR slopes of Figs. 4(d) and 13 (steps)
SPIKE = 2.0


def despike(x, E, factor=SPIKE):
    """(x, E) without isolated spikes (records more than `factor` times both neighbours); for the MinSR fits only."""
    keep = np.ones(len(E), bool)
    keep[1:-1] = ~((E[1:-1] > factor * E[:-2]) & (E[1:-1] > factor * E[2:]))
    return x[keep], E[keep]


def late_slope(x, E):
    """(slope, partial?) of a curve on WIN, without isolated spikes, clipped to the end of the run (at least 0.3 decades of WIN)."""
    ok = np.isfinite(E) & (E > 0) & (x > 0)
    x, E = despike(x[ok], E[ok])
    if not len(x) or x[-1] < WIN[0] * 10**0.3:
        return float('nan'), True
    hi = min(WIN[1], x[-1])
    return -fit(x, E, WIN[0], hi), hi < WIN[1]


TRAINED_LATE, LATE_START = (0.85, 1.3), 1e6
WIDE_START, WIDE_END = 1e5, 1e8


def wide_window(J):
    """Window of the late-time slopes of the kernels and the trained network in Figs. 4(d) and 13: from 1e6 steps at
    0.85 <= J <= 1.3 (the trained network still bends before), from 1e5 elsewhere, to 1e8."""
    lo = LATE_START if TRAINED_LATE[0] - 1e-9 <= J <= TRAINED_LATE[1] + 1e-9 else WIDE_START
    return lo, WIDE_END


def wide_fit(x, E, J):
    """(slope, lo, hi) of E(x) on wide_window(J), clipped to the data and to E > 1e-12 (at least 0.3 decades), or None."""
    ok = np.isfinite(E) & (E > 0) & (x > 0)
    x, E = x[ok], E[ok]
    if not len(x):
        return None
    lo, hi = wide_window(J)
    hi = min(hi, x[-1])
    low = x[(E < E_FLOOR) & (x >= lo)]
    if len(low):
        hi = min(hi, low[0])
    m = (x >= lo) & (x <= hi)
    if hi < lo * 10**0.3 or m.sum() < 3:
        return None
    return float(-np.polyfit(np.log(x[m]), np.log(E[m]), 1)[0]), lo, float(hi)


def series_slope(c, k, J):
    """(slope, partial?) of series k of curves(J) as in Fig. 4(d): MinSR on WIN (late_slope), the others on the wide window."""
    x, E = c[k]
    if k.startswith('minsr'):
        return late_slope(x, E)
    f = wide_fit(x, E, J)
    return (f[0], False) if f else (float('nan'), True)
