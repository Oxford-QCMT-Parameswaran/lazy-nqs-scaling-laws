"""Figure 2: learning dynamics of a lazy MLP on the all-to-all Ising model, Eq. (25), at J = 0.5.

Gradient flow with the frozen inner-product kernel K(s, s') = exp(s.s'/N) (Eq. (15)), solved exactly in the permutation-symmetric
sector, for N = 64 ... 65536 spins: log(E - E0) / log(N/J^2) against log tau / log N.  For large N the curves approach the staircase
of Eq. (28) (dotted), learning order 2l by tau ~ N^(2l) with plateaus E - E0 ~ N^(-2l); coarse-grained, E - E0 ~ 1/tau, Eq. (29).

Reads data/all_to_all/infinite_width_exp_J0.5.json (compute/all_to_all/collect.py).
"""
import json

import numpy as np
import matplotlib.pyplot as plt

import style

J = 0.5
SHOWN = (64, 256, 1024, 4096, 16384, 65536)
XLIM, YLIM = (0.5, 9), (-9, 0.3)


def energy(r, taus):
    """E(tau) - E0 (total energy) at the times taus, in units of 1/om_max, from the stored modes."""
    om = np.array(r['omega']) / r['om_max']
    c2 = np.array(r['c2'])
    return np.array([np.sum(c2 * np.exp(-4 * om * t)) for t in taus]) + r['floor']


def main():
    plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False, 'mathtext.fontset': 'cm',
                         'font.family': 'serif', 'font.serif': ['cmr10'], 'axes.formatter.use_mathtext': True})
    style.apply()
    D = json.loads((style.DATA / 'all_to_all' / f'infinite_width_exp_J{J:g}.json').read_text())['results']
    xs = np.arange(-0.5, 10.0001, .005)
    blues = plt.get_cmap('Blues')
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for i, N in enumerate(SHOWN):
        r = D[str(N)]
        with np.errstate(divide='ignore'):
            E = energy(r, float(N)**xs * r['om_max'])                # tau = N^x
            y = np.log(E) / np.log(N / J**2)
        ax.plot(xs, y, color=blues(0.35 + 0.65 * i / (len(SHOWN) - 1)), lw=2.1, label=f'$N = {N}$')
    steps = np.arange(2, 12, 2)                                       # the N -> infinity staircase, Eq. (28)
    sx = np.concatenate([[xs[0]], np.repeat(steps, 2)])
    sy = np.concatenate([[0, 0], np.repeat(-steps, 2)])[:len(sx)]
    ax.plot(sx, sy, ':', color='black', lw=1.2, label=r'$N \to \infty$')
    ax.set_xticks(range(int(np.ceil(XLIM[0])), int(np.floor(XLIM[1])) + 1))
    ax.set_yticks(range(int(np.ceil(YLIM[0])), int(np.floor(YLIM[1])) + 1))
    ax.set(xlim=XLIM, ylim=YLIM)
    ax.tick_params(labelsize=13)
    ax.set_xlabel(r'$\log \tau \,/\, \log N$', fontsize=16)
    ax.set_ylabel(r'$\log (E - E_0) \,/\, \log (N/J^2)$', fontsize=16)
    for v in range(int(np.ceil(XLIM[0])), int(np.floor(XLIM[1])) + 1):   # grid on the even ticks only
        if v % 2 == 0:
            ax.axvline(v, color='#b0b0b0', alpha=.5, lw=.6, zorder=0)
    for v in range(int(np.ceil(YLIM[0])), int(np.floor(YLIM[1])) + 1):
        if v % 2 == 0:
            ax.axhline(v, color='#b0b0b0', alpha=.5, lw=.6, zorder=0)
    ax.legend(frameon=True, facecolor='white', edgecolor='none', framealpha=1.0, fontsize=12.5, loc='lower left', handlelength=1.6,
              labelspacing=.3)
    fig.tight_layout()
    print('written', style.save(fig, 'fig02_all_to_all'))


if __name__ == '__main__':
    main()
