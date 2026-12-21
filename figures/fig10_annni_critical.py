"""Figure 10: late-time slope of the infinite-width NTK learning curve of the ANNNI chain, Eq. (H1), at large J, against 1/N.

Slope beta of ln(E - E0) against ln(steps) on 1e2 - 1e6 steps, for J = 64 (N = 12 ... 30) and for the critical limit J = infinity
(the constrained space of domain walls, Appendix H; N = 12 ... 32), each curve only where its Lanczos quadrature has converged.
Lines: straight lines in 1/N through N >= 16 (filled markers), with their values at 1/N = 0 (the N -> infinity extrapolation,
given in the legend); dotted: beta = 1/2.

Reads data/annni/infinite_width_sizes.npz (compute/annni/collect.py).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import style
import _annni as A

WIN = (1e2, 1e6)
NFIT = 16
SERIES = (('inf', A.INK, r'$J=\infty$'), ('64', A.BLUE, r'$J=64$'))


def slopes(z, J):
    """{N: slope on WIN} of the curves that are converged over the whole window."""
    out = {int(n): A.window(z['tau'], E, *WIN) for n, E, tv in zip(z[f'N_J{J}'], z[f'energy_error_J{J}'], z[f'tau_valid_J{J}'])
           if tv >= WIN[1]}
    return {n: b for n, b in out.items() if np.isfinite(b)}


def main():
    A.setup()
    z = np.load(A.DATA / 'infinite_width_sizes.npz')
    fig, ax = plt.subplots(figsize=(3.4, 2.65), gridspec_kw=dict(left=0.15, right=0.97, bottom=0.15, top=0.86))
    ax.axhline(0.5, color=A.MUTED, lw=0.7, ls=':', zorder=1)
    hd = []
    for J, col, lab in SERIES:
        s = slopes(z, J)
        n = np.array(sorted(s)); y = np.array([s[k] for k in n]); k = n >= NFIT
        a, b = np.polyfit(1 / n[k], y[k], 1)
        xx = np.linspace(0, 1 / n[k].min(), 30)
        ax.plot(xx, a * xx + b, color=col, lw=0.9, ls=(0, (3, 1.6)), zorder=2)
        ax.plot(1 / n[~k], y[~k], 'o', color=col, ms=3.0, mfc='white', mew=0.8, zorder=3)      # not in the fit
        ax.plot(1 / n[k], y[k], 'o', color=col, ms=3.0, mew=0, zorder=3)
        ax.plot(0, b, 'o', color=col, ms=4.2, mew=0.9, mfc=col, clip_on=False, zorder=5)
        hd.append(Line2D([], [], color=col, lw=0.9, ls=(0, (3, 1.6)), marker='o', ms=3.2, label=f'{lab}: $N\\to\\infty$ {b:.2f}'))
        print(f'J={J}: ' + ' '.join(f'{N}:{v:.3f}' for N, v in zip(n, y)) + f' | 1/N (N>={NFIT}) -> {b:.3f}')
    ax.set(xlim=(0, 0.087), ylim=(0.4, 1.1), xlabel='$1/N$', ylabel=r'slope $\beta$')
    ax.spines['right'].set_visible(True)
    top = ax.secondary_xaxis('top', functions=(lambda x: x, lambda x: x))
    Nt = [12, 16, 20, 24, 32]
    top.set_xticks([1 / N for N in Nt]); top.set_xticklabels([str(N) for N in Nt]); top.set_xlabel('$N$', fontsize=7, labelpad=2)
    top.tick_params(labelsize=6.5, length=2)
    ax.legend(handles=hd, loc='upper left', fontsize=6.4, frameon=False, handlelength=2.0)
    style.save(fig, 'fig10_annni_critical')


if __name__ == '__main__':
    main()
