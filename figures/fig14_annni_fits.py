"""Figure 14: the complete training curves on the ANNNI chain (Eq. (H1), N = 16) behind the late-time exponents of Fig. 9(d).

One panel per coupling J: infinite-width NTK (black), frozen empirical NTK of the C = 128 network (blue), the network trained by
gradient descent (orange) and by MinSR, B = 256 (purple); thick translucent lines: the fitted power laws, with their exponents
listed in each panel.  Grey band: fit window of the gradient flows (from 1e5 steps to the end of the data, at most 1e8, above
1e-12; the band runs to the latest end); purple band: the MinSR window 1e5 - 1e6 steps.

Reads data/annni/infinite_width_N16.npz, frozen_ntk_N16.npz and trained_N16/*.npz (compute/annni/collect.py).
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
import _annni as A

SERIES = (('infinite', A.INK, r'$C=\infty$', 1.6), ('frozen_C128', A.BLUE, 'NTK', 1.3), ('grad_desc', A.ORANGE, r'Grad.\ desc.', 1.3),
          ('minsr', A.PURPLE, 'MinSR', 1.3))
WIDE_SHADE = dict(color='#000000', alpha=0.07, lw=0)
MINSR_SHADE = dict(color=A.PURPLE, alpha=0.13, lw=0)


def fitted(c, key):
    """(slope, lo, hi, prefactor) as in Fig. 9(d), with the window used and the prefactor for drawing; None without a slope."""
    x, E = c[key]
    ok = np.isfinite(E) & (E > 0) & (x > 0)
    x, E = x[ok], E[ok]
    if key == 'minsr':
        s = A.late_slope(x, E)
        if not np.isfinite(s):
            return None
        lo, hi = A.WIN[0], min(A.WIN[1], x[-1])
    else:
        f = A.wide_fit(x, E)
        if f is None:
            return None
        s, lo, hi = f
    k = (x >= lo) & (x <= hi)
    return s, lo, hi, float(np.exp(np.mean(np.log(E[k]) + s * np.log(x[k]))))


def main():
    A.setup()
    nc, nr = 4, 2
    H = 4.9
    fig, axes = plt.subplots(nr, nc, figsize=(7.1, H), gridspec_kw=dict(hspace=0.32, wspace=0.3, left=0.075, right=0.985,
                                                                         bottom=0.45 / H, top=1 - 0.62 / H))
    axes = axes.ravel()
    for ax, J in zip(axes, A.SWEEP):
        c = A.curves(J)
        wide_hi, wide_lo, lo_y, hi_y, txt = 0.0, None, np.inf, 0.0, []
        for key, col, name, lw in SERIES:
            if key not in c:
                continue
            x, E = c[key]
            ok = np.isfinite(E) & (E > 0) & (x > 0)
            ax.loglog(x[ok], E[ok], color=col, lw=lw, zorder=5 if key == 'infinite' else 3)
            m = ok & (x >= 10) & (x <= 1e8) & (E > 1e-14)
            if m.any():
                lo_y, hi_y = min(lo_y, E[m].min()), max(hi_y, E[m].max())
            f = fitted(c, key)
            if f is None:
                continue
            s, a, b, pre = f
            if key != 'minsr':
                wide_lo, wide_hi = a, max(wide_hi, b)
            xx = np.geomspace(a, b, 20)
            ax.loglog(xx, pre * xx**(-s), color=col, lw=4.0, alpha=0.35, solid_capstyle='butt', zorder=6)
            txt.append((f'{name}: {s:.2f}', col))
            print(f'J={J:g} {key}: slope {s:.2f} on [{a:.0e}, {b:.1e}]')
        if wide_lo is not None:
            ax.axvspan(wide_lo, wide_hi, zorder=0, **WIDE_SHADE)
        ax.axvspan(*A.WIN, zorder=0, **MINSR_SHADE)
        ax.set(xlim=(10, 2e8), ylim=(max(lo_y / 5, 1e-14), hi_y * 2))
        ax.set_title(f'$J={J:g}$', fontsize=7.5, pad=2)
        ax.tick_params(labelsize=5.5, length=2, pad=1)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e2, 1e4, 1e6, 1e8]))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=5))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        for i, (t, col) in enumerate(txt):                           # the exponents, in the empty upper right of the panel
            ax.text(0.97, 0.965 - 0.068 * i, t, transform=ax.transAxes, fontsize=5.3, color=col, ha='right', va='top', zorder=8)
    for r in range(nr):
        axes[r * nc].set_ylabel(r'$(E-E_0)/N$', fontsize=6.5)
    for ax in axes[nc:]:
        ax.set_xlabel('steps', fontsize=6.5)
    hd = [Line2D([], [], color=A.INK, lw=1.6, label=r'$C=\infty$ NTK'), Line2D([], [], color=A.BLUE, lw=1.3, label=r'$C=128$ NTK'),
          Line2D([], [], color=A.ORANGE, lw=1.3, label=r'Grad.\ desc.'), Line2D([], [], color=A.PURPLE, lw=1.3, label=r'MinSR, $B=256$'),
          Line2D([], [], color=A.MUTED, lw=4.0, alpha=0.5, label='power-law fits'),
          Patch(label=r'fit window: $C=\infty$, NTK, grad.\ desc.', **WIDE_SHADE), Patch(label='fit window: MinSR', **MINSR_SHADE)]
    fig.legend(handles=hd, loc='upper center', bbox_to_anchor=(0.5, 0.997), ncol=4, fontsize=6.6, handlelength=2.0, columnspacing=1.6,
               labelspacing=0.35)
    style.save(fig, 'fig14_annni_fits')


if __name__ == '__main__':
    main()
