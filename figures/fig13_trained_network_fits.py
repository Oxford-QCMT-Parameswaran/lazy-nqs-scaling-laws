"""Figure 13: how the late-time slopes of Fig. 4(d) are fitted.  One panel per coupling with trained networks (J = 0.5 ... 4), pinned
TFIM chain, N = 16, colours of Fig. 4.

Black: infinite-width NTK; blue: frozen NTK of the C = 128 network; orange: the network trained by gradient descent; purple: MinSR
with lambda = 1e-4, B = 1024 (solid) and B = 256 (dashed).  Thick translucent lines: the fitted power laws.  Grey band: the window of the kernels and the
trained network (from 1e5 steps, from 1e6 at 0.85 <= J <= 1.3, to the end of each curve's data, at most 1e8, above E = 1e-12; the
band runs to the latest of those ends).  Purple band: the MinSR window 1e5 - 1e6 steps (clipped to the end of the run; dashed fit
and * where the run ends inside it).  The slopes are listed in each panel.

Reads data/tfim_chain/infinite_width.npz, frozen_kernels.npz, trained_networks.npz.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
import _tfim_chain as tc
from _tfim_chain import INK, MUTED, BLUE, ORANGE, PURPLE, WIN

SERIES = (('infinite', INK, r'$C=\infty$', 1.6), ('frozen_C128', BLUE, 'NTK', 1.3), ('ntk_gd', ORANGE, r'Grad.\ desc.', 1.3),
          ('minsr_M1024', PURPLE, r'MinSR$_{1024}$', 1.3), ('minsr_M256', PURPLE, r'MinSR$_{256}$', 1.1))
DASHED = 'minsr_M256'
WIDE_SHADE = dict(color='#000000', alpha=0.07, lw=0)
MINSR_SHADE = dict(color=PURPLE, alpha=0.13, lw=0)


def fitted(c, key, J):
    """(slope, partial, lo, hi, prefactor) of series `key` as in Fig. 4(d), with the window used; None without a slope."""
    x, E = c[key]
    ok = np.isfinite(E) & (E > 0) & (x > 0)
    x, E = x[ok], E[ok]
    if key.startswith('minsr'):
        s, partial = tc.late_slope(x, E)
        if not np.isfinite(s):
            return None
        lo, hi = WIN[0], min(WIN[1], x[-1])
    else:
        f = tc.wide_fit(x, E, J)
        if f is None:
            return None
        (s, lo, hi), partial = f, False
    k = (x >= lo) & (x <= hi)
    return s, partial, lo, hi, float(np.exp(np.mean(np.log(E[k]) + s * np.log(x[k]))))


def main():
    tc.setup()
    JS = tc.JNET
    nc, nr = 5, int(np.ceil(len(JS) / 5))
    H = 7.0
    fig, axes = plt.subplots(nr, nc, figsize=(7.1, H), gridspec_kw=dict(hspace=0.3, wspace=0.3, left=0.075, right=0.985,
                                                                         bottom=0.45 / H, top=1 - 0.62 / H))
    axes = axes.ravel()
    for ax, J in zip(axes, JS):
        c = tc.curves(J)
        wide_hi, wide_lo = 0.0, None
        lo_y, hi_y, txt = np.inf, 0.0, []
        for key, col, name, lw in SERIES:
            if key not in c:
                continue
            x, E = c[key]
            ok = np.isfinite(E) & (E > 0) & (x > 0)
            ax.loglog(x[ok], E[ok], color=col, lw=lw, zorder=5 if key == 'infinite' else 3, ls='--' if key == DASHED else '-')
            m = ok & (x >= 10) & (x <= 1e8)
            if m.any():
                lo_y, hi_y = min(lo_y, E[m].min()), max(hi_y, E[m].max())
            f = fitted(c, key, J)
            if f is None:
                continue
            s, partial, a, b, pre = f
            if not key.startswith('minsr'):
                wide_lo, wide_hi = a, max(wide_hi, b)
            xx = np.geomspace(a, b, 20)
            ax.loglog(xx, pre * xx**(-s), color=col, lw=4.0, alpha=0.35, solid_capstyle='butt', ls='--' if partial else '-', zorder=6)
            txt.append((f'{name}: {s:.2f}' + ('*' if partial else ''), col))
            print(f'J = {J:g}, {key}: slope {s:.2f}{"*" if partial else ""} on [{a:.0e}, {b:.1e}]')
        if wide_lo is not None:
            ax.axvspan(wide_lo, wide_hi, zorder=0, **WIDE_SHADE)
        ax.axvspan(*WIN, zorder=0, **MINSR_SHADE)
        ax.set(xlim=(10, 2e8), ylim=(lo_y / 5, hi_y * 2))
        ax.set_title(f'$J={J:g}$', fontsize=7.5, pad=2)
        ax.tick_params(labelsize=5.5, length=2, pad=1)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e2, 1e4, 1e6, 1e8]))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=5))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        for i, (t, col) in enumerate(txt):                           # the slopes in the empty upper right
            ax.text(0.97, 0.965 - 0.068 * i, t, transform=ax.transAxes, fontsize=5.3, color=col, ha='right', va='top', zorder=8)
        if J > 1:
            ax.text(0.04, 0.04, 'ordered', transform=ax.transAxes, fontsize=5.4, color=MUTED, ha='left', va='bottom')
    for ax in axes[len(JS):]:
        ax.axis('off')
    for r in range(nr):
        axes[r * nc].set_ylabel(r'$(E-E_0)/N$', fontsize=6.5)
    for i in range(len(JS) - nc, len(JS)):
        axes[i].set_xlabel('steps', fontsize=6.5)
    hd = [Line2D([], [], color=INK, lw=1.6, label=r'$C=\infty$ NTK'), Line2D([], [], color=BLUE, lw=1.3, label=r'$C=128$ NTK'),
          Line2D([], [], color=ORANGE, lw=1.3, label=r'Grad.\ desc.'), Line2D([], [], color=PURPLE, lw=1.3, label=r'MinSR, $B=1024$'),
          Line2D([], [], color=PURPLE, lw=1.1, ls='--', label=r'MinSR, $B=256$'),
          Line2D([], [], color=MUTED, lw=4.0, alpha=0.5, label='power-law fits'),
          Patch(label=r'fit window: $C=\infty$, NTK, grad.\ desc.', **WIDE_SHADE),
          Patch(label='fit window: MinSR', **MINSR_SHADE)]
    fig.legend(handles=hd, loc='upper center', bbox_to_anchor=(0.5, 0.997), ncol=4, fontsize=6.6, handlelength=2.0, columnspacing=1.6,
               labelspacing=0.35)
    style.save(fig, 'fig13_trained_network_fits')


if __name__ == '__main__':
    main()
