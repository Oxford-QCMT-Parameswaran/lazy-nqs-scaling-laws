"""Figure 4: trained networks against their kernels on the pinned TFIM chain, N = 16, against the number of steps (plain gradient
steps at the stability limit for the gradient flows and the kernels; MinSR steps).

(a) J = 0.5, (b) J = 1, (c) J = 2: infinite-width NTK (black); frozen NTK of the C = 128 network at initialisation (blue); the
    network (C = 128, NTK parametrisation) trained by gradient descent (orange); MinSR with batch B = 1024, lambda = 1e-4 (purple).
(d) Late-time slope -d ln E / d ln(steps) against J (ordered phase shaded): the kernels and the trained network fitted from 1e5
    steps (1e6 at 0.85 <= J <= 1.3, where the trained network still bends) to the end of the data, at most 1e8, above
    E = 1e-12; MinSR on 1e5 - 1e6 steps.  The fits are shown in Fig. 13.

Reads data/tfim_chain/infinite_width.npz, frozen_kernels.npz, trained_networks.npz.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

import style
import _tfim_chain as tc
from _tfim_chain import INK, MUTED, BLUE, ORANGE, PURPLE

PANELS = (0.5, 1, 2)
STYLE = {'infinite': dict(color=INK, lw=1.8, label=r'$C=\infty$ NTK', zorder=6),
         'frozen_C128': dict(color=BLUE, lw=1.4, label=r'$C=128$ NTK'),
         'ntk_gd': dict(color=ORANGE, lw=1.4, label=r'Grad.\ desc.'),
         'minsr_M1024': dict(color=PURPLE, lw=1.4, label=r'MinSR, $B=1024$')}
SERIES = {'frozen_C128': ('o', BLUE), 'ntk_gd': ('d', ORANGE), 'minsr_M1024': ('v', PURPLE)}     # markers of (d)
JMAX = 2


def main():
    tc.setup()
    H = 2.50
    fig, axes = plt.subplots(1, 4, figsize=(7.2, H), gridspec_kw=dict(width_ratios=(1, 1, 1, 1.05), wspace=0.36, left=0.075,
                                                                       right=0.995, bottom=0.4125 / H, top=(0.4125 + 1.6225) / H))
    handles = {}
    for i, (ax, J) in enumerate(zip(axes[:3], PANELS)):
        c = tc.curves(J)
        for key, (x, E) in c.items():
            ok = np.isfinite(E) & (E > 0) & (x > 0)
            if ok.sum() < 2 or key not in STYLE:
                continue
            h, = ax.loglog(x[ok], E[ok], **STYLE[key])
            handles.setdefault(key, h)
        ax.set(xlim=(1, 1e8), ylim=(1e-9 if J >= 1 else 1e-11, 1), xlabel='steps', title=f'$J={J:g}$')
        ax.text(-0.3, 1.07, style.panel(i), transform=ax.transAxes, fontweight='bold')
    axes[0].set_ylabel(r'$(E-E_0)/N$')
    fig.legend([handles[k] for k in STYLE], [STYLE[k]['label'] for k in STYLE],
               loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=6.0, handlelength=2.0, columnspacing=1.1, labelspacing=0.3)

    # (d) late-time slope against J
    ax = axes[3]
    inf = {}
    for J in (J for J in tc.JINF if 0.5 <= J <= JMAX):
        t, E, _, _ = tc.infinite_flow(J)
        f = tc.wide_fit(t, E, J)
        if f:
            inf[J] = f[0]
    ax.plot(list(inf), list(inf.values()), color=INK, lw=1.4, marker='o', ms=1.8, zorder=6)
    pts = {k: {} for k in SERIES}
    for J in (J for J in tc.JNET if J <= JMAX):
        c = tc.curves(J)
        for k in SERIES:
            if k in c:
                s, partial = tc.series_slope(c, k, J)
                if np.isfinite(s):
                    pts[k][J] = (s, partial)
    for k, (mk, col) in SERIES.items():
        Jk = sorted(pts[k])
        ax.plot(Jk, [pts[k][J][0] for J in Jk], color=col, lw=0.8, alpha=0.6, ls='-')
        for J in Jk:
            s, partial = pts[k][J]
            ax.plot(J, s, mk, color=col, ms=3.4, mfc='white' if partial else col, mew=0.9)
    xr = (0.46, 2.3)
    ax.axvspan(1.0, xr[1], color='#000000', alpha=0.05, lw=0)
    ax.text(xr[1] * 0.94, 0.2, 'ordered', fontsize=5.8, color=MUTED, ha='right')
    if any(p for d in pts.values() for _, p in d.values()):        # open markers: the run ends inside the MinSR window
        ax.text(0.97, 0.98, 'open: run ends\ninside the window', transform=ax.transAxes, fontsize=5.2, color=MUTED, va='top', ha='right')
    ax.set(xlabel='$J$', ylabel='late-time slope', xlim=xr, ylim=(0, 1.2), xscale='log')
    ticks = [0.5, 0.7, 1, 1.5, 2]
    ax.set_xticks(ticks); ax.set_xticklabels([f'{t:g}' for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.text(-0.3, 1.07, style.panel(3), transform=ax.transAxes, fontweight='bold')
    hd = [Line2D([], [], color=INK, lw=1.4, marker='o', ms=1.8, label=r'$C=\infty$ NTK')]
    names = {'frozen_C128': '$C=128$ NTK', 'ntk_gd': r'Grad.\ desc.', 'minsr_M1024': r'MinSR, $B=1024$'}
    hd += [Line2D([], [], color=col, marker=mk, ls='none', ms=3.4, label=names[k]) for k, (mk, col) in SERIES.items()]
    ax.legend(handles=hd, loc='lower left', fontsize=5.2, handlelength=1.4, labelspacing=0.25, borderaxespad=0.2)
    style.save(fig, 'fig04_trained_networks')
    print('infinite', {f'{J:g}': f'{v:.2f}' for J, v in inf.items()})
    for k, d in pts.items():
        print(k, {f'{J:g}': f'{v[0]:.2f}' + ('*' if v[1] else '') for J, v in d.items()})


if __name__ == '__main__':
    main()
