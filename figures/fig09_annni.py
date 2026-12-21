"""Figure 9: learning dynamics of the CNN with the power-law filter on the ground state of the ANNNI chain, Eq. (H1) (N = 16, open).

(a) J = 1, (b) J = 4, (c) J = 16: energy error per site against the number of steps for the infinite-width NTK (black), the
frozen empirical NTK of networks with C = 64 and 128 channels (blue), the NTK-parametrised C = 128 network trained by gradient
descent (orange) and by MinSR with batch B = 256 (purple).  (d) Late-time exponents against J: gradient flows fitted from 1e5 steps
to the end of their data (at most 1e8, above 1e-12), MinSR on 1e5 - 1e6 steps; the fits are shown in Fig. 14.

Reads data/annni/infinite_width_N16.npz, frozen_ntk_N16.npz and trained_N16/*.npz (compute/annni/collect.py).
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

import style
import _annni as A

PANELS = (1.0, 4.0, 16.0)


def main():
    A.setup()
    H = 2.62
    fig, axes = plt.subplots(1, 4, figsize=(7.2, H), gridspec_kw=dict(width_ratios=(1, 1, 1, 1.05), wspace=0.36, left=0.075,
                                                                       right=0.995, bottom=0.4125 / H, top=(0.4125 + 1.6225) / H))
    handles = {}
    for i, (ax, J) in enumerate(zip(axes[:3], PANELS)):
        for key, (x, E) in A.curves(J).items():
            h, = ax.loglog(x, E, **A.STYLE[key])
            handles.setdefault(key, h)
        ax.set(xlim=(1, 1e8), ylim=(1e-11, 1), xlabel='steps', title=f'$J={J:g}$')
        ax.text(-0.3, 1.07, style.panel(i), transform=ax.transAxes, fontweight='bold')
    axes[0].set_ylabel(r'$(E-E_0)/N$')
    fig.legend(list(handles.values()), [A.STYLE[k]['label'] for k in handles], loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3,
               fontsize=6.0, handlelength=2.0, columnspacing=1.1, labelspacing=0.3)

    # (d) late-time exponents against J
    ax = axes[3]
    inf = {}
    for J in A.SWEEP:
        f = A.wide_fit(A.T, A.infinite(J)[0])
        if f:
            inf[J] = f[0]
    ax.plot(list(inf), list(inf.values()), color=A.INK, lw=1.4, marker='o', ms=1.8, zorder=6)
    series = {'frozen_C128': ('o', A.BLUE), 'grad_desc': ('d', A.ORANGE), 'minsr': ('^', A.PURPLE)}
    pts = {k: {} for k in series}
    for J in A.SWEEP:
        c = A.curves(J)
        for k in series:
            if k in c:
                s = A.series_slope(c, k)
                if np.isfinite(s):
                    pts[k][J] = s
    for k, (mk, col) in series.items():
        Jk = sorted(pts[k])
        ax.plot(Jk, [pts[k][J] for J in Jk], color=col, lw=0.8, alpha=0.6)
        for J in Jk:
            ax.plot(J, pts[k][J], mk, color=col, ms=3.4, mfc=col, mew=0.9)
    vals = list(inf.values()) + [v for d in pts.values() for v in d.values()]
    ax.set(xlabel='$J$', ylabel='late-time slope', xlim=(0.4, 80), ylim=(0, max(1.6, np.ceil(max(vals) * 10 + 1) / 10)), xscale='log')
    ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels(['0.5', '1', '2', '4', '8', '16', '32', '64'], fontsize=6.5)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.text(-0.3, 1.07, style.panel(3), transform=ax.transAxes, fontweight='bold')
    names = {'frozen_C128': r'$C=128$ NTK', 'grad_desc': r'Grad.\ desc.', 'minsr': 'MinSR'}
    hd = [Line2D([], [], color=A.INK, lw=1.4, marker='o', ms=1.8, label=r'$C=\infty$ NTK')]
    hd += [Line2D([], [], color=col, marker=mk, ls='none', ms=3.4, label=names[k]) for k, (mk, col) in series.items()]
    ax.legend(handles=hd, loc='lower left', fontsize=5.2, handlelength=1.4, labelspacing=0.25, borderaxespad=0.2)

    style.save(fig, 'fig09_annni')
    print('late-time slopes: infinite width', {f'{J:g}': round(v, 2) for J, v in inf.items()})
    for k, d in pts.items():
        print(f'  {k}', {f'{J:g}': round(v, 2) for J, v in d.items()})


if __name__ == '__main__':
    main()
