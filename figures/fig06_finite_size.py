"""Figure 6: finite-size effects on the task exponent.  The slope beta = -d ln E / d ln t of the infinite-width kernel on the pinned
TFIM chain against J for N = 12 ... 28 (blue, dark = large; N = 16, the size of the other figures, thicker) and its N -> infinity
limit (black): at every coupling the straight line in 1/N through the sizes N >= 18, evaluated at 1/N = 0.  Inset: the slope at the
critical point J = 1 against 1/N with that line.

Fit window per coupling: that of Fig. 3(d), t = 10 to the end of the usable data at N = 16, ended for every size where the data of
the shortest flow end (so that all sizes are fitted on the same window).

Reads data/tfim_chain/infinite_width.npz, frozen_kernels.npz.
"""
import numpy as np
import matplotlib.colors as mc
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

import style
import _tfim_chain as tc
from _tfim_chain import T, INK, MUTED

NS = (12, 14, 16, 18, 20, 22, 24, 26, 28)
JC, NFIT = 1.0, 18                         # the critical coupling; the 1/N line is fitted to N >= NFIT
TAU_MIN = 1e5                              # flows converged to an earlier time do not resolve the window and are left out


def tone(n):
    return tuple(1 - (0.22 + 0.78 * NS.index(n) / (len(NS) - 1)) * (1 - np.array(mc.to_rgb('#0e3d7e'))))


def flow(n, J):
    """(t, E) of the infinite-width flow at size n (converged range, E > 0), or None."""
    r = tc.infinite_flow(J, n)
    if r is None or r[3] < TAU_MIN:
        return None
    t, E = r[0], r[1]
    return t[E > 0], E[E > 0]


def slopes(n, windows):
    """({J: slope}, {J: end of the fit}) of the infinite-width flow at size n on the log grid T, clipped to the data."""
    out, ends = {}, {}
    for J, w in windows.items():
        r = flow(n, J)
        if r is not None:
            E = np.exp(np.interp(np.log(T), np.log(r[0]), np.log(r[1]), left=np.nan, right=np.nan))
            out[J], ends[J] = -tc.fit(T, E, *w), float(min(w[1], r[0][-1]))
    return out, ends


def fig3_windows():
    """{J: (10, end)}: the fit windows of Fig. 3(d) (N = 16, infinite width and the C = 32 network)."""
    return {J: (tc.TLO, tc.fit_end(tc.infinite(J)[0], tc.frozen(J, 'C32'))) for J in tc.JD}


def inverse_n_limit(sl):
    """{J: (N -> infinity value, slope in 1/N)} from the straight line in 1/N through the sizes N >= NFIT (at least three)."""
    out = {}
    for J in sorted({J for n in NS for J in sl[n]}):
        ns = np.array([n for n in NS if J in sl[n]])
        y = np.array([sl[n][J] for n in ns])
        k = ns >= NFIT
        if k.sum() >= 3:
            a, b = np.polyfit(1 / ns[k], y[k], 1)
            out[J] = (float(b), float(a))
    return out


def critical_inset(ax, sl, rect=(0.595, 0.6, 0.38, 0.33)):
    """The slope at J = JC against 1/N (points of the main panel) and the straight line in 1/N through N >= NFIT."""
    ns = [n for n in NS if JC in sl[n]]
    x, y = np.array([1 / n for n in ns]), np.array([sl[n][JC] for n in ns])
    k = np.array(ns) >= NFIT
    a, b = np.polyfit(x[k], y[k], 1)
    ins = ax.inset_axes(list(rect), zorder=12)
    ins.set_facecolor('white')
    xx = np.linspace(0, 1.04 / ns[0], 40)
    ins.plot(xx, a * xx + b, color=INK, lw=0.8, ls=(0, (3, 1.6)), zorder=2)
    for n, xi, yi in zip(ns, x, y):
        ins.plot(xi, yi, 'o', color=tone(n), ms=2.7 if n == 16 else 2.4, mew=0, zorder=3)
    ins.plot(0, b, 'o', ms=3.0, mfc=INK, mec=INK, mew=0.8, clip_on=False, zorder=5)
    hd = [Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 1.6)), marker='o', ms=3.0, mfc=INK, mew=0.8,
                 label=f'$1/N$ fit, $N\\geq{NFIT}$:\n{b:.2f}')]
    ins.legend(handles=hd, loc='lower right', fontsize=5.1, handlelength=1.9, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.2,
               frameon=False)
    ins.set(xlim=(0, 0.092), ylim=(0, 0.92), xticks=[0, 0.04, 0.08], yticks=[0, 0.4, 0.8])
    ins.set_xticklabels(['0', '0.04', '0.08'])
    ins.tick_params(labelsize=5.4, length=1.8, pad=1.2)
    ins.set_xlabel('$1/N$', fontsize=6.0, labelpad=0.5)
    ins.set_ylabel(r'slope $\beta$', fontsize=6.0, labelpad=1.0)
    ins.set_title(f'critical point $J={JC:g}$', fontsize=6.2, pad=2)
    for side in ('top', 'right'):
        ins.spines[side].set_visible(True)
    for sp in ins.spines.values():
        sp.set_linewidth(0.6)
    return b


def main():
    tc.setup()
    w3 = fig3_windows()
    own = {n: slopes(n, w3)[1] for n in NS}                          # where each size's data end
    windows = {J: (w[0], min(own[n][J] for n in NS if J in own[n])) for J, w in w3.items()}
    sl = {n: slopes(n, windows)[0] for n in NS}
    inv = inverse_n_limit(sl)

    fig, ax = plt.subplots(figsize=(3.4, 2.65), gridspec_kw=dict(left=0.14, right=0.985, bottom=0.145, top=0.975))
    ax.axvspan(1.0, 9, color='#000000', alpha=0.05, lw=0)
    ax.axhline(1, xmin=0.235, color=MUTED, lw=0.6, ls=':')          # (not through the legend)
    for n in NS:
        ax.plot(list(sl[n]), list(sl[n].values()), color=tone(n), lw=1.6 if n == 16 else 1.1, marker='o', ms=2.4)
    Js = sorted(inv)
    est = [inv[J][0] for J in Js]
    ax.plot(Js, est, color=INK, lw=1.3, zorder=8)
    ax.plot(Js, est, 'o', color=INK, ms=2.6, mew=0.9, zorder=9)
    ax.set(xscale='log', xlim=(0.28, 4.4), ylim=(0, 2.5), xlabel='$J$', ylabel=r'slope $\beta$', yticks=[0, 0.5, 1, 1.5, 2])
    ax.set_xticks([0.3, 0.4, 0.5, 0.7, 1, 1.5, 2, 3, 4]); ax.set_xticklabels(['0.3', '0.4', '0.5', '0.7', '1', '1.5', '2', '3', '4'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.text(0.985, 0.03, 'ordered', transform=ax.transAxes, fontsize=6.2, color=MUTED, ha='right', va='bottom')
    h = [Line2D([], [], color=tone(n), lw=1.6 if n == 16 else 1.1, marker='o', ms=2.4, label=f'$N={n}$') for n in NS]
    h += [Line2D([], [], color=INK, lw=1.3, marker='o', ms=2.6, label=r'$N\to\infty$')]
    ax.legend(handles=h, loc='lower left', ncol=1, fontsize=6.0, handlelength=1.6, labelspacing=0.12, frameon=False, borderaxespad=0.3)
    b = critical_inset(ax, sl)
    style.save(fig, 'fig06_finite_size')
    print(f'J = {JC:g}: straight line in 1/N (N >= {NFIT}) -> {b:.3f}')
    print('J     window end | slope at N = ' + ', '.join(map(str, NS)) + ' | N -> infinity')
    for J, w in windows.items():
        print(f'{J:<5g} {w[1]:.1e} | ' + ' '.join(f'{sl[n].get(J, np.nan):.2f}' for n in NS) + f' | {inv[J][0]:.3f}')


if __name__ == '__main__':
    main()
