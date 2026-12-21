"""Figure 8 (Appendix G 2): the scaling laws for the chain with a sign problem, Eq. (G6), N = 16, phi = 30 degrees, learned by
separate amplitude and phase networks (cosine CNN without biases); the analogue of Fig. 3.

  (a) J = 0.2: target weight P(omega) on modes slower than omega (infinite width, VMC metric) for log psi0 on the branch of
      perturbation theory (black, power-law fit dashed) and for its principal value with the cut in the middle of the phases (red);
      below, the number of modes N(omega) faster than omega ~ omega^(-1/alpha).  Both fitted on the shaded window.
  (b) J = 0.2, (c) J = 0.4: (E - E0)/N of the infinite-width kernel (black) and of frozen networks at initialisation,
      C = 32, 128, 512 (blue), with power-law guides.
  (d) exponents against J, all fitted on t = 1e3 to the end of the valid C = 32 data: task (circles, slope of E_inf), width
      (squares, slope of E_32 - E_inf, drawn where width-limited) and batch (triangles, slope of the noise kernel).  Lines:
      1 - 1/alpha, 2 - 1/alpha with alpha of panel (a), and beta = a log(J0/J) fitted on 0.1 <= J <= 0.4, capped at 2.  Brackets:
      the width- and task-limited couplings; shaded: the ordered phase.

Reads data/sign_problem/infinite_width_N16.npz and finite_width_N16.npz (via _sign_problem.py).
"""
import math

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

import style
import _sign_problem as sp
from _sign_problem import T, AWIN, INK, MUTED, RED, BLUES, TEAL, BLUE, at, fit, powerlaw

JB, JC = 0.2, 0.4                                                    # couplings of panels (a), (b) and (c)
JC_TRANSITION = 0.43                                                 # crossing of N x gap on 8 to 14 sites


def draw_spectrum(top, bottom, d):
    """Panel (a): P(omega) on the perturbative branch and for the principal value, and the mode count."""
    s = d['spectrum']
    lo, hi = AWIN
    xx = np.array([lo / 3, hi * 3])
    fs = 5.8
    x, P = s.cumulative()
    top.loglog(x, P, color=INK, lw=1.2, drawstyle='steps-post', zorder=3)
    top.loglog(xx, powerlaw(x, P, lo, hi)(xx), color=MUTED, lw=1.0, ls='--', zorder=4)
    xp, Pp = s.cumulative('principal')
    top.loglog(xp, Pp, color=RED, lw=1.3, drawstyle='steps-post', zorder=2)
    xs, K = s.rank()
    bottom.loglog(xs, K, color=INK, lw=1.2, drawstyle='steps-post')
    bottom.loglog(xx, powerlaw(xs, K, lo, hi)(xx), color=MUTED, lw=1.0, ls='--')
    for ax in (top, bottom):
        ax.axvspan(lo, hi, color='#000000', alpha=0.06, lw=0)
        ax.set_xlim(1e-7, 1.5)
    top.text(0.97, 0.05, f'perturbative\nbranch, $\\beta={d["beta"]:.1f}$', transform=top.transAxes, fontsize=fs, va='bottom', ha='right', color=INK)
    top.text(0.04, 0.86, f'principal branch,\n$\\beta={s.exponents("principal")["beta"]:.2f}$', transform=top.transAxes, fontsize=fs, va='top', color=RED)
    bottom.text(0.05, 0.1, rf'$\propto\omega^{{-1/\alpha}}$, $1/\alpha={1 / d["alpha"]:.1f}$', transform=bottom.transAxes, fontsize=fs + 0.5)
    top.set(ylim=(1e-11, 5), yticks=[1e-10, 1e-6, 1e-2])
    bottom.set(ylim=(0.7, 2e4), yticks=[1, 1e2, 1e4])
    top.tick_params(labelbottom=False)


def draw_curves(ax, d, tail=False):
    """Panels (b), (c): E(t) at infinite width and for the frozen networks, with the infinite-width slope on 1e2 < t < 1e4 (below the
    curve) and, with `tail`, that of the narrowest network on 3e2 < t < 3e4 (above it)."""
    fs = 6.3
    ax.loglog(T, d['Ei'], color=INK, lw=1.8, label=r'$C=\infty$', zorder=5)
    for C, E in d['Ef'].items():
        ax.loglog(T, E, color=BLUES[C], lw=1.3, label=f'$C={C}$')
    guides = [(d['Ei'], 1e2, 1e4, 0.15, False)] + ([(d['Ef'][32], 3e2, 3e4, 2.5, True)] if tail else [])
    for E, t0, t1, factor, above in guides:
        sl = -fit(T, E, t0, t1)
        tm = math.sqrt(t0 * t1)
        y0 = at(tm, E) * factor
        ax.loglog([t0, t1], [y0 * 10**sl, y0 * 10**(-sl)], color=MUTED, lw=0.9, ls='--')
        if above:
            ax.text(t0 * 2.5, y0 * 4**sl * 1.5, rf'$\propto t^{{-{sl:.1f}}}$', fontsize=fs, color=INK, ha='left', va='bottom')
        else:
            ax.text(t0 * 0.9, y0 * 10**sl * 0.5, rf'$\propto t^{{-{sl:.1f}}}$', fontsize=fs, color=INK, ha='right', va='top')
    ax.set(xlim=(0.1, 1e5))


def task_line(ax, data):
    """The black line of panel (d): beta = a ln(J0 / J) through the task exponents with 0.1 <= J <= 0.4, capped at 2.  Returns (a, J0)."""
    x = [J for J in data if 0.0999 <= J <= 0.4001]
    slope, c = np.polyfit(np.log(x), [data[J]['task'] for J in x], 1)
    J = np.geomspace(min(data) * 0.85, max(data), 300)
    ax.plot(J, np.minimum(slope * np.log(J) + c, 2.0), color=INK, lw=1.3)
    return float(-slope), float(math.exp(-c / slope))


def draw_exponents(ax, data, alpha):
    """Panel (d).  Returns (a, J0) of the task line."""
    Js = list(data)
    right = max(Js) * 1.12
    ax.axvspan(JC_TRANSITION, right, color='#000000', alpha=0.05, lw=0)
    fs, ms = 5.6, 3.2
    ax.text(math.sqrt(JC_TRANSITION * right), 1.25, 'ordered', fontsize=fs + 0.6, color=MUTED, ha='center', va='center', rotation=90)
    ax.axhline(1 - 1 / alpha, color=BLUE, lw=1.3)
    ax.axhline(2 - 1 / alpha, color=TEAL, lw=1.3)
    out = task_line(ax, data)
    ax.plot(Js, [data[J]['task'] for J in Js], 'o', color=INK, ms=ms, mfc='white', mew=0.9, zorder=5)
    for J in Js:                                                     # width exponents only where width-limited
        if data[J]['width_limited']:
            ax.plot(J, data[J]['width'], 's', color=BLUE, ms=ms, mfc=BLUE, mew=0.9, zorder=4)
    ax.plot(Js, [data[J]['batch'] for J in Js], '^', color=TEAL, ms=ms + 0.2, mfc='white', mew=0.9)
    hd = [Line2D([], [], color=BLUE, lw=1.3, marker='s', ms=ms, mfc=BLUE, mew=0.9, label=r'width $1-1/\alpha$'),
          Line2D([], [], color=TEAL, lw=1.3, marker='^', ms=ms + 0.2, mfc='white', mew=0.9, label=r'batch $2-1/\alpha$'),
          Line2D([], [], color=INK, lw=1.3, marker='o', ms=ms, mfc='white', mew=0.9, label=r'task $\beta=a\,\log(J_0/J)$')]
    ax.legend(handles=hd, loc='lower left', fontsize=fs, handlelength=1.6, labelspacing=0.25, borderaxespad=0.3)
    ax.set(xlabel='$J$', ylabel='exponent', xlim=(min(Js) * 0.85, right), ylim=(0, 2.6), xscale='log', yticks=[0, 0.5, 1, 1.5, 2, 2.5])
    ticks = [J for J in (0.03, 0.1, 0.3) if min(Js) <= J <= max(Js)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{J:g}' for J in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    return out


def draw_regions(ax, data):
    """Brackets above panel (d) over the width-limited (blue) and task-limited (grey) couplings, joined halfway (geometrically)
    between neighbouring couplings of the two kinds, as in Fig. 3(d).  Returns the spans."""
    spans = []                                                       # [width-limited?, first J, last J]
    for J in sorted(data):
        k = bool(data[J]['width_limited'])
        if spans and spans[-1][0] == k:
            spans[-1][2] = J
        else:
            spans.append([k, J, J])
    x_lo, x_hi = ax.get_xlim()
    tr = ax.get_xaxis_transform()
    for i, (k, a, b) in enumerate(spans):
        x0 = x_lo if i == 0 else math.sqrt(spans[i - 1][2] * a) * 1.03
        x1 = x_hi if i == len(spans) - 1 else math.sqrt(b * spans[i + 1][1]) / 1.03
        col = BLUE if k else MUTED
        ax.plot([x0, x0, x1, x1], [1.008, 1.024, 1.024, 1.008], transform=tr, color=col, lw=0.7, clip_on=False)
        ax.text(math.sqrt(x0 * x1), 1.034, 'width-\nlimited' if k else 'task-\nlimited', transform=tr, ha='center', va='bottom',
                fontsize=5.2, linespacing=0.9, color=col)
    return [(k, a, b) for k, a, b in spans]


def main():
    style.apply()
    data = {J: sp.analyse(J) for J in sp.couplings()}
    plt.rcParams.update(sp.SMALL)
    fig = plt.figure(figsize=(7.2, 2.5))
    gs = fig.add_gridspec(2, 4, height_ratios=(1.7, 1.15), width_ratios=(1, 1, 1, 1.05), hspace=0.42, wspace=0.48, left=0.075, right=0.99,
                          bottom=0.16, top=0.88)
    axa, axa2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    axb, axc, axd = fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[:, 2]), fig.add_subplot(gs[:, 3])
    draw_spectrum(axa, axa2, data[JB])
    axa.set(title=f'$J={JB:g}$', ylabel=r'$P(\omega)$')
    axa2.set(xlabel=r'rate $\omega/\omega_{\max}$', ylabel=r'$\mathcal{N}(\omega)$')
    axa.text(-0.34, 1.04, style.panel(0), transform=axa.transAxes, fontweight='bold')
    for ax, J, i in ((axb, JB, 1), (axc, JC, 2)):
        draw_curves(ax, data[J], tail=i == 1)
        low = math.floor(math.log10(at(1e5, data[J]['Ei']) / 4))
        ax.set(title=f'$J={J:g}$', xlabel=r'$t=\tau\,\omega_{\max}$', ylim=(10.0**low, 1))
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=100 if low % 2 == 0 else 1000))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.text(-0.26, 1.04, style.panel(i), transform=ax.transAxes, fontweight='bold')
    axb.set_ylabel(r'$(E-E_0)/N$')
    axc.legend(loc='upper right', handlelength=1.4)
    a, J0 = draw_exponents(axd, data, data[JB]['alpha'])
    axd.text(-0.27, 1.04, style.panel(3), transform=axd.transAxes, fontweight='bold')
    print('task line: beta = %.4f ln(%.4f / J); regions (width-limited?, first J, last J):' % (a, J0), draw_regions(axd, data))
    print('written', style.save(fig, 'fig08_sign_problem'))


if __name__ == '__main__':
    main()
