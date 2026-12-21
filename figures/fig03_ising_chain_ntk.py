"""Figure 3: finite against infinite width for the frozen NTK on the pinned TFIM chain, N = 16.

(a) J = 0.5: cumulative target weight P(omega) below the rate omega of the infinite-width kernel, with its power-law fit (slope
    beta); below, the number of modes faster than omega, N(omega) ~ omega^(-1/alpha).  Both fitted on the shaded window.
(b) J = 0.5, (c) J = 0.9: (E - E0)/N of the infinite-width kernel (black) and of frozen networks at initialisation of widths
    C = 32 ... 2048 (blue; C >= 512 with channels in groups of 32) against t = tau omega_max; dashed: power law fitted to the
    infinite-width curve on 1e2 < t < 1e4.
(d) Exponents against J, each fitted from t = 10 to the end of the data (Fig. 11): task beta (open circles) with the perturbative
    prediction min(s/alpha, 2) of the paramagnet (Eq. (38), J0 = 1.92) and the ordered-phase value 1; width exponent of
    E_C - E_inf (C = 32, filled squares, only where the network is width-limited) with 1 - 1/alpha; batch exponent of the noise
    kernel (triangles) with 2 - 1/alpha; alpha of panel (a).  Brackets: width- and task-limited couplings.

Reads data/tfim_chain/dense_spectrum_N16_J0.5.npz, infinite_width.npz, frozen_kernels.npz, noise_kernels.npz.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

import style
import _tfim_chain as tc
from _tfim_chain import T, TLO, AWIN, INK, MUTED, BLUE, TEAL, BLUES

NETS = {32: 'C32', 128: 'C128', 512: 'C512k32', 2048: 'C2048k32'}
J_B, J_C = 0.5, 0.9
J0_PT = 1.92                                       # Eq. (38): J0 = 4 exp(-kappa), kappa = 0.733 (Eq. (B3))


def main():
    tc.setup()
    H = 2.4
    fig = plt.figure(figsize=(7.2, H))
    gs = fig.add_gridspec(2, 4, height_ratios=(1.7, 1.15), width_ratios=(1, 1, 1, 1.05), hspace=0.42, wspace=0.48,
                          left=0.075, right=0.99, bottom=0.4 / H, top=2.15 / H)
    axa, axa2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    axb, axc, axd = fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[:, 2]), fig.add_subplot(gs[:, 3])

    # (a) target spectrum and mode counting, J = 0.5
    sp = tc.spectral_exponents()
    lo, hi = AWIN
    xx = np.array([lo / 3, hi * 3])
    oo, c2 = tc.dense_spectrum()
    x, P = tc.target_cumulative(oo, c2)
    axa.loglog(x, P, color=INK, lw=1.2, drawstyle='steps-post')
    k = (x >= lo) & (x <= hi)
    pa = np.polyfit(np.log(x[k]), np.log(P[k]), 1)
    axa.loglog(xx, np.exp(np.polyval(pa, np.log(xx))), color=MUTED, lw=1.0, ls='--')
    axa.text(0.05, 0.93, rf'$\beta={sp["beta"]:.1f}$' + f'\n$N={sp["N"]}$', transform=axa.transAxes, fontsize=6.6, va='top')
    xs, K = tc.rank_count(oo)
    axa2.loglog(xs, K, color=INK, lw=1.2, drawstyle='steps-post')
    k = (xs >= lo) & (xs <= hi)
    pk = np.polyfit(np.log(xs[k]), np.log(K[k]), 1)
    axa2.loglog(xx, np.exp(np.polyval(pk, np.log(xx))), color=MUTED, lw=1.0, ls='--')
    axa2.text(0.05, 0.1, rf'$\propto\omega^{{-1/\alpha}}$, $1/\alpha={1 / sp["alpha"]:.1f}$', transform=axa2.transAxes, fontsize=6.3)
    for ax in (axa, axa2):
        ax.axvspan(lo, hi, color='#000000', alpha=0.06, lw=0)
    axa.set(xscale='log', yscale='log', xlim=(1e-7, 1.5), ylim=(1e-11, 3), ylabel=r'$P(\omega)$', title=r'$J=0.5$', yticks=[1e-10, 1e-6, 1e-2])
    axa.tick_params(labelbottom=False)
    axa.text(-0.34, 1.04, style.panel(0), transform=axa.transAxes, fontweight='bold')
    axa2.set(xscale='log', yscale='log', xlim=(1e-7, 1.5), ylim=(0.7, 3e4), xlabel=r'rate $\omega/\omega_{\max}$', ylabel=r'$\mathcal{N}(\omega)$', yticks=[1, 1e2, 1e4])

    # (b), (c) learning curves
    for i, (ax, J) in enumerate(((axb, J_B), (axc, J_C))):
        Ei, omd = tc.infinite(J)
        ax.loglog(T, Ei, color=INK, lw=1.8, label=r'$C=\infty$', zorder=5)
        for C, name in NETS.items():
            ax.loglog(T, tc.frozen(J, name), color=BLUES[C], lw=1.3, label=f'$C={C}$')
        t0, t1 = 1e2, 1e4                                            # guide: power law fitted to E_inf on 1e2 < t < 1e4
        sl = -tc.fit(T, Ei, t0, t1)
        y0 = tc.at(T, Ei, 1e3) * 0.15
        ax.loglog([t0, t1], [y0 * 10**sl, y0 * 10**(-sl)], color=MUTED, lw=0.9, ls='--')
        ax.text(t0 * 0.9, y0 * 10**sl * 0.5, rf'$\propto t^{{-{sl:.1f}}}$', fontsize=6.3, color=INK, ha='right', va='top')
        ax.set(xlim=(0.1, 1e5), ylim=(1e-11, 1) if J == 0.5 else (1e-8, 1), xlabel=r'$t=\tau\,\omega_{\max}$', title=f'$J={J:g}$, $N={tc.N}$')
        ax.text(-0.26, 1.04, style.panel(1 + i), transform=ax.transAxes, fontweight='bold')
        print(f'({"bc"[i]}) J = {J:g}: guide slope {sl:.2f}')
    axb.set_ylabel(r'$(E-E_0)/N$')
    hl = {}
    for ax in (axb, axc):                                            # one legend for (b) and (c)
        for h, l in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(l, h)
    order = [r'$C=\infty$'] + [f'$C={C}$' for C in NETS]
    axc.legend([hl[l] for l in order], order, loc='upper right', handlelength=1.4)

    # (d) exponents against J, each on t = 10 ... end of the data
    task, width, rise, wins = {}, {}, {}, {}
    for J in tc.JD:
        Ei, omd = tc.infinite(J)
        Ef = tc.frozen(J, 'C32')
        win = (TLO, tc.fit_end(Ei, Ef))
        wins[J] = win
        task[J] = -tc.fit(T, Ei, *win)
        g = -tc.fit(T, Ef - Ei, *win)
        width[J], rise[J] = g, task[J] - g                           # rise: d log10(E_C / E_inf) / d log10 t on the window
    batch = {}
    for J in tc.JD:
        t, Nk = tc.noise_kernel(J)
        batch[J] = -tc.fit(t, Nk, wins[J][0], min(wins[J][1], t[-1]))
    al = sp['alpha']
    axd.axvspan(1.0, 4.6, color='#000000', alpha=0.05, lw=0)
    axd.text(4.3, 2.12, 'ordered', fontsize=6.2, color=MUTED, ha='right')
    axd.axhline(1 - 1 / al, color=BLUE, lw=1.3)
    axd.axhline(2 - 1 / al, color=TEAL, lw=1.3)
    phi = (1 + 5**0.5) / 2                                           # paramagnet: beta = min(s(J)/alpha, 2), s = (2/ln phi) ln(J0/J) - 1
    Jpt = np.exp(np.linspace(np.log(0.28), np.log(1.0), 200))
    axd.plot(Jpt, np.minimum((2 / np.log(phi) * np.log(J0_PT / Jpt) - 1) / al, 2.0), color=INK, lw=1.3)
    axd.plot([2.0, 4.6], [1.0, 1.0], color=INK, lw=1.3)              # deep in the ordered phase: 1/tau (Appendix C)
    axd.text(2.04, 1.03, r'$1$', color=INK, fontsize=5.6, ha='left', va='bottom')
    axd.plot(list(task), list(task.values()), 'o', color=INK, ms=3.2, mfc='white', mew=0.9)
    for J, g in width.items():                                       # only where width-limited (E_C / E_inf rising)
        if rise[J] >= tc.RISE_MIN:
            axd.plot(J, g, 's', color=BLUE, ms=3.2, mfc=BLUE, mew=0.9)
    axd.plot(list(batch), list(batch.values()), '^', color=TEAL, ms=3.4, mfc='white', mew=0.9)
    axd.text(4.4, 1 - 1 / al - 0.03, r'$1-1/\alpha$', color=BLUE, fontsize=5.6, ha='right', va='top')
    axd.text(4.4, 2 - 1 / al + 0.03, r'$2-1/\alpha$', color=TEAL, fontsize=5.6, ha='right', va='bottom')
    kl = dict(fontsize=5.4, handlelength=1.3, handletextpad=0.5, labelspacing=0.22, borderaxespad=0.2, borderpad=0.3)
    hd = [Line2D([], [], color=TEAL, lw=0, marker='^', ms=3.4, mfc='white', mew=0.9),
          Line2D([], [], color=BLUE, lw=0, marker='s', ms=3.2, mew=0.9, mfc=BLUE),
          Line2D([], [], color=INK, lw=0, marker='o', ms=3.2, mfc='white', mew=0.9),
          Line2D([], [], color=INK, lw=1.3)]
    axd.legend(hd, ['batch', 'width', 'task, $N=16$', r'task, $\min(\mathfrak{s}/\alpha,2)$'], loc='lower left', **kl)
    axd.set(xlabel='$J$', ylabel='exponent', xlim=(0.28, 4.6), ylim=(0, 2.25), xscale='log', yticks=[0, 0.5, 1, 1.5, 2])
    axd.set_xticks([0.3, 0.5, 1, 2, 4]); axd.set_xticklabels(['0.3', '0.5', '1', '2', '4']); axd.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axd.text(-0.27, 1.04, style.panel(3), transform=axd.transAxes, fontweight='bold')
    # brackets above (d): couplings whose C = 32 network is width-limited (blue) or task-limited (grey), joined halfway
    # (geometrically) between neighbouring couplings of the two kinds
    spans = []                                                       # [width-limited?, first J, last J]
    for J in sorted(rise):
        lim = bool(rise[J] >= tc.RISE_MIN)
        if spans and spans[-1][0] == lim:
            spans[-1][2] = J
        else:
            spans.append([lim, J, J])
    x_lo, x_hi = axd.get_xlim()
    tr = axd.get_xaxis_transform()
    for i, (lim, a, b) in enumerate(spans):
        x0 = x_lo if i == 0 else np.sqrt(spans[i - 1][2] * a) * 1.03
        x1 = x_hi if i == len(spans) - 1 else np.sqrt(b * spans[i + 1][1]) / 1.03
        col = BLUE if lim else MUTED
        axd.plot([x0, x0, x1, x1], [1.008, 1.024, 1.024, 1.008], transform=tr, color=col, lw=0.7, clip_on=False)
        axd.text(np.sqrt(x0 * x1), 1.034, 'width-\nlimited' if lim else 'task-\nlimited', transform=tr, ha='center', va='bottom',
                 fontsize=5.2, linespacing=0.9, color=col)

    style.save(fig, 'fig03_ising_chain_ntk')
    print(f"(a) J = 0.5: beta = {sp['beta']:.3f}, alpha = {sp['alpha']:.3f}")
    for J in tc.JD:
        print(f'J = {J:g}: window 10 - {wins[J][1]:.2g}; task {task[J]:.2f}, width {width[J]:.2f} '
              f'({"width" if rise[J] >= tc.RISE_MIN else "task"}-limited), batch {batch[J]:.2f}')


if __name__ == '__main__':
    main()
