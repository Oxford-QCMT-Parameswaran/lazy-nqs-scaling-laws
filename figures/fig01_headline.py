"""Figure 1: scaling laws of lazy training on the pinned TFIM chain, J = 0.5, N = 16.

(a) (E - E0)/N against steps: infinite-width NTK (black), frozen NTK of the C = 128 network (blue), the network trained by gradient
    descent (orange) and by MinSR (purple; B = 256, lambda = 1e-6).  Dashed: the theory slopes tau^-beta, beta from P(omega) of the
    dense spectrum (Fig. 3(a)), through the infinite-width curve, and tau^-(1 - 1/alpha), alpha from N(omega), through the
    finite-width curves.
(b) Compute scaling: frozen networks of width C = 32 ... 8192 (channels in groups of k = 32) against total compute F = steps x
    parameters (steps: plain gradient steps at each network's own stability limit), on the time window 0.1 < t < 1e5 of Fig. 3(b).
    Inset: the compute-optimal width, the best of the computed widths at each F (bars), with the power law C_opt ~ F^rho fitted to
    the IsoFLOP estimate (vertex of a parabola in log C through the best width and its two neighbours; dashed).

Reads data/tfim_chain/dense_spectrum_N16_J0.5.npz, infinite_width.npz, frozen_kernels.npz, trained_networks.npz.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker

import style
import _tfim_chain as tc
from _tfim_chain import T, INK, BLUE, ORANGE, PURPLE, BLUES

J = 0.5
AXH = 1.55                                 # height of each axes (inches)
NETS_K32 = {32: 'C32', 128: 'C128k32', 512: 'C512k32', 2048: 'C2048k32', 8192: 'C8192k32'}   # C = 32 is a single group of 32
TWIN = (0.1, 1e5)                          # time window t of (b), that of Fig. 3(b)
YLAB = r'$(E-E_0)/N$'


def yrange(lo, hi, pad=1.6):
    """y limits a factor pad outside the data, and decade ticks every second decade (the top one kept)."""
    a, b = lo / pad, hi * pad
    k0, k1 = int(np.ceil(np.log10(a))), int(np.floor(np.log10(b)))
    return (a, b), [10.0**k for k in range(k0, k1 + 1) if (k1 - k) % 2 == 0]


def draw_a(ax):
    """Learning curves and theory slopes of panel (a); returns the largest E drawn."""
    c = tc.curves(J)
    m6 = tc.run(J, 'minsr_B256_lambda1e-6')
    series = [('infinite', c['infinite'], r'$C=\infty$ NTK', dict(color=INK, lw=1.9, zorder=6)),
              # (gradient descent lies on the frozen C = 128 kernel: the blue drawn wide below, the orange thin on top)
              ('frozen_C128', c['frozen_C128'], r'$C=128$ NTK', dict(color=BLUE, lw=2.4, zorder=3)),
              ('ntk_gd', c['ntk_gd'], r'Grad.\ desc.', dict(color=ORANGE, lw=1.0, zorder=4)),
              ('minsr', (m6['step'], m6['energy_error']), 'MinSR', dict(color=PURPLE, lw=1.5, zorder=5))]
    xy, highs = {}, []
    for key, xe, label, kw in series:
        x, E = (np.asarray(v, float) for v in xe)
        ok = np.isfinite(E) & (E > 0) & (x >= 1) & (x <= 1e8)
        if key == 'ntk_gd':                                          # a record above the running minimum is an artefact
            Ec = np.where(ok, E, np.inf)
            ok &= Ec <= np.minimum.accumulate(Ec) * (1 + 1e-9)
        ax.loglog(x[ok], E[ok], label=label, **kw)
        xy[key] = (x[ok], E[ok]); highs.append(E[ok].max())
    sp = tc.spectral_exponents()                                     # beta of P(omega), alpha of N(omega) (Fig. 3(a))
    beta, gw = sp['beta'], 1 - 1 / sp['alpha']

    def at(key, s):
        x, E = xy[key]
        return float(np.exp(np.interp(np.log(s), np.log(x), np.log(E))))

    # infinite width: slope beta, anchored a factor F_INF below the C = inf curve at S_INF steps
    S_INF, F_INF, R_INF = 1e3, 0.3, (10**1.5, 1e5)
    s1 = np.array(R_INF); y1 = F_INF * at('infinite', S_INF) * (s1 / S_INF) ** -beta
    ax.plot(s1, y1, color=INK, lw=0.9, ls='--', zorder=7)
    ax.text(s1[0] * 0.8, y1[0] * 0.5, r'$\tau^{-\beta}$', fontsize=6.6, color=INK, ha='right', va='top')
    # finite width: slope 1 - 1/alpha, anchored a factor F_FIN above the C = 128 NTK curve at S_FIN steps
    S_FIN, F_FIN, R_FIN = 1e4, 2.0, (1e3, 1e8)
    s2 = np.array(R_FIN); y2 = F_FIN * at('frozen_C128', S_FIN) * (s2 / S_FIN) ** -gw
    ax.plot(s2, y2, color=INK, lw=0.9, ls='--', zorder=7)
    xl = 10**3.15                                                    # label above the line's left part
    ax.text(xl, F_FIN * at('frozen_C128', S_FIN) * (xl / S_FIN) ** -gw * 1.7, r'$\tau^{-(1-1/\alpha)}$', fontsize=6.6,
            color=INK, ha='left', va='bottom')
    ax.set(xlim=(1, 1e8))
    print(f'(a) beta = {beta:.3f}, 1 - 1/alpha = {gw:.3f}')
    return max(highs)


def compute_curves():
    """{C: (total compute F, E)} of the frozen networks on TWIN."""
    omd = tc.infinite_flow(J)[2]
    out = {}
    for C, name in NETS_K32.items():
        Ef = tc.frozen(J, name)
        om, n_params = tc.frozen_meta(J, name)
        x = T * om / omd * n_params                                  # steps = t omega_max(C) / omega_max(inf)
        ok = np.isfinite(Ef) & (Ef > 0) & (T >= TWIN[0]) & (T <= TWIN[1])
        out[C] = (x[ok], Ef[ok])
    return out


def optimal_width(curves, per_decade=10):
    """(F, best, vertex) on a log grid of total compute: best = the computed width with the lowest E at F (nan where no curve reaches
    F); vertex = the IsoFLOP estimate, the vertex of the parabola in log C through log E of the best width and its two neighbours
    (nan where the best width is the smallest or largest of the widths reaching F)."""
    lo, hi = min(c[0][0] for c in curves.values()), max(c[0][-1] for c in curves.values())
    X = np.logspace(np.log10(lo), np.log10(hi), int(per_decade * np.log10(hi / lo)) + 1)
    best, vertex = np.full(len(X), np.nan), np.full(len(X), np.nan)
    for j, xx in enumerate(X):
        E = {C: np.exp(np.interp(np.log(xx), np.log(c[0]), np.log(c[1]))) for C, c in curves.items() if c[0][0] <= xx <= c[0][-1]}
        if not E:
            continue
        Cs = sorted(E); b = min(E, key=E.get); best[j] = b
        i = Cs.index(b)
        if 0 < i < len(Cs) - 1:
            lc, le = np.log(Cs[i - 1:i + 2]), np.log([E[C] for C in Cs[i - 1:i + 2]])
            a2, a1, _ = np.polyfit(lc, le, 2)
            if a2 > 0:
                vertex[j] = np.exp(np.clip(-a1 / (2 * a2), lc[0], lc[2]))
    return X, best, vertex


def draw_inset(ax, curves, fs=5):
    """Bars of the best computed width (coloured as in (b)) and the power law fitted to the vertex estimate (dashed)."""
    X, best, vertex = optimal_width(curves)
    for C in sorted(set(best[np.isfinite(best)])):
        idx = np.flatnonzero(best == C)
        for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):   # each run of constant best width: one bar
            ax.plot(X[seg[[0, -1]]], [C, C], color=BLUES[int(C)], lw=2.0, solid_capstyle='butt', zorder=2)
    k = np.isfinite(vertex)
    rho, b = np.polyfit(np.log(X[k]), np.log(vertex[k]), 1)
    xx = np.array([X[k][0] / 3, X[k][-1] * 3])
    yy = np.exp(b) * xx**rho
    ax.plot(xx, yy, color=INK, lw=0.8, ls='--', zorder=3)
    xm, ym = xx[0] * (xx[1] / xx[0]) ** 0.6, yy[0] * (yy[1] / yy[0]) ** 0.6     # F^rho at 60% of the line (in log F)
    ax.annotate(r'$F^{\rho}$', (xm, ym), xytext=(-3, 3), textcoords='offset points', ha='right', va='bottom', fontsize=6.2, color=INK)
    ax.set(xscale='log', yscale='log', xlim=(X[0] / 2, X[-1] * 2), ylim=(16, 16384))
    ax.set_yticks([32, 512, 8192]); ax.set_yticklabels(['32', '512', '8192'])
    ax.set_xticks([1e6, 1e9, 1e12])
    ax.tick_params(labelsize=fs, length=2, pad=1.5)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel('$F$', fontsize=fs, labelpad=1)
    ax.set_ylabel(r'$C_{\rm opt}$', fontsize=fs, labelpad=1)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    return rho


def main():
    tc.setup()
    W, TOP, GAP, BOT = 3.4, 0.15, 0.52, 0.36                         # inches: above (a), between the panels, below (b)
    LEFT, RIGHT = 0.165, 0.975
    H = TOP + AXH + GAP + AXH + BOT
    fig = plt.figure(figsize=(W, H))
    axA = fig.add_axes([LEFT, (BOT + AXH + GAP) / H, RIGHT - LEFT, AXH / H])
    axB = fig.add_axes([LEFT, BOT / H, RIGHT - LEFT, AXH / H])

    hi = draw_a(axA)
    yl, yt = yrange(1.6e-11, hi)
    axA.set(ylim=yl, yticks=yt)
    axA.legend(loc='upper right', fontsize=6.6, handlelength=2.4, labelspacing=0.3, borderaxespad=0.3)

    curves = compute_curves()
    for C, (x, E) in curves.items():
        axB.loglog(x, E, color=BLUES[C], lw=1.4, label=f'$C={C}$')
    yl, yt = yrange(min(E.min() for _, E in curves.values()), max(E.max() for _, E in curves.values()))
    axB.set(ylim=yl, yticks=yt)
    axB.legend(loc='lower left', handlelength=1.4, labelspacing=0.25, borderaxespad=0.3, fontsize=6.2)
    rho = draw_inset(axB.inset_axes([0.635, 0.615, 0.345, 0.36]), curves)

    for ax in (axA, axB):
        ax.set_ylabel(YLAB)
    axA.set_xlabel('steps')
    axB.set_xlabel(r'total compute $F$ = steps $\times$ parameters')
    for i, ax in enumerate((axA, axB)):
        ax.text(-0.175, 1.03, style.panel(i), transform=ax.transAxes, fontweight='bold', va='bottom', ha='left')
    style.save(fig, 'fig01_headline')
    print(f'(b) inset: C_opt ~ F^{rho:.3f}')


if __name__ == '__main__':
    main()
