"""Figure 11: how the exponents of Fig. 3(d) are fitted.  One panel per coupling, pinned TFIM chain, N = 16.

Black: E_inf(t) of the infinite-width kernel; light blue: E_C(t) of the frozen network with C = 32; dashed blue: the finite-width
excess E_C - E_inf (where positive).  Thick translucent lines: the power laws fitted on the shaded window, the same for all exponents
of a coupling: from t = 10 to the end of the data (infinite width converged, finite width valid, at most 1e8, before E_inf falls
below 1e-12).  Listed: task slope beta, width slope gamma of the excess, batch slope kappa of the noise kernel; tag: width-limited
where E_C / E_inf rises by at least 0.13 decades per decade on the window (beta - gamma), else task-limited.  Last panel: the noise
kernels N_k(t) of the finite-batch theory, each shifted by a constant factor (J = 0.3 at the bottom), with their fits.

Reads data/tfim_chain/infinite_width.npz, frozen_kernels.npz, noise_kernels.npz.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
import _tfim_chain as tc
from _tfim_chain import T, INK, MUTED, BLUE, TEAL

LB = tc.BLUES[32]
FIT = dict(lw=3.2, alpha=0.3, solid_capstyle='butt')


def powerlaw(x, y, lo, hi):
    """(slope, prefactor) of the least-squares power law on lo <= x <= hi (y > 0)."""
    k = (x >= lo) & (x <= hi) & np.isfinite(y) & (y > 0)
    s = tc.fit(x, y, lo, hi)
    return s, np.exp(np.mean(np.log(y[k]) - s * np.log(x[k])))


def main():
    tc.setup()
    Js = tc.JD
    nc = 5
    nr = int(np.ceil((len(Js) + 1) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(7.1, 9.0), gridspec_kw=dict(hspace=0.3, wspace=0.3, left=0.075, right=0.985,
                                                                            bottom=0.05, top=0.935))
    axes = axes.ravel()
    noise = []
    for ax, J in zip(axes, Js):
        Ei, omd = tc.infinite(J)
        Ef = tc.frozen(J, 'C32')
        lo, hi = tc.TLO, tc.fit_end(Ei, Ef)
        tt = np.geomspace(lo, hi, 30)
        ax.axvspan(lo, hi, color='#000000', alpha=0.06, lw=0)
        ax.loglog(T, Ei, color=INK, lw=1.1)
        b, cb = powerlaw(T, Ei, lo, hi)
        ax.loglog(tt, cb * tt**b, color=INK, **FIT)
        ex = Ef - Ei
        ax.loglog(T, Ef, color=LB, lw=1.0)
        ax.loglog(T, np.where(ex > 0, ex, np.nan), color=BLUE, lw=0.9, ls='--')
        g, cg = powerlaw(T, ex, lo, hi)
        ax.loglog(tt, cg * tt**g, color=BLUE, **FIT)
        lo_y = min(np.nanmin(Ei[(T >= 1) & (T <= hi)]), np.nanmin(np.where(ex > 0, ex, np.nan)[(T >= 10) & (T <= hi)]))
        t, Nk = tc.noise_kernel(J)
        hk = min(hi, t[-1])
        k_, ck = powerlaw(t, Nk, lo, hk)
        noise.append((J, t, Nk, hk, k_, ck))
        limited = g - b >= tc.RISE_MIN                               # (slopes are negative: beta - gamma)
        ax.set(xlim=(0.3, 2e8), ylim=(lo_y / 30, np.nanmax(Ei[T >= 0.3]) * 3))
        ax.set_title(f'$J={J:g}$', fontsize=7.5, pad=2)
        for i, (s, c) in enumerate(((rf'$\beta={-b:.2f}$', INK), (rf'$\gamma={-g:.2f}$', BLUE), (rf'$\kappa={-k_:.2f}$', TEAL))):
            ax.text(0.96, 0.965 - 0.085 * i, s, transform=ax.transAxes, fontsize=6.0, color=c, ha='right', va='top', zorder=8)
        ax.text(0.05, 0.04, 'width-lim.' if limited else 'task-lim.', transform=ax.transAxes, fontsize=6.0,
                color=BLUE if limited else MUTED, ha='left', va='bottom', zorder=8)
    # the noise kernels, one curve per coupling, each shifted by a constant factor
    ax = axes[len(Js)]
    for i, (J, t, Nk, hk, k_, ck) in enumerate(noise):
        shift = 10**(0.9 * i) / np.exp(np.interp(np.log(10.0), np.log(t), np.log(Nk)))
        keep = (t >= 1) & (t <= 1e8)
        ax.loglog(t[keep], Nk[keep] * shift, color=TEAL, lw=0.6)
        tk = np.geomspace(tc.TLO, hk, 30)
        ax.loglog(tk, ck * tk**k_ * shift, color=TEAL, lw=1.8, alpha=0.3, solid_capstyle='butt')
    ax.set_title('batch noise kernels', fontsize=7.0, pad=2, color=TEAL)
    ax.set(xlim=(0.3, 2e8), yticks=[])
    ax.text(0.97, 0.98, '$J=0.3$ (bottom)\nto $4$ (top)', transform=ax.transAxes, fontsize=5.5, color=MUTED, ha='right', va='top')
    ax.set_ylim(top=ax.get_ylim()[1] * 1e5)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylabel('$N_k(t)$, shifted', fontsize=6, labelpad=1)
    for ax_ in axes[len(Js) + 1:]:
        ax_.axis('off')
    for i, ax_ in enumerate(axes[:len(Js) + 1]):
        ax_.tick_params(labelsize=5.5, length=2, pad=1)
        ax_.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e1, 1e3, 1e5, 1e7]))
        ax_.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        if i < len(Js):
            ax_.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=6))
            ax_.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for ax_ in axes[-nc:]:
        ax_.set_xlabel(r'$t=\tau\,\omega_{\max}$', fontsize=6.5)
    for r in range(nr):
        axes[r * nc].set_ylabel(r'$(E-E_0)/N$', fontsize=6.5)
    hd = [Line2D([], [], color=INK, lw=1.1, label=r'$E_\infty$ (infinite width)'), Line2D([], [], color=LB, lw=1.0, label=r'$E_C$, $C=32$'),
          Line2D([], [], color=BLUE, lw=0.9, ls='--', label=r'excess $E_C-E_\infty$'),
          Line2D([], [], color=MUTED, lw=3.2, alpha=0.5, label='power-law fits'), Patch(color='#000000', alpha=0.08, lw=0, label='fit window')]
    fig.legend(handles=hd, loc='upper center', bbox_to_anchor=(0.5, 0.995), ncol=5, fontsize=6.6, handlelength=2.0, columnspacing=1.6)
    style.save(fig, 'fig11_ising_chain_fits')


if __name__ == '__main__':
    main()
