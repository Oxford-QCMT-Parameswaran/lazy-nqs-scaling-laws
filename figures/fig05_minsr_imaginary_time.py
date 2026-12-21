"""Figure 5: MinSR in practice.  Pinned TFIM chain, J = 0.5, N = 16, the C = 128 network in the NTK parametrisation, full-sum MinSR
with step eta = 0.01: (E - E0)/N against imaginary time tau, with the exact imaginary-time evolution exp(-tau H) from the uniform
state as the reference (black).  Line style: the diagonal shift lambda; shade of purple: the batch size B.

Reads data/tfim_chain/imaginary_time_N16_J0.5.npz, trained_networks.npz.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import style
import _tfim_chain as tc
from _tfim_chain import INK, MUTED, PURPLE

J = 0.5
LAMBDAS = {'1e-4': ('-', r'$\lambda=10^{-4}$'), '1e-5': ((0, (5, 2)), r'$\lambda=10^{-5}$'),
           '1e-6': ((0, (5, 1.5, 1, 1.5)), r'$\lambda=10^{-6}$')}
SHADES = {256: '#d27cc9', 1024: PURPLE, 4096: '#5c1d58'}            # one hue, light -> dark with B
RUNS = [('1e-4', 256), ('1e-4', 1024), ('1e-4', 4096), ('1e-5', 256), ('1e-5', 1024), ('1e-6', 256), ('1e-6', 1024),
        ('1e-5', 4096), ('1e-6', 4096)]                             # (drawing order)


def exact_ite(taus):
    """(E(tau) - E0)/N of the exact imaginary-time evolution from the uniform state, from the Gauss quadrature of H."""
    d = tc.load('imaginary_time_N16_J0.5.npz')
    th, wt = d['energy'], d['weight']
    x = np.exp(-2 * np.outer(taus, th - th[0])) * wt
    return (x @ (th - th[0])) / x.sum(1) / tc.N


def main():
    tc.setup()
    fig, ax = plt.subplots(figsize=(3.4, 2.7), gridspec_kw=dict(left=0.17, right=0.97, bottom=0.15, top=0.97))
    taus = 10**np.arange(-2, 4.0001, 0.02)
    ite = exact_ite(taus)
    ok = ite > 1e-14
    ax.loglog(taus[ok], ite[ok], color=INK, lw=1.8, zorder=6)
    for lam, B in RUNS:
        d = tc.run(J, f'minsr_B{B}_lambda{lam}')
        t, E = d['tau'], d['energy_error']
        keep = (t > 0) & np.isfinite(E) & (E > 0)
        ax.loglog(t[keep], E[keep], color=SHADES[B], lw=1.3, ls=LAMBDAS[lam][0], zorder=4 if lam == '1e-4' else 5)
        print(f'lambda = {lam}, B = {B}: to tau = {t[keep][-1]:.4g}, (E - E0)/N = {E[keep][-1]:.3g}')
    h = [Line2D([], [], color=INK, lw=1.8, label='exact imag.-time evol.')]
    h += [Line2D([], [], color=MUTED, lw=1.3, ls=ls, label=lab) for ls, lab in LAMBDAS.values()]
    h += [Line2D([], [], color=c, lw=2.4, label=f'$B={B}$') for B, c in SHADES.items()]
    ax.legend(handles=h, loc='upper right', fontsize=5.8, ncol=2, handlelength=2.4, columnspacing=1.0, labelspacing=0.3)
    ax.set(xlim=(1e-2, 1e4), ylim=(1e-11, 5), xlabel=r'imaginary time $\tau$ (MinSR: $\eta=0.01$ per step)', ylabel=r'$(E-E_0)/N$')
    ax.text(0.03, 0.03, f'pinned TFIM, $J={J:g}$\n$N={tc.N}$, $C=128$', transform=ax.transAxes, ha='left', va='bottom', fontsize=6.5, color=INK)
    style.save(fig, 'fig05_minsr_imaginary_time')


if __name__ == '__main__':
    main()
