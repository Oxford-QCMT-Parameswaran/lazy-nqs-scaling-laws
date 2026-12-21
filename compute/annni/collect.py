"""Collect the ANNNI results of Figs. 9, 10 and 14 from runs/annni into data/annni.

    python compute/annni/collect.py [--runs runs/annni] [--out data/annni]

Reads the raw outputs of the commands in compute/annni/README.md and writes (all float64):

data/annni/infinite_width_N16.npz        infinite-width NTK, N = 16, all modes of the linearised flow (infinite_width_dense.py)
    J (8)                 couplings 0.5, 1, 2, 4, 8, 16, 32, 64
    omega, c2 (8, 16512)  rates in units of the largest rate omega_max, and the weights of the energy error on them:
                          (E(tau) - E0) / N = sum_k c2_k exp(-4 omega_k tau) / N, with tau in units of 1/omega_max
    om_max (8)            omega_max (sets the time unit of the training runs)

data/annni/frozen_ntk_N16.npz            frozen empirical NTK of the networks with C = 64 and 128 channels at initialisation
    J (8)                 couplings as above
    steps_C<C> (8, 201)   plain gradient-descent steps at the stability limit, tau * omega_max(C) on the time grid
                          tau * omega_max(infinite width) = 10^-1 ... 10^9 (20 points per decade)
    energy_error_C<C>     (E - E0) / N of the frozen-kernel flow (Gauss quadrature of 24000 Lanczos coefficients); nan beyond
                          the time where the quadrature from the first 70% of the coefficients deviates by more than 1%
    om_max_C<C> (8)       largest rate of the frozen kernel

data/annni/trained_N16/J<J>_grad_desc.npz   NTK-parametrised network, C = 128, trained by gradient flow (exact gradients)
    tau                   time in units of 1/omega_max of the infinite-width kernel
    stiffness             largest rate of the network's kernel along the flow (gives the plain-step count)
    energy_error          (E - E0) / N
data/annni/trained_N16/J<J>_minsr_B256.npz  the same network trained by MinSR (batch B = 256, lambda = 1e-4, learning rate 0.01)
    step, tau, energy_error

data/annni/infinite_width_sizes.npz      infinite-width NTK at J = 64 (N = 12 ... 30) and J = infinity (N = 12 ... 32), Fig. 10
    tau (451)             time grid tau * omega_max = 1 ... 10^9 (50 points per decade)
    N_J64, N_Jinf         chain lengths
    energy_error_J<J>     (E - E0) / N on tau (Lanczos quadrature; nan beyond tau_valid, where the curves from all and from the
                          first 70% of the coefficients deviate by more than 1%)
    tau_valid_J<J>        last converged time of each curve
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lazynqs import analysis, spectral
from lazynqs.tridiag import gauss_tridiag

ROOT = Path(__file__).resolve().parents[2]
N, KERN = 16, 'h3_poly1_cos'
SWEEP = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
T = 10**np.arange(-1, 9.0001, 0.05)
G_NTK = f'{1 / np.sqrt(N * 128):g}'                     # gamma0 = 1/sqrt(N C) of the NTK parametrisation
SIZES = {'64': range(12, 31, 2), 'inf': range(12, 33, 2)}


def problem(J, n=N):
    return f'annni_k0.5_N{n}op_J{J:g}'


def frozen_curve(al, be, q0, k, omd):
    """E on T from the first k Lanczos coefficients, rates in units of omd.  If the QL quadrature does not converge, the last
    coefficients are dropped 16 at a time."""
    for kk in range(k, k - 160, -16):
        d, zz, ok = gauss_tridiag(np.ascontiguousarray(al[:kk], dtype=float), np.ascontiguousarray(be[:kk - 1], dtype=float))
        if ok:
            return spectral.energy_curve(np.clip(d, 0, None) / omd, q0 * zz**2, T, N)
    return spectral.curve_from_coefficients(al, be, q0, N, T, k, omd)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default=str(ROOT / 'runs' / 'annni'))
    ap.add_argument('--out', default=str(ROOT / 'data' / 'annni'))
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    (out / 'trained_N16').mkdir(parents=True, exist_ok=True)

    # infinite width, all modes
    inf = dict(J=np.array(SWEEP), omega=[], c2=[], om_max=[])
    for J in SWEEP:
        p = runs / 'infinite_dense' / problem(J) / KERN
        z = np.load(p.with_suffix('.npz'))
        inf['omega'].append(z['oo'])
        inf['c2'].append(z['c2'])
        inf['om_max'].append(json.loads(p.with_suffix('.json').read_text())['om_max'])
    np.savez(out / 'infinite_width_N16.npz', **{k: np.asarray(v, dtype=float) for k, v in inf.items()})

    # frozen empirical NTK: curves on the time grid of the infinite-width kernel, cut where they are not converged
    fz = dict(J=np.array(SWEEP))
    for C in (64, 128):
        steps, energy, om = [], [], []
        for J, omd in zip(SWEEP, inf['om_max']):
            p = runs / 'networks' / problem(J) / f'{KERN}_C{C}_seed0_ntk0'
            m, z = json.loads(p.with_suffix('.json').read_text()), np.load(p.with_suffix('.npz'))
            k = len(z['al'])
            E = frozen_curve(z['al'], z['be'], m['q0'], k, omd)
            E7 = frozen_curve(z['al'], z['be'], m['q0'], int(0.7 * k), omd)
            bad = np.flatnonzero(~(np.abs(E7 / E - 1) <= 0.01))
            valid = T[bad[0] - 1] if len(bad) and bad[0] > 0 else (T[-1] if not len(bad) else T[0])
            steps.append(T * m['om_max'] / omd)
            energy.append(np.where(T <= valid, E, np.nan))
            om.append(m['om_max'])
            print(f'frozen C={C} J={J:g}: converged to tau omega_max = {valid:.3g}', flush=True)
        fz.update({f'steps_C{C}': np.array(steps), f'energy_error_C{C}': np.array(energy), f'om_max_C{C}': np.array(om)})
    np.savez(out / 'frozen_ntk_N16.npz', **fz)

    # trained networks (the stored network outputs are dropped)
    for J in SWEEP:
        for kind, name, cols in (('grad_desc', f'{KERN}_C128_learn_g{G_NTK}_ns0_seed0', ('tau', 'stiffness', 'energy_error')),
                                 ('minsr_B256', f'{KERN}_C128_learn_g{G_NTK}_ns256_seed0_minsr_l0.0001', ('step', 'tau', 'energy_error'))):
            f = runs / 'networks' / problem(J) / f'{name}.npz'
            if not f.exists():
                continue
            z = np.load(f)
            c = [str(x) for x in z['columns']]
            np.savez(out / 'trained_N16' / f'J{J:g}_{kind}.npz', **{x: z['history'][:, c.index(x)].astype(float) for x in cols})

    # infinite width against the chain length at J = 64 and J = infinity (Lanczos)
    sz = dict(tau=analysis.COMMON_GRID)
    for J, Ns in SIZES.items():
        curves, valid = [], []
        for n in Ns:
            p = runs / 'infinite_lanczos' / f'annni_k0.5_N{n}op_J{J}' / KERN
            d, z = json.loads(p.with_suffix('.json').read_text()), np.load(p.with_suffix('.npz'))
            E, tv = analysis.converged_curve(z['al'], z['be'], d['q0'], d['N'])
            curves.append(E)
            valid.append(tv)
        sz.update({f'N_J{J}': np.array(list(Ns)), f'energy_error_J{J}': np.array(curves), f'tau_valid_J{J}': np.array(valid)})
    np.savez(out / 'infinite_width_sizes.npz', **sz)
    print('written', ', '.join(sorted(str(f.relative_to(out)) for f in out.rglob('*.npz'))))


if __name__ == '__main__':
    main()
