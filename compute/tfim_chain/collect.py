"""Collect the pinned-TFIM-chain results of Figs. 1, 3, 4, 5, 6, 11 and 13 from runs/tfim_chain into data/tfim_chain.

    python compute/tfim_chain/collect.py [--runs runs/tfim_chain] [--out data/tfim_chain]

Every result is for the transverse-field Ising chain with its left end pinned (Eq. (30)), problem name tfimpin_N<N>op_J<J>, and the
network of the paper (three hidden layers, cosine activation, exponential filter s = 0.6, a bias in every layer: kernel name
h3_exp0.6_cos_sb0.5).  Times: t = tau omega_max, with omega_max the largest rate of the infinite-width kernel; energies: the energy
error per site (E - E0)/N.  Keys contain the coupling as J<J> with J printed as in the problem names (0.5, 1, 1.2, ...).

data/tfim_chain/infinite_width.npz          infinite-width NTK flows, N = 12 ... 28 (Lanczos, converged range only)
    N<N>_J<J>_t, N<N>_J<J>_E       t and (E - E0)/N of the flow, for t up to N<N>_J<J>_tau_converged
    N<N>_J<J>_omega_max            omega_max (the unit of time)
    N<N>_J<J>_tau_converged        time up to which the Lanczos flow is converged
data/tfim_chain/dense_spectrum_N16_J0.5.npz  all 2^16 modes of the infinite-width kernel at N = 16, J = 0.5 (Fig. 3(a))
    omega                          rate of each mode in units of omega_max
    target_weight                  weight of the target on that mode (E(t) - E0 = sum target_weight exp(-4 omega t), up to 1/N)
data/tfim_chain/frozen_kernels.npz          frozen finite-width NTKs at initialisation, N = 16 (24000 Lanczos steps, float64)
    J<J>_<net>_t, J<J>_<net>_E     t (units of the infinite-width omega_max) and (E - E0)/N on the grid 10^(-1 ... 9) with 20 points
                                   per decade, up to where the curve is converged (70% of the Lanczos steps agree within 1%)
    J<J>_<net>_omega_max           the largest rate of the network's own kernel
    J<J>_<net>_n_params            number of parameters of the network
    nets: C32, C128 (dense layers of C channels per site), C128k32, C512k32, C2048k32, C8192k32 (channels in groups of k = 32)
data/tfim_chain/noise_kernels.npz           noise kernel N_k(t) of the finite-batch theory (Fig. 11), N = 16, converged range
    J<J>_t, J<J>_Nk
data/tfim_chain/trained_networks.npz        training histories of the C = 128 network, NTK parametrisation, N = 16
    J<J>_gradient_descent_<col>                     gradient flow; columns tau, stiffness (local stability limit of the
                                                    step size: one plain gradient step advances tau by 2 / stiffness), energy_error
    J<J>_minsr_B<B>_lambda<lambda>_<col>            MinSR with batch B and diagonal shift lambda (eta = 0.01; B = 256 and 1024
                                                    with lambda = 1e-4 at the couplings of Fig. 4, all of B = 256, 1024, 4096
                                                    and lambda = 1e-4, 1e-5, 1e-6 at J = 0.5); columns step, tau, energy_error
data/tfim_chain/imaginary_time_N16_J0.5.npz  exact imaginary-time evolution from the uniform state (Fig. 5)
    energy, weight                 Gauss quadrature (Ritz values, weights) of H in the uniform state, compute/tfim_chain/imaginary_time.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lazynqs import spectral

ROOT = Path(__file__).resolve().parents[2]
KERN = 'h3_exp0.6_cos_sb0.5'
N = 16
G_NTK = f'{1 / np.sqrt(N * 128):g}'                                 # gamma0 = 1/sqrt(N C) of the NTK parametrisation, C = 128
T = 10**np.arange(-1, 9.0001, 0.05)                                  # time grid of the frozen-kernel curves
JD = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5, 2, 3, 4)   # couplings of Figs. 3(d), 6, 11
JNET = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 1, 1.1, 1.2, 1.3, 1.5, 2, 3, 4)                         # trained networks, Figs. 4, 13
SIZES = (12, 14, 16, 18, 20, 22, 24, 26, 28)
INFINITE = {**{n: JD for n in SIZES}, 16: tuple(sorted(set(JD) | {1.25, 1.4, 1.75}))}         # Fig. 4(d) also has 1.25, 1.4, 1.75
FROZEN = {**{J: ('C32',) for J in JD}, **{J: ('C32', 'C128') for J in JNET},
          0.5: ('C32', 'C128', 'C128k32', 'C512k32', 'C2048k32', 'C8192k32'), 0.9: ('C32', 'C128', 'C512k32', 'C2048k32')}
LAMBDAS = {1e-4: '1e-4', 1e-5: '1e-5', 1e-6: '1e-6'}
MINSR = {**{J: ((256, 1e-4), (1024, 1e-4)) for J in JNET},
         0.5: tuple((B, lam) for lam in LAMBDAS for B in (256, 1024, 4096))}                   # Fig. 5: all of B and lambda


def problem(J, n=N):
    return f'tfimpin_N{n}op_J{J:g}'


def infinite(runs):
    out = {}
    for n, Js in INFINITE.items():
        for J in Js:
            f = runs / 'infinite_lanczos' / problem(J, n) / f'{KERN}.json'
            if not f.exists():                                       # (N = 28 has no J < 0.6)
                continue
            r = json.loads(f.read_text())
            t, E = np.array(r['tl']), np.array(r['El'])
            ok = t <= r['tau_converged']
            key = f'N{n}_J{J:g}'
            out.update({f'{key}_t': t[ok], f'{key}_E': E[ok], f'{key}_omega_max': np.float64(r['om_max']),
                        f'{key}_tau_converged': np.float64(r['tau_converged'])})
    return out


def frozen(runs, inf):
    """Frozen-kernel curves on T in the time unit of the infinite-width kernel, up to where 70% of the Lanczos steps give the same
    curve within 1% (beyond, the finite number of steps shows)."""
    out = {}
    for J, nets in FROZEN.items():
        omd = float(inf[f'N{N}_J{J:g}_omega_max'])
        for net in nets:
            p = runs / 'frozen_kernels' / problem(J) / f'{KERN}_{net}_seed0_ntk0'
            m, z = json.loads(Path(f'{p}.json').read_text()), np.load(f'{p}.npz')
            k = len(z['al'])
            E, _ = spectral.curve_from_coefficients(z['al'], z['be'], m['q0'], N, T, om_max=omd)
            E7, _ = spectral.curve_from_coefficients(z['al'], z['be'], m['q0'], N, T, k=int(0.7 * k), om_max=omd)
            bad = np.flatnonzero(~(np.abs(E7 / E - 1) <= 0.01))
            valid = T[bad[0] - 1] if len(bad) and bad[0] > 0 else (T[-1] if not len(bad) else T[0])
            ok = T <= valid
            key = f'J{J:g}_{net}'
            out.update({f'{key}_t': T[ok], f'{key}_E': E[ok], f'{key}_omega_max': np.float64(m['om_max']),
                        f'{key}_n_params': np.int64(m['n_params'])})
            print(f'  frozen {key}: valid to t = {valid:.3g}')
    return out


def noise_kernels(runs):
    out = {}
    for J in JD:
        d = json.loads((runs / 'noise_kernel' / f'noise_kernel_tfimpin_N{N}_J{J:g}_{KERN}.json').read_text())
        t, Nk = np.array(d['t']), np.array(d['Nk'])
        ok = t <= d['t_converged'] * 1.0001
        out.update({f'J{J:g}_t': t[ok], f'J{J:g}_Nk': Nk[ok]})
    return out


def history(runs, J, name):
    """Columns of one training run (records with tau > 0), or None without the run."""
    f = runs / 'networks' / problem(J) / f'{name}.npz'
    if not f.exists():
        return None
    z = np.load(f)
    c, h = [str(x) for x in z['columns']], z['history']
    ok = h[:, c.index('tau')] > 0
    return {x: h[ok, i] for i, x in enumerate(c)}


def trained(runs):
    out = {}
    for J in JNET:
        d = history(runs, J, f'{KERN}_C128_learn_g{G_NTK}_ns0_seed0')
        out.update({f'J{J:g}_gradient_descent_{x}': d[x] for x in ('tau', 'stiffness', 'energy_error')})
    for J, runs_J in MINSR.items():
        for B, lam in runs_J:
            d = history(runs, J, f'{KERN}_C128_learn_g{G_NTK}_ns{B}_seed0_minsr_l{lam:g}')
            if d is None:                                            # (B = 1024 only at some couplings)
                continue
            out.update({f'J{J:g}_minsr_B{B}_lambda{LAMBDAS[lam]}_{x}': d[x] for x in ('step', 'tau', 'energy_error')})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default=str(ROOT / 'runs' / 'tfim_chain'))
    ap.add_argument('--out', default=str(ROOT / 'data' / 'tfim_chain'))
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inf = infinite(runs)
    files = {'infinite_width.npz': inf}
    z = np.load(runs / 'infinite_dense' / problem(0.5) / f'{KERN}.npz')
    files['dense_spectrum_N16_J0.5.npz'] = dict(omega=z['oo'], target_weight=z['c2'])
    files['frozen_kernels.npz'] = frozen(runs, inf)
    files['noise_kernels.npz'] = noise_kernels(runs)
    files['trained_networks.npz'] = trained(runs)
    z = np.load(runs / 'imaginary_time' / f'{problem(0.5)}.npz')
    files['imaginary_time_N16_J0.5.npz'] = dict(energy=z['th'], weight=z['wt'])
    for name, arrays in files.items():
        np.savez_compressed(out / name, **{k: np.asarray(v, dtype=np.int64 if k.endswith('n_params') else np.float64)
                                           for k, v in arrays.items()})
        print(f'written {out / name} ({len(arrays)} arrays)')


if __name__ == '__main__':
    main()
