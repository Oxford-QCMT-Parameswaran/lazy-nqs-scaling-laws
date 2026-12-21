"""Gather the runs of the chain with a sign problem (Eq. (G6), N = 16, phi = 30 degrees) into data/sign_problem/ (Figs. 8, 12).

data/sign_problem/infinite_width_N16.npz   infinite-width frozen-kernel flow (infinite_width.py), one row per coupling J:
    J (nJ,), N, theta (degrees)
    omega (nJ, m)               rates of M = K^1/2 B K^1/2 in the sector even under spin flip and reflection, ascending, absolute
    om_max (nJ,)                largest rate; times are t = tau omega_max
    weights_local (nJ, m)       weights c_k^2 of log psi0 on the branch of perturbation theory (Eq. (G5)); E - E0 = sum_k c_k^2 e^(-4 omega_k tau)
    weights_principal (nJ, m)   the same for the principal value of log psi0, with the cut in the middle of the phases of psi0
    q0_local, q0_principal (nJ,)   E - E0 at tau = 0 (exact; the weights miss the modes below the Walsh truncation)
    noise, noise_odd (nJ, m), (nJ, m_odd), omega_odd (nJ, m_odd)   batch-noise weights w_k of the reflection-even and -odd modes (Sec. IV A)
    E0, gap (nJ,)               ground-state energy and gap
data/sign_problem/finite_width_N16.npz     frozen empirical NTKs of width C (finite_width.py; amplitude seed 0, phase seed 1):
    J (nJ,), C (3,), t (nt,)
    E (nJ, 3, nt)               (E - E0)/N at t = tau omega_max (omega_max of the infinite-width kernel); NaN after the last valid time,
                                where E from 70 % of the Lanczos coefficients differs from E from all of them by more than 1 %

    python compute/sign_problem/collect.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lazynqs import spectral
from model import KERNEL, N_SITES, THETA, tag

ROOT = Path(__file__).resolve().parents[2]
COUPLINGS = (0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4, 0.425, 0.45, 0.5)
WIDTHS = (32, 128, 512)
T = 10**np.arange(-1, 9.0001, 0.05)
TARGETS = {'local': 'local', 'principal': 'cut0'}                   # name in data/ : name in the raw runs


def infinite(runs):
    rows = []
    for J in COUPLINGS:
        z = np.load(runs / 'infinite_width' / f'{tag(N_SITES, THETA, J, KERNEL)}.npz')
        meta = json.loads((runs / 'infinite_width' / f'{tag(N_SITES, THETA, J, KERNEL)}.json').read_text())
        row = dict(omega=z['omega'], om_max=meta['om_max'], noise=z['noise'], omega_odd=z['omega_odd'], noise_odd=z['noise_odd'],
                   E0=meta['E0'], gap=meta['gap'])
        for name, raw in TARGETS.items():
            k = meta['targets'].index(raw)
            row[f'weights_{name}'], row[f'q0_{name}'] = z['weights'][k], meta['q0'][k]
        rows.append(row)
    out = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}
    return dict(J=np.array(COUPLINGS), N=N_SITES, theta=THETA, **out)


def frozen(f, om_max):
    """(E - E0)/N on T, cut where 70 % of the Lanczos coefficients disagree with all of them by more than 1 %."""
    z = np.load(f)
    k = len(z['al'])
    E, E7 = (spectral.curve_from_coefficients(z['al'], z['be'], float(z['q0']), N_SITES, T, k=kk, om_max=om_max)[0] for kk in (k, int(0.7 * k)))
    bad = np.flatnonzero(~(np.abs(E7 / E - 1) <= 0.01))
    valid = T[bad[0] - 1] if len(bad) and bad[0] > 0 else (T[-1] if not len(bad) else T[0])
    return np.where(T <= valid, E, np.nan)


def finite(runs, om_max):
    E = np.full((len(COUPLINGS), len(WIDTHS), len(T)), np.nan)
    for i, J in enumerate(COUPLINGS):
        for j, C in enumerate(WIDTHS):
            E[i, j] = frozen(runs / 'finite_width' / f'{tag(N_SITES, THETA, J, KERNEL)}_C{C}_seed0.npz', om_max[i])
    return dict(J=np.array(COUPLINGS), C=np.array(WIDTHS), t=T, E=E)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default=str(ROOT / 'runs' / 'sign_problem'))
    ap.add_argument('--out', default=str(ROOT / 'data' / 'sign_problem'))
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inf = infinite(runs)
    np.savez_compressed(out / f'infinite_width_N{N_SITES}.npz', **inf)
    np.savez_compressed(out / f'finite_width_N{N_SITES}.npz', **finite(runs, inf['om_max']))
    for f in sorted(out.glob('*.npz')):
        print(f, f'{f.stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
