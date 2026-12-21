"""Exact imaginary-time evolution of the pinned TFIM chain from the uniform state: the reference curve of Fig. 5.

The state exp(-tau H) |+> / ||.|| has the energy error

    E(tau) - E0 = sum_k w_k (theta_k - theta_0) exp(-2 tau (theta_k - theta_0)) / sum_k w_k exp(-2 tau (theta_k - theta_0)),

with (theta_k, w_k) the Gauss quadrature of the spectral measure of H in the uniform state |+>: the Ritz values and the squared
first components of the eigenvectors of the Lanczos tridiagonal matrix, k steps with full reorthogonalisation.  k = 400 resolves
the curve far below the energy errors of Fig. 5.

    python compute/tfim_chain/imaginary_time.py            # N = 16, J = 0.5: a few seconds, 0.4 GB

writes runs/tfim_chain/imaginary_time/tfimpin_N<N>op_J<J>.npz with th (theta_k, total energies) and wt (w_k, summing to 1).
"""
import argparse
from pathlib import Path

import numpy as np

from lazynqs import models

RUNS = Path(__file__).resolve().parents[2] / 'runs' / 'tfim_chain'


def quadrature(H, k):
    """(theta, w): k-point Gauss quadrature of the spectral measure of the symmetric matrix H in the uniform state."""
    n = H.shape[0]
    V = np.zeros((k, n))
    al, be = np.zeros(k), np.zeros(k)
    V[0] = np.ones(n) / np.sqrt(n)
    for j in range(k):
        u = H @ V[j]
        al[j] = V[j] @ u
        u -= al[j] * V[j] + (be[j - 1] * V[j - 1] if j else 0)
        u -= V[:j + 1].T @ (V[:j + 1] @ u)                          # full reorthogonalisation
        if j + 1 < k:
            be[j] = np.linalg.norm(u)
            V[j + 1] = u / be[j]
    th, U = np.linalg.eigh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))
    return th, U[0]**2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--N', type=int, default=16, help='number of spins (the pinned spin not counted)')
    ap.add_argument('--J', type=float, default=0.5, help='Ising coupling (transverse field 1)')
    ap.add_argument('--k', type=int, default=400, help='Lanczos steps')
    ap.add_argument('--runs', default=str(RUNS), help='output folder (default runs/tfim_chain)')
    a = ap.parse_args()
    H = models.hamiltonian('tfimpin', a.N, a.J, 'op').tocsr()
    th, wt = quadrature(H, a.k)
    out = Path(a.runs) / 'imaginary_time' / f'tfimpin_N{a.N}op_J{a.J:g}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, th=th, wt=wt)
    print('written', out)


if __name__ == '__main__':
    main()
