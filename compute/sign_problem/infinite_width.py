"""Infinite-width frozen-kernel flow of the chain with a sign problem, Eq. (G6): all modes, exactly (Figs. 8 and 12).

Amplitude and phase are learned by two networks with the same infinite-width kernel K, so the complex residual r = log psi - log psi0
obeys dr/dtau = -2 K B r with the Hermitian VMC metric B = D^dagger (H - E0) D, D = diag psi0, and E - E0 = r^dagger B r.  With
M = K^1/2 B K^1/2 = sum_k omega_k phi_k phi_k^dagger and the start error e0 = -log psi0,

    (E(t) - E0) / N = (1/N) sum_k c_k^2 exp(-4 omega_k t / omega_max),    c_k^2 = |phi_k^dagger K^1/2 B e0|^2 / omega_k,

with t = tau omega_max, the conventions of the TFIM chain.  The cosine kernel and log psi0 are even under the global spin flip and
symmetric under reflection: only the sector even under both carries the target.  K is diagonal on the Walsh functions with rates that
fall over more than 12 decades; M is taken on the Walsh functions whose rate is above `--cut` times the largest.  Modes of M with
omega >> cut x omega_max are exact; the rest of the target counts as not learned (q0 is exact).

Targets (the branch of log psi0 changes e0, not the modes), one row of weights each:
    local   the branch of perturbation theory, on which no single flip changes the phase by pi or more (model.local_branch)
    cut0    the principal value, with the global phase chosen so that the cut lies in the middle of the phases of psi0

Finite batches (Sec. IV A): the noise kernel Nk(t) = (4 / omega_max^2) sum_k omega_k w_k exp(-4 omega_k t / omega_max) with
w_k = sum_s p(s) |(K^1/2 phi_k)(s)|^2, p = |psi0|^2, summed over both reflection sectors (`--odd` adds the reflection-odd one).

    python compute/sign_problem/infinite_width.py --J 0.025 0.05 ... 0.5 --odd     [--N 16 --theta 30 --cut 1e-11]

writes runs/sign_problem/infinite_width/two_N<N>_th<theta>_J<J>_<kern>.npz (omega ascending, weights (targets x modes), noise,
omega_odd, noise_odd; absolute rates) and a .json with the problem's data (E0, gap, om_max, targets, q0, ...).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from lazynqs.kernel import KernelSpec, kappa_table
from model import KERNEL, N_SITES, THETA, Even, Problem, local_branch, sector_modes, strings, tag, wht

RUNS = Path(__file__).resolve().parents[2] / 'runs' / 'sign_problem'


def noise_weights(X, lam, Phi, p):
    """sum_s p(s) |(K^1/2 phi_k)(s)|^2 for every mode; p on the reflection orbits."""
    Y = X * np.sqrt(lam)
    return p @ ((Y @ Phi.real)**2 + (Y @ Phi.imag)**2)


def targets(psi, N):
    """{name: log psi0 on that branch}, on all configurations."""
    f = local_branch(psi, N)[0]
    phase = f.imag
    middle = 0.5 * (phase.max() + phase.min())
    principal = lambda centre: f.real + 1j * np.angle(np.exp(1j * (phase - centre)))     # the cut lies at centre + pi
    return {'local': f, 'cut0': principal(middle - math.pi)}


def run(a, J, even, basis, basis_odd, out_dir):
    t0 = time.time()
    N = a.N
    log = lambda s: print(f'[N={N} theta={a.theta:g} J={J:g}] {s}', flush=True)
    ev, psi = Problem(N, a.theta, J).ground()
    psi = psi / np.linalg.norm(psi)
    H = even.hamiltonian(strings(N, math.radians(a.theta), J))
    D = sp.diags(psi[:even.n])
    B = (D.conj() @ (H - ev[0] * sp.identity(even.n)) @ D).tocsr()
    Bs = (even.U_even.T @ B @ even.U_even).tocsr()
    X, lam = basis
    om, Phi = sector_modes(X, lam, Bs, log)
    tg = targets(psi, N)
    start = np.stack([-f[even.reps] for f in tg.values()], axis=1) * np.sqrt(2.0 * even.size)[:, None]     # sqrt(orbit size) x value
    q0 = np.real(np.sum(start.conj() * (Bs @ start), axis=0))
    force = Bs @ start
    amp = Phi.conj().T @ (np.sqrt(lam)[:, None] * (X.T @ force.real + 1j * (X.T @ force.imag)))
    keep = om > a.cut * om[-1]
    weights = np.where(keep[:, None], np.abs(amp)**2 / np.where(keep, om, 1.0)[:, None], 0.0)
    noise = noise_weights(X, lam, Phi, np.abs(psi[even.reps])**2)
    del Phi
    out = dict(omega=om, weights=weights.T, noise=noise)
    phase = tg['local'].imag
    meta = dict(N=N, theta=a.theta, J=J, kern=a.kern, E0=float(ev[0]), gap=float(ev[1] - ev[0]), om_max=float(om[-1]), cut=a.cut,
                modes=len(om), targets=list(tg), q0=q0.tolist(), captured=(weights.sum(0) / q0).tolist(),
                phase_range=float(np.ptp(phase)), phase_std=float(np.std(phase)))
    if a.odd:
        Bo = (even.U_odd.T @ B @ even.U_odd).tocsr()
        omo, Pho = sector_modes(*basis_odd, Bo, log)
        out.update(omega_odd=omo, noise_odd=noise_weights(*basis_odd, Pho, np.abs(psi[even.odd_reps])**2))
        del Pho
    meta['seconds'] = time.time() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    name = tag(N, a.theta, J, a.kern)
    np.savez_compressed(out_dir / f'{name}.npz', **out)
    (out_dir / f'{name}.json').write_text(json.dumps(meta, indent=1))
    log(f'done [{time.time() - t0:.0f}s]  captured {min(meta["captured"]):.12f}..{max(meta["captured"]):.12f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--J', type=float, nargs='+', required=True)
    ap.add_argument('--N', type=int, default=N_SITES)
    ap.add_argument('--theta', type=float, default=THETA, help='angle phi of the second-neighbour easy axis, in degrees')
    ap.add_argument('--kern', default=KERNEL)
    ap.add_argument('--cut', type=float, default=1e-11, help='smallest Walsh rate of the kernel kept, relative to the largest')
    ap.add_argument('--odd', action='store_true', help='also the reflection-odd modes (noise kernel only)')
    ap.add_argument('--runs', default=str(RUNS), help='output folder (default runs/sign_problem)')
    a = ap.parse_args()
    spec = KernelSpec.parse(a.kern)
    assert spec.act == 'cos' and spec.sb2 == 0, 'the kernel must be even in the spins'
    out_dir = Path(a.runs) / 'infinite_width'
    even = Even(a.N)
    rate = wht(kappa_table(a.N, spec, threads=4))                    # eigenvalues of K on the Walsh functions
    basis = even.walsh(rate, a.cut)
    basis_odd = even.walsh(rate, a.cut, odd=True) if a.odd else None
    print(f'{basis[0].shape[1]} Walsh functions kept in the even sector' + (f', {basis_odd[0].shape[1]} in the odd one' if a.odd else ''), flush=True)
    for J in a.J:
        if (out_dir / f'{tag(a.N, a.theta, J, a.kern)}.json').exists():
            print(f'{tag(a.N, a.theta, J, a.kern)} exists', flush=True)
            continue
        run(a, J, even, basis, basis_odd, out_dir)


if __name__ == '__main__':
    main()
