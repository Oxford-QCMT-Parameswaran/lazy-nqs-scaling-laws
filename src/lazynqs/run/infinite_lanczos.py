"""Infinite-width frozen-NTK flow of the TFIM chain with its left end pinned (model 'tfimpin' of lazynqs.models: a fixed up spin
next to site 0), linearised around the ground state and started from f = 0 (Secs. III D-E, IV B; Figs. 1, 3, 4, 6, 11, 13).

The flow de/dtau = -2 K B e of the error e = f - log psi*, with B = D (H - E0) D and D = diag psi*, is solved by Lanczos for K B in
the B inner product on all 2^N configurations (no symmetry projection: the pinned chain has none), started from e0 = -log psi*.
K is applied with fast Walsh-Hadamard transforms (lazynqs.walsh), H matrix-free (lazynqs.lanczos).  The Ritz values and weights
are a Gauss quadrature of the spectral measure of the target and give E(t) on a logarithmic grid of t = tau omega_max.
--state cat runs the plain open chain (symmetric ground state, projected on the sector even under reflection and global spin flip)
with the same kernel.

Output  <out>/<problem>/<kern>.json  with <problem> = tfimpin_N<N>op_J<J> (pinned) or tfim_N<N>op_J<J> (open chain):
  om_max          top rate of K B: the time unit 1 / omega_max of every run of the paper (--om-max of train_network)
  E0, q0          ground-state energy and <e0, B e0>
  tl, El          the curve: energy error per site against t = tau omega_max
  slopes          -d ln E / d ln t fitted on two-decade windows
  ritz, ritz_w    the rates (Ritz values) and the target weight on them
  tau_converged   the time up to which the curve from 3/4 of the Lanczos steps agrees within 1 % (later times are not resolved)

    python -m lazynqs.run.infinite_lanczos --N 16 --J 0.5 1 2 [--kern h3_exp0.6_cos_sb0.5] [--kmax 12000] [--tmax 1e9]

Needs numba.  Memory about 16 vectors of 2^N doubles (34 GB at N = 28).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numba as nb
import numpy as np
import scipy.sparse.linalg as sla

from lazynqs import lanczos as lz
from lazynqs import models, spectral
from lazynqs.kernel import KernelSpec, kappa_table
from lazynqs.run._common import default_folder, log
from lazynqs.walsh import kernel_eigenvalues


class Chain(lz.Problem):
    """Open TFIM chain with its ground state (psi, E0); spins s = 1 - 2 bit, so bit 0 is 'up'.
    state: 'left' (fixed up spin at the ghost site -1: the pinned chain) or 'cat' (plain open chain)."""

    def __init__(self, N, J, state='left'):
        super().__init__('tfim', N)
        assert state in ('cat', 'left')
        self.state = state
        self.set_par(J)
        if state == 'left':
            self.diag = self.diag - J * (1 - 2 * (self.states & 1))
        self._ground()

    def project(self, v):
        """Projection on the sector of the state: reflection and global flip (cat), none (left)."""
        if self.state == 'cat':
            lz.symmetrise(v, self.reflected, self.tmp)

    def _ground(self, maxit=40000):
        """ARPACK eigenvector, polished by power iteration with c - H (positive terms only: relative accuracy of every amplitude,
        since log psi* is the target).  The projection is applied in every step of the polish: for the symmetric state of the
        open chain at J > 1 the odd partner is almost degenerate, and its component, fed by rounding, would otherwise decay only
        at the rate of that tiny splitting."""
        n = self.n
        out = np.empty(n)

        def matvec(x):
            self.H(np.ascontiguousarray(x, dtype=float).ravel(), out)
            return out.copy()

        # ARPACK indexes with 32-bit integers: its Krylov basis n x ncv must stay below 2^31 entries (ncv = 7 at N = 28), and its
        # default maxiter = 10 n overflows.  The polish below converges the state to 1e-11 either way.
        ncv = int(min(24, (2**31 - 1) // n - 1))
        _, V = sla.eigsh(sla.LinearOperator((n, n), matvec=matvec, dtype=float), k=1, which='SA', v0=np.ones(n), tol=1e-12, ncv=ncv,
                         maxiter=200000)
        v = np.maximum(np.abs(V[:, 0]), 1e-300)
        self.project(v)
        c = float(self.diag.max())
        v2 = np.empty(n)
        change = np.inf
        for it in range(maxit):
            self.H(v, v2)
            v2 *= -1
            v2 += c * v
            self.project(v2)
            v2 /= np.linalg.norm(v2)
            if it % 50 == 49:
                change = float(np.max(np.abs(v2 / v - 1)))
                if change < 1e-11:
                    v, v2 = v2, v
                    break
            v, v2 = v2, v
        self.project(v)
        v /= np.linalg.norm(v)
        self.H(v, v2)
        self.E0 = float(v @ v2)
        assert v.min() > 0 and change < 1e-6, f'ground state polish failed ({change:.1e})'
        self.psi = v
        self.polish_its = it + 1


def lanczos(P, khat, kmax):
    """Lanczos coefficients of K B in the B inner product, started from e0 = -log psi* (see lazynqs.lanczos)."""
    n = P.n
    q = -np.log(P.psi)
    lz.remove_null(q, P.psi)
    p = np.empty(n)
    P.B(q, p)
    q0 = float(q @ p)
    q /= np.sqrt(q0)
    p /= np.sqrt(q0)
    q_prev = np.zeros(n)
    w = np.empty(n)
    Bw = np.empty(n)
    al, be = [], []
    b_prev = 0.0
    for _ in range(kmax):
        P.K(p, khat, w)
        a = float(p @ w)
        w -= a * q
        w -= b_prev * q_prev
        P.project(w)
        lz.remove_null(w, P.psi)
        P.B(w, Bw)
        b2 = float(w @ Bw)
        al.append(a)
        if not b2 > 1e-28 * max(1.0, a * a):
            be.append(0.0)
            break
        b = np.sqrt(b2)
        be.append(b)
        q_prev, q = q, q_prev
        np.multiply(w, 1 / b, out=q)
        np.multiply(Bw, 1 / b, out=p)
        b_prev = b
    return np.array(al), np.array(be), q0


def out_file(data, N, J, kern, state):
    return Path(data) / models.problem_tag('tfimpin' if state == 'left' else 'tfim', N, J) / f'{kern}.json'


def run(N, Js, kern, state, kmax, tmax, redo=False, data=None, threads=8):
    data = data or default_folder('tfimpin', 'infinite_lanczos')
    nb.set_num_threads(max(1, min(threads, nb.config.NUMBA_NUM_THREADS)))
    kappa = kappa_table(N, KernelSpec.parse(kern), threads=threads)
    khat = kernel_eigenvalues(kappa)
    odd = np.array([bin(i).count('1') % 2 for i in range(1 << min(N, 12))], bool)       # parity of the low 12 bits is enough to report
    taus = spectral.time_grid(tmax)
    for J in Js:
        f = out_file(data, N, J, kern, state)
        if f.exists() and not redo:
            log(f'{f.parent.name}/{f.name}: exists')
            continue
        t0 = time.time()
        P = Chain(N, J, state)
        al, be, q0 = lanczos(P, khat, kmax)
        meta, El = spectral.analyse_coefficients(al, be, q0, N, taus)
        th, w, om = spectral.quadrature(al, be, q0)
        th, w = np.asarray(th), np.asarray(w)
        E34, _ = spectral.curve_from_coefficients(al, be, q0, N, taus, k=3 * len(al) // 4, om_max=om)
        bad = np.nonzero(np.abs(E34 / El - 1) > 0.01)[0]
        horizon = float(taus[bad[0] - 1]) if len(bad) and bad[0] > 0 else float(taus[-1])
        keep = w > 1e-18 * q0
        slopes = {f'1e{a}-1e{a + 2}': float(spectral.window_slope(taus, El, 10.0**a, 10.0**(a + 2)))
                  for a in range(1, int(round(math.log10(tmax))) - 1)}
        s0 = 1 - 2 * (P.states & 1)
        mid = 1 - 2 * ((P.states >> (N // 2)) & 1)
        out = dict(N=N, J=J, state=state, model='tfimpin' if state == 'left' else 'tfim', kernel=kern, k=len(al), E0=P.E0, om_max=float(om),
                   q0=q0, kappa0=float(kappa[0]), odd_eigenvalue_max=float(np.abs(khat[:len(odd)][odd]).max()),
                   m_left=float(P.psi**2 @ s0), m_mid=float(P.psi**2 @ mid), psi_range=float(P.psi.min() / P.psi.max()),
                   slopes=slopes, tau_converged=horizon, tl=taus.tolist(), El=El.tolist(), ritz=th[keep].tolist(), ritz_w=w[keep].tolist())
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out))
        log(f'{f.parent.name} {kern}: k={len(al)}, E0/N={P.E0 / N:.10f}, om_max={om:.12g}, <s> left {out["m_left"]:.3f} middle {out["m_mid"]:.3f}, '
            f'slopes {{{", ".join(f"{k}: {v:.2f}" for k, v in slopes.items())}}}, converged to {horizon:.1e}  [{time.time() - t0:.0f}s]')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--N', type=int, default=16)
    ap.add_argument('--J', type=float, nargs='+', required=True)
    ap.add_argument('--kern', default='h3_exp0.6_cos_sb0.5', help='architecture, named as its infinite-width kernel (lazynqs.kernel)')
    ap.add_argument('--state', choices=('left', 'cat'), default='left', help='left: the pinned chain; cat: the plain open chain')
    ap.add_argument('--kmax', type=int, default=12000, help='Lanczos steps')
    ap.add_argument('--tmax', type=float, default=1e9, help='the time grid runs to 10 tmax')
    ap.add_argument('--redo', action='store_true', help='recompute existing results')
    ap.add_argument('--threads', type=int, default=8, help='threads of the kernel table and of the numba loops')
    ap.add_argument('--data', default='', help='output folder (default: runs/tfim_chain/infinite_lanczos)')
    a = ap.parse_args(argv)
    run(a.N, a.J, a.kern, a.state, a.kmax, a.tmax, a.redo, a.data or None, a.threads)


if __name__ == '__main__':
    main()
