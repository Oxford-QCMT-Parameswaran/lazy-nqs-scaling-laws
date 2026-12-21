"""Noise kernel of VMC stochastic gradient descent on the frozen infinite-width kernel, to long times (Sec. IV A; Figs. 3, 11).

Continuous-time limit at fixed samples per unit time: with e = K^1/2 a and M = K^1/2 Bm K^1/2 = sum_k omega_k phi_k phi_k^T, and the
decoupling assumption <u(x)^2> = p(x) Sigma(tau) for the local-energy error u = (H - E0) D e (p = psi*^2, Sigma the local-energy
variance), the excess energy per site of SGD over full-batch descent is

    E_SGD(t) - E_GD(t) = (1/rho) int_0^t dt' S(t') Nk(t - t'),     Nk(t) = 4 E_{x ~ p} [ v_x^T M exp(-4 M t / omega_max) v_x ] / omega_max^2,

in units t = tau omega_max, rho = B / (eta omega_max) samples per unit time, S the local-energy variance per site and
v_x = K^1/2 delta_x.  This driver computes Nk(t) on 0.1 <= t <= --tmax (20 points per decade):

  * the average over x ~ p is the trace  sum_x p(x) v_x^T f(M) v_x = E_z[ v_z^T f(M) v_z ],  v_z = K^1/2 (psi* z), z random signs;
  * the fastest modes (theta_k, phi_k) of M come from one Lanczos run of --deflate steps with full reorthogonalisation (the leading
    Ritz pairs whose residual is below 1e-6 theta_k); their share of Nk is summed exactly;
  * the rest of every v_z goes through --steps Lanczos steps on M with those modes projected out (full reorthogonalisation);
  * the --probable most probable configurations can be taken exactly and left out of the signs (in the ordered phase they cause
    most of the noise of the trace estimate).
t_converged: up to there --steps and --steps / 2 agree within 3 per cent.

-> <out>/noise_kernel_<model>_N<N>_J<J>_<kern>.json  (no <model>_ for the plain TFIM): t, Nk, its local slope, Nk_top (the share of
   the fastest modes), Nk_sem (standard error of the trace estimate), t_converged, modes, slowest_mode, kappa0, settings

    python -m lazynqs.run.noise_kernel --model tfimpin --N 16 --par 0.5 --kern h3_exp0.6_cos_sb0.5 [--deflate 800 --steps 1000
        --vectors 8 --probable 0 --tmax 1e8]

Memory: (vectors + probable) x steps x 2^N doubles of Lanczos vectors (4 GB at N = 16 with 8 vectors and 1000 steps).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lazynqs.run._common import default_folder, log
from lazynqs.sgd import LinearisedVMC


def time_grid(tmax):
    """t = tau omega_max, 20 points per decade from 0.1 to tmax."""
    return 10**np.arange(-1, np.log10(tmax) + 1e-4, 0.05)


def local_slope(t, y, half=0.25):
    """-d ln y / d ln t from a straight-line fit over +-half a decade (nan where the window leaves the grid or y <= 0)."""
    lt = np.log10(t)
    out = np.full(len(t), np.nan)
    for i, c in enumerate(lt):
        m = (lt >= c - half) & (lt <= c + half)
        if c - half >= lt[0] and c + half <= lt[-1] and (y[m] > 0).all():
            out[i] = -np.polyfit(np.log(t[m]), np.log(y[m]), 1)[0]
    return out


def noise_kernel_long(P, om, T, vectors, steps, mode_steps, probable=0, seed=0, tol=1e-6):
    """Nk(t) on the grid T for very long times, where the slow rates need thousands of Lanczos steps (see the module docstring).
    P: lazynqs.sgd.LinearisedVMC; om: its omega_max."""
    n = P.n
    apply = lambda V: P.kmul_sqrt(P.psi * P.residual(P.kmul_sqrt(V)))
    tridiag = lambda al, be: np.linalg.eigh(np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1))
    rng = np.random.default_rng(seed)
    # the fastest modes
    v = rng.standard_normal(n)
    v -= v.mean()                                                  # the constant is the zero mode of M
    Q = np.zeros((mode_steps, n))
    Q[0] = v / np.linalg.norm(v)
    al, be = [], []
    for k in range(mode_steps):
        w = apply(Q[k][None, :])[0]
        al.append(float(Q[k] @ w))
        for _ in range(2):
            w -= Q[:k + 1].T @ (Q[:k + 1] @ w)
        be.append(float(np.linalg.norm(w)))
        if k < mode_steps - 1:
            Q[k + 1] = w / be[-1]
    th, V = tridiag(al, be)
    th, V = th[::-1], V[:, ::-1]
    ok = be[-1] * np.abs(V[-1]) < tol * th
    nd = int(np.argmin(ok)) if not ok.all() else len(ok)
    th, Phi = th[:nd], V[:, :nd].T @ Q
    del Q
    decay = lambda lam: lam[None, :] * np.exp(-4 * lam[None, :] * T[:, None])
    top = 4 * decay(th / om) @ ((P.kmul_sqrt(Phi)**2) @ P.psi**2) / om
    # the rest
    Z, best = rng.choice([-1.0, 1.0], size=(vectors, n)), np.argsort(P.psi)[::-1][:probable]
    Z[:, best] = 0
    Z = np.vstack([np.eye(1, n, x) for x in best] + [Z])           # rows: the probable configurations, then the random signs
    rows = len(Z)
    W = P.kmul_sqrt(P.psi * Z)
    W -= W.mean(1, keepdims=True)
    for _ in range(2):
        W -= (W @ Phi.T) @ Phi
    nrm = np.linalg.norm(W, axis=1)
    Q = np.zeros((rows, steps, n))
    Q[:, 0] = W / nrm[:, None]
    A, B = np.zeros((rows, steps)), np.zeros((rows, steps))
    for k in range(steps):
        W = apply(Q[:, k])
        A[:, k] = np.sum(Q[:, k] * W, axis=1)
        for _ in range(2):
            W -= (W @ Phi.T) @ Phi
            for i in range(rows):
                W[i] -= (Q[i, :k + 1] @ W[i]) @ Q[i, :k + 1]
        B[:, k] = np.linalg.norm(W, axis=1)
        if k < steps - 1:
            Q[:, k + 1] = W / B[:, k][:, None]
    del Q
    est = {}
    for m in (steps // 4, steps // 2, steps):
        est[m] = np.array([4 * decay(np.clip(t_, 0, None) / om) @ V_[0]**2 * c**2 / om
                           for c, (t_, V_) in ((nrm[i], tridiag(A[i, :m], B[i, :m])) for i in range(rows))])
    Nk, half, quarter = (top + est[m][:probable].sum(0) + est[m][probable:].mean(0) for m in (steps, steps // 2, steps // 4))
    conv = lambda a, b_: float(T[np.maximum(np.argmax(~(np.abs(a / b_ - 1) < 0.03)) - 1, 0)]) if (np.abs(a / b_ - 1) >= 0.03).any() else float(T[-1])
    return dict(t=T.tolist(), Nk=Nk.tolist(), slope=local_slope(T, Nk).tolist(), Nk_top=top.tolist(),
                Nk_sem=(est[steps][probable:].std(0, ddof=1) / np.sqrt(vectors)).tolist(), t_converged=conv(half, Nk),
                t_converged_half=conv(quarter, half), modes=nd, slowest_mode=float(th[-1] / om), kappa0=P.kappa0 / om, vectors=vectors,
                probable=probable, steps=steps, mode_steps=mode_steps)


def output_file(folder, model, N, par, kern):
    pre = '' if model == 'tfim' else f'{model}_'
    return Path(folder) / f'noise_kernel_{pre}N{N}_J{par:g}_{kern}.json'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--N', type=int, required=True)
    ap.add_argument('--par', type=float, required=True, help='coupling J')
    ap.add_argument('--model', default='tfim', choices=('tfim', 'annni', 'tfimpin'))
    ap.add_argument('--kern', default='h4_exp1_relu', help='infinite-width kernel (lazynqs.kernel)')
    ap.add_argument('--deflate', type=int, default=800, help='Lanczos steps for the fastest modes, which are treated exactly')
    ap.add_argument('--steps', type=int, default=1000, help='Lanczos steps per trace vector for the rest')
    ap.add_argument('--vectors', type=int, default=8, help='random-sign trace vectors')
    ap.add_argument('--probable', type=int, default=0, help='this many most probable configurations exactly')
    ap.add_argument('--tmax', type=float, default=1e8, help='last t of the grid (20 points per decade from t = 0.1)')
    ap.add_argument('--recompute', action='store_true', help='recompute an existing result')
    ap.add_argument('--derived', default='', help='output folder (default: runs/<model group>/noise_kernel)')
    a = ap.parse_args(argv)
    folder = Path(a.derived) if a.derived else default_folder(a.model, 'noise_kernel')
    folder.mkdir(parents=True, exist_ok=True)
    f = output_file(folder, a.model, a.N, a.par, a.kern)
    if f.exists() and not a.recompute:
        nk = json.loads(f.read_text())
    else:
        P = LinearisedVMC(a.N, a.par, a.kern, model=a.model)
        nk = noise_kernel_long(P, P.omega_max(), time_grid(a.tmax), a.vectors, a.steps, a.deflate, probable=a.probable)
        f.write_text(json.dumps(nk))
    sl, t = np.array(nk['slope'], float), np.array(nk['t'])
    dec = [int(np.argmin(abs(t - 10.0**k))) for k in range(0, int(np.log10(t[-1]) + 0.01))]
    log(f'N={a.N} J={a.par:g}: {nk["modes"]} modes exactly (down to {nk["slowest_mode"]:.2e} omega_max); converged to t = '
        f'{nk["t_converged"]:.2g} ({nk["t_converged_half"]:.2g} with half the steps); sampling error up to there '
        f'{np.max((np.array(nk["Nk_sem"]) / np.array(nk["Nk"]))[t <= nk["t_converged"]]):.1e}; noise-kernel slope at t = 1, 10, ...: '
        + ' '.join(f'{sl[i]:.2f}' for i in dec))


if __name__ == '__main__':
    main()
