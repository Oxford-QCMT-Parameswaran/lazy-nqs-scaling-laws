"""Frozen infinite-width kernel trained by VMC stochastic gradient descent with B samples per step (Sec. IV A; Fig. 3).

One run = chain length N, coupling J, step size eta (units 1/omega_max) and samples per unit time rho = B / (eta omega_max), both
fixed for the whole run (B = round(rho * eta) configurations per step; rho = 0 is full-batch gradient descent with the same step).
R independent replicas share the parameters; the energy error per site of every replica is measured exactly on a grid of times
tau * omega_max (20 per decade, from 0.1 to --tau-max).  Model and conventions: lazynqs.sgd (the error e = f - log psi* on all 2^N
configurations, linearised local energies, exact sampling from psi*^2).

-> <out>/<problem>/<kern>_eta<eta>_rho<rho>_seed<seed>.npz   taus (units 1/omega_max), E and S (R x T: energy error and local-energy
                                                             variance per site)
   <out>/<problem>/<kern>_eta<eta>_rho<rho>_seed<seed>.json  parameters, B, omega_max, omega_top, sum of all rates, diverged_at, timing

    python -m lazynqs.run.batch_sgd --model tfimpin --N 16 --par 0.5 --kern h3_exp0.6_cos_sb0.5 --eta 0.3 --rho 0,100,1000 [--R 8]
    (--eta and --rho take comma-separated lists; existing outputs are skipped unless --force)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from lazynqs import models
from lazynqs.run._common import default_folder, log
from lazynqs.sgd import LinearisedVMC, run


def output_name(kern, eta, rho, seed):
    return f'{kern}_eta{eta:g}_rho{rho:g}_seed{seed}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--N', type=int, required=True)
    ap.add_argument('--model', default='tfim', choices=('tfim', 'annni', 'tfimpin'))
    ap.add_argument('--par', type=float, required=True, help='coupling J')
    ap.add_argument('--eta', default='0.3', help='step size(s) in units of 1/omega_max')
    ap.add_argument('--rho', default='0', help='samples per unit tau*omega_max (0: full batch)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--R', type=int, default=8, help='replicas (1 for full batch)')
    ap.add_argument('--tau-max', type=float, default=1e4)
    ap.add_argument('--kern', default='h4_exp1_relu', help='infinite-width kernel (lazynqs.kernel)')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--data', default='', help='output folder (default: runs/<model group>/batch_sgd)')
    a = ap.parse_args(argv)
    folder = (Path(a.data) if a.data else default_folder(a.model, 'batch_sgd')) / models.problem_tag(a.model, a.N, a.par)
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(float(eta), float(rho)) for eta in a.eta.split(',') for rho in a.rho.split(',')
            if a.force or not (folder / f'{output_name(a.kern, float(eta), float(rho), a.seed)}.json').exists()]
    if not todo:
        return
    t0 = time.time()
    P = LinearisedVMC(a.N, a.par, a.kern, model=a.model)
    om_max, om_top, rate_sum = P.omega_max(), P.omega_top(), P.rate_sum()
    taus = 10**np.arange(-1, np.log10(a.tau_max) + 1e-9, 0.05)
    for eta, rho in todo:
        B = 0 if rho == 0 else max(2, int(round(rho * eta)))
        t1 = time.time()
        E, S, diverged_at = run(P, eta / om_max, B, taus / om_max, R=a.R, rng=np.random.default_rng(1000 * a.seed + 17))
        diverged_at *= om_max                                      # like taus: in units of 1/omega_max
        name = output_name(a.kern, eta, rho, a.seed)
        np.savez(folder / f'{name}.npz', taus=taus, E=E, S=S)
        meta = dict(model=a.model, N=a.N, J=a.par, kern=a.kern, eta=eta, rho=rho, B=B, R=E.shape[0], seed=a.seed, tau_max=a.tau_max,
                    omega_max=om_max, omega_top=om_top, rate_sum=rate_sum, diverged_at=diverged_at, steps=int(np.ceil(taus[-1] / eta)),
                    seconds=time.time() - t1, setup_seconds=t1 - t0 if (eta, rho) == todo[0] else 0.0, producer='lazynqs.run.batch_sgd')
        (folder / f'{name}.json').write_text(json.dumps(meta, indent=1))
        m = np.nanmean(E, axis=0)
        pick = [i for i, x in enumerate(taus) if np.isclose(x, [1, 10, 100, 1e3, 1e4]).any()]
        log(f'N={a.N} J={a.par:g} eta={eta:g} rho={rho:g} B={B}: ' + (f'DIVERGED at tau*om {diverged_at:.3g}; ' if np.isfinite(diverged_at) else '')
            + 'E at tau*om 1, 10, 100, 1e3, 1e4: ' + ' '.join(f'{m[i]:.3e}' for i in pick) + f' [{time.time() - t1:.0f}s]')


if __name__ == '__main__':
    main()
