"""Frozen-kernel learning of the all-to-all TFIM ground state, Eq. (25), at infinite width (Sec. III B, Fig. 2).

For each number of spins N and coupling J: the modes of the linearised flow in the sector symmetric under permutations and the
global spin flip, in high precision (mpmath).  The default kernel is the inner-product kernel K(s, s') = exp(s.s'/N) of Fig. 2,
whose order-l eigenvalue is ~ N^-l (Eq. (22)); `--kern` also accepts the name of a one-hidden-layer MLP kernel, e.g. h1_flat_relu.

    python compute/all_to_all/infinite_width.py --N 64,256,1024,4096,16384,65536 --J 0.5

writes runs/all_to_all/infinite/aatfim_N<N>_J<J>/<kern>.json with
  orders              even Walsh orders kept (2 .. L)
  lam                 kernel eigenvalue of each order divided by 2^N
  omega, c2           rates (descending) and weights of the total energy error E - E0 on them
  floor               energy error that the kept orders cannot remove
  plateau             best energy error reachable with orders <= l, for every kept l (Eq. (27))
  E0, q0, om_max      ground-state energy, initial (linearised) energy error, largest rate (the unit of time)
"""
import argparse
import json
import time
from pathlib import Path

import mpmath as mp

from lazynqs import meanfield, models

RUNS = Path(__file__).resolve().parents[2] / 'runs' / 'all_to_all'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--N', required=True, help='comma-separated numbers of spins')
    ap.add_argument('--J', default='0.5', help='comma-separated couplings')
    ap.add_argument('--kern', default='exp', help="'exp' for exp(s.s'/N), or an MLP kernel name such as h1_flat_relu")
    ap.add_argument('--rel', type=int, default=40, help='keep orders down to eigenvalues 10^-rel of the order-2 one')
    ap.add_argument('--runs', default=str(RUNS), help='output folder (default runs/all_to_all)')
    ap.add_argument('--redo', action='store_true', help='recompute existing results')
    a = ap.parse_args()
    out_dir = Path(a.runs) / 'infinite'
    for N in [int(x) for x in a.N.split(',')]:
        for J in [float(x) for x in a.J.split(',')]:
            out = out_dir / models.problem_tag('aatfim', N, J) / f'{a.kern}.json'
            if out.exists() and not a.redo:
                continue
            t0 = time.time()
            sol = meanfield.solve(N, J, a.kern, rel=a.rel, log=lambda s: print(s, flush=True))
            f = float
            res = dict(d=N, J=J, kern=a.kern, rel=a.rel, dps=40 + 2 * a.rel, orders=sol['orders'],
                       lam=[f(sol['lam'][l] / mp.mpf(2)**N) for l in sol['orders']],
                       omega=[f(x) for x in sol['omega']], c2=[f(x) for x in sol['c2']], floor=f(sol['floor']),
                       plateau={str(l): f(v) for l, v in sol['plateau'].items()}, E0=f(sol['E0']), E0_digits=mp.nstr(sol['E0'], 30),
                       q0=f(sol['q0']), om_max=f(sol['om_max']), sum_check=f(sol['sum_check']), seconds=time.time() - t0)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, indent=1))
            print(f'   written {out} [{res["seconds"]:.1f}s]', flush=True)


if __name__ == '__main__':
    main()
