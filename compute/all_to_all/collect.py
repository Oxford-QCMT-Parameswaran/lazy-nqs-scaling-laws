"""Collect the all-to-all results of Fig. 2 from runs/all_to_all into data/all_to_all.

    python compute/all_to_all/collect.py [--runs runs/all_to_all] [--out data/all_to_all]

Reads runs/all_to_all/infinite/aatfim_N<N>_J0.5/exp.json (compute/all_to_all/infinite_width.py) for the sizes of Fig. 2 and writes

data/all_to_all/infinite_width_exp_J0.5.json
    {"J": 0.5, "kernel": "exp", "N": [64, 256, ...], "results": {"<N>": {...}, ...}} with, for each number of spins N:
    omega, c2   rates (descending) and weights of the total energy error E - E0 on the modes of the linearised flow, so that
                E(tau) - E0 = sum_k c2_k exp(-4 omega_k tau) + floor
    floor       energy error that the kept Walsh orders cannot remove (negligible)
    om_max      largest rate; q0 = E(0) - E0;  E0 the ground-state energy
    orders, lam even Walsh orders kept and their kernel eigenvalues / 2^N;  plateau  best energy error with orders <= l
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
J, KERN = 0.5, 'exp'
SIZES = (64, 256, 1024, 4096, 16384, 65536)
KEEP = ('omega', 'c2', 'floor', 'om_max', 'q0', 'E0', 'orders', 'lam', 'plateau')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default=str(ROOT / 'runs' / 'all_to_all'))
    ap.add_argument('--out', default=str(ROOT / 'data' / 'all_to_all'))
    a = ap.parse_args()
    results = {}
    for N in SIZES:
        r = json.loads((Path(a.runs) / 'infinite' / f'aatfim_N{N}_J{J:g}' / f'{KERN}.json').read_text())
        results[str(N)] = {k: r[k] for k in KEEP}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f'infinite_width_{KERN}_J{J:g}.json'
    f.write_text(json.dumps(dict(J=J, kernel=KERN, N=list(SIZES), results=results), indent=1))
    print('written', f)


if __name__ == '__main__':
    main()
