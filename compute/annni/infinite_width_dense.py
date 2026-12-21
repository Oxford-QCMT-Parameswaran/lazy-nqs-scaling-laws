"""All modes of the infinite-width NTK flow of the ANNNI chain, Eq. (H1), in the sector symmetric under the site reflection and
the global spin flip (lazynqs.dense), so that the learning curve
    (E(tau) - E0) / N = sum_k c2_k exp(-4 omega_k tau / omega_max) / N
is known at every time (Figs. 9 and 14).

    python compute/annni/infinite_width_dense.py --N 16 --J 0.5,1,2,4,8,16,32,64 [--kern h3_poly1_cos --threads 8]

Writes runs/annni/infinite_dense/annni_k0.5_N<N>op_J<J>/<kern>.json (summary, om_max) and .npz (oo = omega / omega_max, c2, El, tl).
Existing results are kept.
"""
import argparse
from pathlib import Path

from lazynqs import dense
from lazynqs.kernel import KernelSpec

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--N', type=int, default=16)
    ap.add_argument('--J', default='0.5,1,2,4,8,16,32,64', help='comma-separated couplings')
    ap.add_argument('--kern', default='h3_poly1_cos')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', default=str(ROOT / 'runs' / 'annni' / 'infinite_dense'))
    a = ap.parse_args()
    dense.run('annni', a.N, [float(x) for x in a.J.split(',')], [KernelSpec.parse(a.kern)], a.out, threads=a.threads,
              log=lambda s: print(s, flush=True))


if __name__ == '__main__':
    main()
