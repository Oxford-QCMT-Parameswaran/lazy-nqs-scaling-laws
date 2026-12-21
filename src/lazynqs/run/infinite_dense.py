"""All modes of the infinite-width frozen-NTK flow by dense diagonalisation (lazynqs.dense), so that the target spectrum (the
cumulative target weight P(omega) and the mode count; Figs. 1(a) and 3) and the curve E(t) are known exactly at every time.

  --model tfimpin   the pinned TFIM chain: no symmetry, every configuration is its own orbit (2^N states)
  --model annni     the ANNNI chain (kappa = 1/2): the sector even under reflection and global spin flip

    python -m lazynqs.run.infinite_dense --model tfimpin --N 14 --J 0.5,0.85 [--kern h3_exp0.6_cos_sb0.5] [--threads 8]
    python -m lazynqs.run.infinite_dense --model annni --N 16 --J 1,4,16,64 [--kern h3_poly1_cos]
->  <out>/<problem>/<kern>.json (summary) and .npz (oo = omega / omega_max, c2: target weight per mode, El, tl: the curve)

Cost: dense matrices of the size of the sector and two dense symmetric eigenvalue problems per coupling.  Pinned chain N = 14:
16 384 states, 2 GB per matrix, minutes; N = 16: 65 536 states, 34 GB per matrix, about 250 GB of memory and hours.  ANNNI N = 16:
16 512 orbits, minutes to tens of minutes on 8 cores, about 15 GB.  BLAS threads: OMP_NUM_THREADS / OPENBLAS_NUM_THREADS.
Existing result files are kept.
"""
import argparse

from lazynqs import dense
from lazynqs.kernel import KernelSpec
from lazynqs.run._common import default_folder, log

DEFAULTS = {'tfimpin': dict(N=14, J='0.5', kern='h3_exp0.6_cos_sb0.5'), 'annni': dict(N=16, J='1,4,16,64', kern='h3_poly1_cos')}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='tfimpin', choices=tuple(DEFAULTS))
    ap.add_argument('--N', type=int, default=None, help='chain length (default: 14 for tfimpin, 16 for annni)')
    ap.add_argument('--J', default=None, help='comma-separated couplings (default: 0.5 for tfimpin, 1,4,16,64 for annni)')
    ap.add_argument('--kern', default=None, help='architecture, named as its infinite-width kernel (default: h3_exp0.6_cos_sb0.5 for '
                    'tfimpin, h3_poly1_cos for annni)')
    ap.add_argument('--threads', type=int, default=8, help='threads of the kernel table')
    ap.add_argument('--data', default='', help='output folder (default: runs/<model group>/infinite_dense)')
    a = ap.parse_args(argv)
    d = DEFAULTS[a.model]
    N, J, kern = a.N or d['N'], a.J or d['J'], a.kern or d['kern']
    dense.run(a.model, N, [float(x) for x in J.split(',')], [KernelSpec.parse(kern)], a.data or default_folder(a.model, 'infinite_dense'),
              threads=a.threads, log=log)


if __name__ == '__main__':
    main()
