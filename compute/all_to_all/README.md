# All-to-all Ising model (Fig. 2)

The mean-field transverse-field Ising model of Eq. (25), learned by a lazy network with the inner-product kernel
K(s, s') = exp(s·s'/N) (Eq. (15) with Υ(u) = exp(u)).  Because of the permutation symmetry the frozen-kernel flow is solved
exactly in the symmetric sector (N + 1 configurations instead of 2^N), in high precision with mpmath
(`lazynqs.meanfield`).

## Commands (paper settings)

From the repository root, with the package installed (`pip install -e .`):

```bash
python compute/all_to_all/infinite_width.py --N 64,256,1024,4096,16384,65536 --J 0.5
python compute/all_to_all/collect.py
python figures/fig02_all_to_all.py
```

`infinite_width.py` writes `runs/all_to_all/infinite/aatfim_N<N>_J0.5/exp.json`; `collect.py` gathers the six sizes into
`data/all_to_all/infinite_width_exp_J0.5.json`, which the figure reads.

## Resources

One core.  Up to N = 4096 each size takes seconds (N = 4096: 3 s, 80 MB of memory); N = 16384 and N = 65536 take about
4 minutes each.  The whole figure is recomputed in under 10 minutes.
