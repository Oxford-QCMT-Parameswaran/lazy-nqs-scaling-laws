# Theory of scaling laws for lazy training dynamics of neural quantum states

Welcome! This repository is the companion code to the paper

> **Theory of scaling laws for lazy training dynamics of neural quantum states**
> Tevž Lotrič, S. A. Parameswaran, and Akshat Pandey
> [arXiv:2612.35604](https://arxiv.org/abs/2612.35604)

It contains everything needed to redraw every figure of the paper from the processed results, and the code and exact settings
used to compute those results in the first place.

## What the paper is about

Neural quantum states (NQS) represent a many-body wavefunction by a neural network, $\langle s|\psi_\theta\rangle =
e^{f_\theta(s)}$, and are trained by minimising the variational energy. We study this training in the *lazy* regime of wide
networks, where the network evolves with its neural tangent kernel (NTK) frozen at initialisation. There the learning
dynamics can be understood in detail: the energy converges to the ground state as a power law in training time,

$$E(\tau) - E_0 \sim \tau^{-\min(\beta,2)} + \frac{1}{C}\,\tau^{-(1-1/\alpha)} + \frac{1}{B}\,\tau^{-(2-1/\alpha)},$$

with a task exponent $\beta$ set by the ground state (through its perturbative structure and its phase), a kernel exponent
$\alpha$ set by the architecture, and corrections from finite width $C$ and finite batch size $B$. This solvable reference
then lets us understand trained networks, stochastic reconfiguration (MinSR) and compute-optimal scaling.

The code covers the four models of the paper:

| Model | Where in the paper | Folder |
| --- | --- | --- |
| Pinned transverse-field Ising chain (Eq. 30) | Sections III–V, Appendices C–E | `tfim_chain` |
| All-to-all (mean-field) Ising model (Eq. 25) | Section III B, Appendix A | `all_to_all` |
| Ising chain with a sign problem (Eq. G6) | Appendix G | `sign_problem` |
| Axial next-nearest-neighbour Ising (ANNNI) chain (Eq. H1) | Appendix H | `annni` |

## Quick start: redraw the figures

The processed results are in [`data/`](data/), so every figure can be redrawn in a few minutes on a laptop.

```bash
git clone https://github.com/Oxford-QCMT-Parameswaran/lazy-nqs-scaling-laws.git
cd lazy-nqs-scaling-laws
pip install -e ".[figures]"          # numpy, scipy, mpmath, matplotlib
python figures/make_all.py           # all figures -> figures/output/
python figures/fig03_ising_chain_ntk.py   # or one figure at a time
```

The figures are typeset with LaTeX in the fonts of the paper if a LaTeX installation is found (`latex` on the PATH);
otherwise matplotlib's own Computer Modern is used, which looks very close. Fig. 7 is a TikZ drawing and needs `pdflatex`.

## The figures

| Figure | What it shows | Script | Data |
| --- | --- | --- | --- |
| 1 | Power-law convergence of training on the Ising chain, and compute-optimal width scaling | [`fig01_headline.py`](figures/fig01_headline.py) | `data/tfim_chain` |
| 2 | Staircase learning of the all-to-all Ising model by a lazy MLP | [`fig02_all_to_all.py`](figures/fig02_all_to_all.py) | `data/all_to_all` |
| 3 | Lazy learning of the Ising chain: spectra, infinite against finite width, exponents against $J$ | [`fig03_ising_chain_ntk.py`](figures/fig03_ising_chain_ntk.py) | `data/tfim_chain` |
| 4 | Frozen NTK against trained networks (gradient descent, MinSR) across the phase diagram | [`fig04_trained_networks.py`](figures/fig04_trained_networks.py) | `data/tfim_chain` |
| 5 | MinSR against exact imaginary-time evolution | [`fig05_minsr_imaginary_time.py`](figures/fig05_minsr_imaginary_time.py) | `data/tfim_chain` |
| 6 | System-size dependence of the infinite-width exponent | [`fig06_finite_size.py`](figures/fig06_finite_size.py) | `data/tfim_chain` |
| 7 | Sketch of the MLP and CNN architectures | [`fig07_cnn_sketch.tex`](figures/fig07_cnn_sketch.tex) | – |
| 8 | Lazy learning of a ground state with a sign structure | [`fig08_sign_problem.py`](figures/fig08_sign_problem.py) | `data/sign_problem` |
| 9 | Frozen NTK against trained networks on the ANNNI chain | [`fig09_annni.py`](figures/fig09_annni.py) | `data/annni` |
| 10 | Learning the critical ANNNI chain: size dependence of the exponent | [`fig10_annni_critical.py`](figures/fig10_annni_critical.py) | `data/annni` |
| 11 | Learning curves and fits behind Fig. 3(d) | [`fig11_ising_chain_fits.py`](figures/fig11_ising_chain_fits.py) | `data/tfim_chain` |
| 12 | Learning curves and fits behind Fig. 8(d) | [`fig12_sign_problem_fits.py`](figures/fig12_sign_problem_fits.py) | `data/sign_problem` |
| 13 | Learning curves and fits behind Fig. 4(d) | [`fig13_trained_network_fits.py`](figures/fig13_trained_network_fits.py) | `data/tfim_chain` |
| 14 | Learning curves and fits behind Fig. 9(d) | [`fig14_annni_fits.py`](figures/fig14_annni_fits.py) | `data/annni` |

All exponents shown in the figures are fitted by the figure scripts from the shipped curves.

## Repository layout

```
src/lazynqs/        the library: models, kernels, spectra, linearised (frozen-kernel) flows, networks, MinSR
src/lazynqs/run/    command-line drivers that produce the raw results (python -m lazynqs.run.<driver>)
compute/<model>/    how the results of each model were computed: exact commands, run times and memory (README.md),
                    model-specific scripts, and collect.py, which turns raw results into data/<model>/
data/<model>/       the processed results the figures are drawn from (see data/README.md)
figures/            one script per figure of the paper; figures/output/ receives the PDFs
tests/              unit tests of the library and smoke tests of the drivers
```

## Reproducing the data

The processed results in `data/` were computed with the code in this repository. To recompute them, follow
`compute/<model>/README.md`: each lists the commands at the settings of the paper, which write raw results under `runs/`,
then `python compute/<model>/collect.py` rebuilds `data/<model>/` from them, and the figure scripts redraw the figures.

Most of the computations are light, but a few are not: the full spectra of the infinite-width kernel for the $N = 16$ chain
need about 250 GB of memory, and the widest finite-width networks were built on a GPU. Each README states what its runs
need. Install the optional dependencies with `pip install -e ".[all]"` (numba for the CPU kernels, JAX for networks and
GPU runs, pytest).

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Citation

If you use this code, please cite the paper:

```bibtex
@article{lotric2026lazy,
  title         = {Theory of scaling laws for lazy training dynamics of neural quantum states},
  author        = {Lotri{\v{c}}, Tev{\v{z}} and Parameswaran, S. A. and Pandey, Akshat},
  journal       = {arXiv preprint arXiv:2612.35604},
  eprint        = {2612.35604},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.dis-nn},
  url           = {https://arxiv.org/abs/2612.35604},
  year          = {2026}
}
```

## License

MIT; see [LICENSE](LICENSE). Questions and comments are welcome as GitHub issues.

---

*This README and the folder structure of the repository were organised by Claude Opus 5.5.*
