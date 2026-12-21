# Chain with a sign problem (Figs. 8 and 12)

The non-stoquastic chain of Eq. (G6) (Appendix G 2):

    H = -sum_i X_i - J sum_i [Z_i Z_{i+1} + A_i A_{i+2}],    A_i = cos(phi) Z_i + sin(phi) Y_i,

on an open chain of N = 16 spins, with phi = 30 degrees. log psi = f + i g is learned by two networks with the same architecture:
f gives the amplitude and g the phase. Both are the cosine CNN `h3_exp0.6_cos` without biases, which is even in the spins. The
target log psi0 is taken on the branch of perturbation theory (Eq. (G5)), and is compared with the principal value.

| script | what it computes |
|---|---|
| `model.py` | the Hamiltonian as Pauli strings, its ground state, the branch of perturbation theory, and functions even under the global spin flip (shared by the other scripts) |
| `infinite_width.py` | the infinite-width frozen-kernel flow, all modes exactly: rates, weights of both branches, and the batch-noise weights (Sec. IV A) |
| `finite_width.py` | the empirical NTKs of networks of width C at initialisation (`build`), and the Lanczos coefficients of their frozen-kernel flows (`run`) |
| `collect.py` | gathers the raw runs into `data/sign_problem/` |

## Commands (paper settings)

From the repository root, with the package installed (`pip install -e .`):

```bash
JS="0.025 0.05 0.075 0.1 0.125 0.15 0.175 0.2 0.225 0.25 0.275 0.3 0.325 0.35 0.375 0.4 0.425 0.45 0.5"

# infinite width (Fig. 8(a), the black curves of 8(b, c), task and batch exponents of 8(d), Fig. 12)
python compute/sign_problem/infinite_width.py --J $JS --odd

# finite width: amplitude network seed 0, phase network seed 1, widths C = 32, 128, 512
for C in 32 128 512; do
  for seed in 0 1; do python compute/sign_problem/finite_width.py build --C $C --seed $seed; done
  python compute/sign_problem/finite_width.py run --C $C --J $JS
done

python compute/sign_problem/collect.py
python figures/fig08_sign_problem.py
python figures/fig12_sign_problem_fits.py
```

The defaults are the paper's settings: `--N 16 --theta 30 --kern h3_exp0.6_cos --cut 1e-11`, and `--steps 5000` for `run`.
Raw outputs go to `runs/sign_problem/`:

- `infinite_width/two_N16_th30_J<J>_h3_exp0.6_cos.{npz,json}`
- `kernels/ntk_even_N16_h3_exp0.6_cos_C<C>_seed<seed>.npy` (8.6 GB each)
- `finite_width/two_N16_th30_J<J>_h3_exp0.6_cos_C<C>_seed0.{npz,json}`

`collect.py` writes two files:

- `data/sign_problem/infinite_width_N16.npz`: modes, the weights of both branches, and the noise weights.
- `data/sign_problem/finite_width_N16.npz`: (E - E0)/N of the frozen networks, cut where the Lanczos curve stops being converged.

## Method in brief

- **Symmetries.** The cosine networks and log psi0 are even under the global spin flip, so everything is done on the
  2^15 configurations with the last spin up. The kernel's Walsh rates fall over more than 12 decades. Walsh functions
  whose rate is below 1e-11 times the largest are dropped: they are not learned on the times shown (t ≤ 1e8).
- **Infinite width.** M = K^1/2 B K^1/2 is diagonalised in the sector even under spin flip and reflection, on 6457 Walsh
  functions. The reflection-odd sector, on 6358 functions, enters only the noise kernel.
- **Finite width.** The two empirical kernels are projected onto the 12815 even Walsh functions kept. Lanczos for K B then
  runs for all couplings at once, in the inner product Re <r, B r'>.

## Resources

Run times were measured on 12 cores. Memory figures are estimates from array sizes and were not measured.

- **`infinite_width.py`.** About 1.5 minutes per coupling, half an hour for all 19, using about 3 GB of memory.
- **`finite_width.py build`.**
  - Time: 2 to 14 minutes per kernel, with wider networks slower; six kernels in total.
  - Disk: 8.6 GB per kernel on disk (52 GB in total), written through a memory map.
- **`finite_width.py run`.** About 15 minutes per width for all couplings, with a peak of about 10 GB of memory while the
  kernels are projected onto the Walsh functions.
- **`collect.py`.** 20 seconds on one core.

On 8 spins every step takes about a second (`--N 8`, a small `--C` and `--steps`), which is useful as a test.

Lanczos without reorthogonalisation is reproducible only to rounding. Once the Krylov space is exhausted, the late
coefficients differ between machines and thread counts. `collect.py` cuts every curve where E from 70 % of the coefficients
differs from E from all of them by more than 1 %. Before that point the curves are reproducible.
