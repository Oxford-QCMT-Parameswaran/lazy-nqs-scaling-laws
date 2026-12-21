# Processed results

These are the results the figure scripts draw from (about 10 MB in total). They were made from the raw outputs of the
commands in `compute/<model>/README.md` by `python compute/<model>/collect.py`, whose docstring describes every file and
array in detail. All files are NumPy `.npz` archives (no pickles: `np.load(file)` suffices) or JSON; numbers are float64.

Conventions throughout: energies are the energy error per site $(E - E_0)/N$; times are $t = \tau\,\omega_{\max}$, with
$\omega_{\max}$ the largest rate of the infinite-width kernel (in the VMC metric) of the same problem; $N = 16$ unless stated.

## `tfim_chain/` — pinned transverse-field Ising chain, Eq. (30) (Figs. 1, 3, 4, 5, 6, 11, 13)

| File | Contents |
| --- | --- |
| `infinite_width.npz` | infinite-width NTK flows for N = 12 … 28 and all couplings (Lanczos, converged range only) |
| `dense_spectrum_N16_J0.5.npz` | all $2^{16}$ rates of the infinite-width kernel at J = 0.5 and the target's weight on each (Fig. 3(a)) |
| `frozen_kernels.npz` | frozen finite-width NTKs at initialisation: widths C = 32 … 8192, their curves, own $\omega_{\max}$ and parameter counts |
| `noise_kernels.npz` | noise kernel $N_k(t)$ of the finite-batch theory, per coupling (Fig. 11) |
| `trained_networks.npz` | training histories of the C = 128 network: gradient descent and MinSR (batch B, regulator λ) |
| `imaginary_time_N16_J0.5.npz` | exact imaginary-time evolution from the uniform state (Fig. 5) |

## `all_to_all/` — all-to-all Ising model, Eq. (25) (Fig. 2)

| File | Contents |
| --- | --- |
| `infinite_width_exp_J0.5.json` | modes and weights of the linearised flow of the inner-product kernel $\Upsilon(u) = e^u$ at J = 0.5, for N = 64 … 65536 |

## `sign_problem/` — Ising chain with a sign problem, Eq. (G6) (Figs. 8, 12)

| File | Contents |
| --- | --- |
| `infinite_width_N16.npz` | modes of the infinite-width flow per coupling, with the target weights on the perturbative and on the principal branch of $\log\psi_0$, and the batch-noise weights |
| `finite_width_N16.npz` | frozen finite-width NTKs (C = 32, 128, 512): energy error per coupling |

## `annni/` — ANNNI chain, Eq. (H1) (Figs. 9, 10, 14)

| File | Contents |
| --- | --- |
| `infinite_width_N16.npz` | all modes of the infinite-width flow and their weights, J = 0.5 … 64 |
| `frozen_ntk_N16.npz` | frozen finite-width NTKs (C = 64, 128) at initialisation |
| `trained_N16/J<J>_grad_desc.npz` | the C = 128 network trained by gradient descent |
| `trained_N16/J<J>_minsr_B256.npz` | the same network trained by MinSR (B = 256, λ = 10⁻⁴) |
| `infinite_width_sizes.npz` | infinite-width flows at J = 64 (N = 12 … 30) and at the critical point J = ∞ (N = 12 … 32) (Fig. 10) |
