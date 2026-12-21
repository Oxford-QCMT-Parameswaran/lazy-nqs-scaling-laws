# ANNNI chain (Figs. 9, 10 and 14)

The ANNNI chain of Eq. (H1), H = -Σ X_i - J Σ Z_i Z_{i+1} + (J/2) Σ Z_i Z_{i+2} on an open chain (Appendix H): paramagnetic at
every finite J, critical as J → ∞.  The network is the three-layer cosine CNN with the power-law filter
T_rr' ∝ 1/(1 + |r - r'|²); its infinite-width NTK is called `h3_poly1_cos` in the code (`lazynqs.kernel.KernelSpec`).

| figure | data | produced by |
| --- | --- | --- |
| 9, 14 | infinite-width NTK, N = 16, all modes | `infinite_width_dense.py` |
| 9, 14 | frozen empirical NTK, C = 64 and 128, at initialisation | `lazynqs.run.frozen_kernel` (GPU) |
| 9, 14 | NTK-parametrised C = 128 network trained by gradient descent and by MinSR | `lazynqs.run.train_network` (GPU) |
| 10 | infinite-width NTK at J = 64 and J = ∞, N = 12 ... 32 | `lanczos_flows.py` |

All commands run from the repository root with the package installed (`pip install -e .`) and write to `runs/annni/`;
`collect.py` then gathers what the figures need into `data/annni/` (a few MB, described in its docstring).

## 1. Infinite-width NTK at N = 16 (Figs. 9, 14)

All 16 512 modes of the linearised flow in the sector symmetric under the site reflection and the global spin flip
(`lazynqs.dense`):

```bash
python compute/annni/infinite_width_dense.py --N 16 --J 0.5,1,2,4,8,16,32,64
```

About 15 GB of memory; 3 to 40 minutes per coupling on a multi-core CPU (dense eigenproblems of size 16 512).

## 2. Frozen empirical NTK (Figs. 9, 14)

The empirical NTK of the C = 64 and C = 128 networks at initialisation (seed 0), and 24 000 Lanczos steps of its flow:

```bash
for C in 64 128; do
  python -m lazynqs.run.frozen_kernel --model annni --N 16 --par 0.5,1,2,4,8,16,32,64 --kern h3_poly1_cos --C $C --seed 0 \
      --steps 24000 --block 256 --slabs 16 --kernel-dtype float64 --data runs/annni/networks
done
```

The kernel matrix (65 536² entries in float64, 34 GB) is held on the GPU in 16 slabs.  The J = 2 kernels of the paper were
computed on a CPU node instead (16 cores, 80 GB of memory) with `--block 128` (the row block of the kernel assembly).

## 3. Trained networks (Figs. 9, 14)

The NTK-parametrised network (γ0 = 1/√(N C) = 0.02209708691207961) with C = 128 channels, from the same initialisation
(seed 0) as the frozen kernel, in float32.  `--om-max` is the largest rate ω_max of the infinite-width kernel at that coupling
(`om_max` in the output of step 1), the unit of time τ:

| J | 0.5 | 1 | 2 | 4 | 8 | 16 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `--om-max` | 0.013323952447085109 | 0.013494927303425828 | 0.014832291414702449 | 0.01812464456610008 | 0.02252299437465635 | 0.024355338457277026 | 0.0248513407602777 |
| gradient descent: τ ω_max at the end of the run | 1.58e7 | 1.58e7 | 1.41e7 | 1.41e7 | 7.08e6 | 3.98e6 | 2.24e6 |
| MinSR: `--tau-max` | 1e4 | 1e4 | 1e4 | 1e4 | 1e4 | 2e4 | 1e4 |

Gradient descent with exact gradients over all 2^16 configurations, integrated as a gradient flow with Runge-Kutta-Chebyshev
steps (the plain-step count of the figures follows from the measured stiffness):

```bash
python -m lazynqs.run.train_network --model annni --N 16 --par $J --om-max $OM --kern h3_poly1_cos --C 128 --seed 0 \
    --gamma0 0.02209708691207961 --ns 0 --integrator rkc --rkc-frac 0.12 --rkc-damping 10 --compute f32 --chunk 2048 \
    --tau-max $TAU --data runs/annni/networks
```

with `$TAU` the end of the paper's run in the table (the late-time exponents of Fig. 9(d) are fitted up to the end of the
data).  MinSR with a batch of B = 256 samples per step, diagonal shift λ = 1e-4 and learning rate 0.01:

```bash
python -m lazynqs.run.train_network --model annni --N 16 --par $J --om-max $OM --kern h3_poly1_cos --C 128 --seed 0 \
    --gamma0 0.02209708691207961 --optimizer minsr --ns 256 --minsr-lambda 1e-4 --eta 0.01 --eta-max 0.01 --rise 1e9 \
    --integrator euler --tau-min 0.01 --tau-max $TAU --compute f32 --chunk 8192 --data runs/annni/networks
```

Each run fits on a 24 GB GPU.  The paper's runs shared consumer GPUs with other runs and took 30 to 75 hours (gradient
descent) and 95 to 160 hours (MinSR, 10^6 steps) each, with checkpoints (`--ckpt-every`, `--resume`).

## 4. Infinite-width NTK on long chains (Fig. 10)

Lanczos recursion of the infinite-width flow (`lanczos_flows.py`, see its docstring): at J = 64 in the full space of 2^N
configurations, at J = ∞ on the manifold of domain walls of Appendix H (dense kernel restricted to it; for N ≥ 28 in the orbits of
the site reflection, for N = 32 with that kernel in float32).  `--kmax` is the number of Lanczos coefficients of the paper's runs
(each run stops there or earlier, at a convergence check):

```bash
python compute/annni/lanczos_flows.py --J 64 --N 12,14 --kmax 1500
python compute/annni/lanczos_flows.py --J 64 --N 16,18,20,22,24,26 --kmax 2000
python compute/annni/lanczos_flows.py --J 64 --N 28,30 --kmax 3000
python compute/annni/lanczos_flows.py --J inf --N 12,14 --kmax 1000
python compute/annni/lanczos_flows.py --J inf --N 16,18 --kmax 1500
python compute/annni/lanczos_flows.py --J inf --N 20,22,24,26 --kmax 2000
python compute/annni/lanczos_flows.py --J inf --N 28,30 --kmax 2000 --reflect
python compute/annni/lanczos_flows.py --J inf --N 32 --kmax 2000 --reflect --float32
```

Resources of the paper's runs (multi-core CPU, `--threads 8` to 16):

| | N ≤ 20 | 22 | 24 | 26 | 28 | 30 | 32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| J = 64: time | ≤ 2 min | 10 min | 32 min | 75 min | 2.9 h | 9.3 h | |
| J = 64: memory (≈ 16 vectors of 2^N doubles) | ≤ 0.2 GB | 0.6 GB | 2.2 GB | 9 GB | 35 GB | 140 GB | |
| J = ∞: time | ≤ 4 s | 21 s | 1.4 min | 11 min | 12 min | 1.7 h | 6.3 h |
| J = ∞: memory (dense kernel + kernel table) | < 0.1 GB | 0.1 GB | 0.5 GB | 3.5 GB | 6 GB | 41 GB | 120 GB |

## 5. Data and figures

```bash
python compute/annni/collect.py        # about 2 minutes (Gauss quadratures of the frozen-kernel coefficients)
python figures/fig09_annni.py
python figures/fig10_annni_critical.py
python figures/fig14_annni_fits.py
```
