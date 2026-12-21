# Pinned transverse-field Ising chain (Figs. 1, 3, 4, 5, 6, 11, 13)

The Ising chain of Eq. (30), with its left end pinned by a fixed up spin next to site 0 (model `tfimpin` in `lazynqs.models`).
The network is the spatially local network of Sec. III D: three hidden layers, cosine activation, exponential filter with
s = 0.6, and a bias of variance 0.5 in every layer. Its infinite-width kernel is named `h3_exp0.6_cos_sb0.5`.
Unless stated otherwise the chain has N = 16 sites.
Times are t = τ ω_max, where ω_max is the largest rate of the infinite-width kernel in the VMC metric.

All commands below are run from the repository root with the package importable (`pip install -e .`, or
`PYTHONPATH=src`). Raw output goes to `runs/tfim_chain/<kind>/<problem>/`, with problem names
`tfimpin_N<N>op_J<J>`. `collect.py` turns the raw runs into the compact files in `data/tfim_chain/`, which are shipped
with the repository; the figure scripts read only those.

To redraw the figures from the shipped data, skip to [Figures](#figures).

## 1. Infinite-width kernel: Lanczos flows (`infinite_lanczos`)

These are the infinite-width curves E(t) and ω_max for every figure, and the sizes N = 12 … 28 of Fig. 6.
The flow is solved matrix-free on all 2^N configurations (numba, CPU).

```bash
J19="0.3 0.4 0.5 0.6 0.7 0.8 0.85 0.9 0.95 1 1.05 1.1 1.15 1.2 1.3 1.5 2 3 4"
J16="0.6 0.7 0.8 0.85 0.9 0.95 1 1.05 1.1 1.15 1.2 1.3 1.5 2 3 4"
run() { python -m lazynqs.run.infinite_lanczos --kern h3_exp0.6_cos_sb0.5 "$@"; }

run --N 16 --J $J19 1.25 1.4 1.75                     # 12000 Lanczos steps, t up to 1e10 (defaults)
for N in 12 14 18 20; do run --N $N --J $J19; done
for N in 22 24 26; do run --N $N --J $J16; done
run --N 22 --J 0.3 0.4 0.5 --kmax 4000 --tmax 1e7
run --N 24 --J 0.3 0.4 0.5 --kmax 4000 --tmax 1e7
run --N 26 --J 0.3 0.4 0.5 --kmax 3000 --tmax 1e7
run --N 28 --J $J16
```

At J ≤ 0.5 the curves have decayed by t ~ 10^6, so fewer Lanczos steps suffice there for the largest sizes.

**Cost per coupling with 8 threads.**

| N | time | memory |
|---|---|---|
| ≤ 16 | ~20 s | — |
| 20 | ~1.5 min | — |
| 24 | ~20 min | ~2 GB |
| 26 | ~2 h | ~9 GB |
| 28 | ~40 h | ~34 GB |

## 2. Infinite-width kernel: all modes (`infinite_dense`)

These are the target spectrum P(ω) and the mode count of Fig. 3(a), at N = 16 and J = 0.5. The command builds dense
2^16 × 2^16 matrices: about 250 GB of memory and a few hours (set the BLAS threads with `OMP_NUM_THREADS`).

```bash
python -m lazynqs.run.infinite_dense --model tfimpin --N 16 --J 0.5 --kern h3_exp0.6_cos_sb0.5
```

## 3. Finite-width frozen kernels (`frozen_kernel`)

These are the empirical NTK of the C-channel network at initialisation, held fixed (Figs. 1(b), 3, 4, 11, 13).
The settings are seed 0, 24000 Lanczos steps and the kernel held in float64. One build of the kernel serves all
couplings in `--par`.

```bash
JD=0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95,1,1.05,1.1,1.15,1.2,1.3,1.5,2,3,4
JNET=0.5,0.6,0.7,0.8,0.85,0.9,1,1.1,1.2,1.3,1.5,2,3,4
fk() { python -m lazynqs.run.frozen_kernel --model tfimpin --N 16 --kern h3_exp0.6_cos_sb0.5 --seed 0 --steps 24000 \
         --kernel-dtype float64 --scratch /path/to/fast/local/disk "$@"; }

fk --par $JD   --C 32  --block 128                                   # dense layers, C = 32
fk --par $JNET --C 128 --block 128                                   # dense layers, C = 128
fk --par 0.5     --C 128  --group 32 --channels 128 --block 128      # channels in groups of k = 32 (Sec. IV C)
fk --par 0.5,0.9 --C 512  --group 32 --channels 512 --block 128
fk --par 0.5,0.9 --C 2048 --group 32 --channels 512 --block 256
fk --par 0.5     --C 8192 --group 32 --channels 512 --block 256 --ckpt-dir /path/to/persistent/folder
```

Each run writes its kernel to a 34 GB float64 file in `--scratch`, which should be a fast node-local disk, and
deletes it at the end. The process needs about 60 GB of host memory while the file is written. The Lanczos stage then
holds the kernel in memory: 34 GB on a GPU, or in RAM on a CPU.

| network | GPU (≥ 48 GB, e.g. H100/H200) | CPU |
|---|---|---|
| C = 32, 128 | build ~10 min; Lanczos a few hours | about a day on 16 cores, 80 GB |
| C = 512 | build ~30 min | ~15 h on 16 cores |
| C = 2048 | build ~1 h | build ~1 day on 32 cores |
| C = 8192 | ~1.5 h in total | ~3 days on 32 cores |

`--ckpt-dir` makes the build of a grouped network resumable after an interruption.

## 4. Trained networks (`train_network`)

These are the C = 128 network with dense layers in the NTK parametrisation, γ0 = 1/√(NC) = 0.02209708691207961, and
seed 0 (Figs. 1(a), 4, 5, 13). They are trained on the exact energy: all 2^16 amplitudes are evaluated in every step.
`--om-max` is ω_max of the infinite-width kernel from step 1 (the `om_max` of its json file). It sets the time unit of
gradient descent.

```bash
om() { case $1 in 0.5) echo 0.0280114453364;; 0.6) echo 0.0285983791285;; 0.7) echo 0.0294804510699;; 0.8) echo 0.0307990050832;;
  0.85) echo 0.0316674231405;; 0.9) echo 0.032691613355;; 1) echo 0.0348615520649;; 1.1) echo 0.0358806568257;;
  1.2) echo 0.0354096395142;; 1.3) echo 0.0342378048775;; 1.5) echo 0.0314056784063;; 2) echo 0.025147941631;;
  3) echo 0.0174922776281;; 4) echo 0.0133060080009;; esac; }
tn() { python -m lazynqs.run.train_network --model tfimpin --N 16 --kern h3_exp0.6_cos_sb0.5 --C 128 --seed 0 \
         --gamma0 0.02209708691207961 --params-per-decade 1 --ckpt-every 1800 --resume --par $1 --om-max $(om $1) "${@:2}"; }
```

**Gradient descent ("Grad. desc.").** This is the exact gradient flow, integrated with Runge–Kutta–Chebyshev steps. It is
run in float32 and, for J ≥ 1, continued in float64 from τ = 10^6 (10^5 at J = 4), where float32 rounding would
otherwise limit the energy. `--tau-max` reproduces where each run of the paper ends:

```bash
GD="--ns 0 --integrator rkc --rkc-frac 0.12 --rkc-damping 10 --chunk 4096"
for x in 0.5:1e8 0.6:1e8 0.7:8.93e7 0.8:1e8 0.85:7.96e7 0.9:4.48e7; do
  tn ${x%%:*} $GD --compute f32 --tau-max ${x#*:}
done
for x in 1:1e6:5.63e7 1.1:1e6:8.93e6 1.2:1e6:7.09e6 1.3:1e6:7.96e6 1.5:1e6:5.63e6 2:1e6:5.63e7 3:1e6:3.99e6 4:1e5:3.56e6; do
  IFS=: read -r J T32 T64 <<< "$x"
  tn $J $GD --compute f32 --tau-max $T32                # float32 part
  tn $J $GD --compute f64 --tau-max $T64                # float64 continuation (same run: --resume)
done
```

Running in float64 throughout (`--compute f64`) is the simpler equivalent and costs more.
Each coupling takes 1–3 × 10^5 gradient evaluations: about 0.1 s each on an H200 (float32 or float64) and about 0.25 s
in float32 on an RTX 4090. That is between a few hours and a day per coupling on a dedicated GPU, using a few GB of GPU
memory. Float64 needs a data-centre GPU: a consumer card takes several seconds per gradient in float64.

**MinSR.** This is Sec. V A and App. D: B exact samples from |ψ|² per step, step 0.01 in imaginary time, diagonal shift λ.
One step is one unit of the x axis of Figs. 4 and 5.

```bash
MSR="--optimizer minsr --eta 0.01 --eta-max 0.01 --rise 1e9 --integrator euler --tau-min 0.01 --chunk 8192 --compute f32"
for J in 0.5 0.6 0.7 0.8 0.85 0.9 1.1 1.2 1.3 1.5 2 3 4; do tn $J $MSR --ns 256 --minsr-lambda 1e-4 --tau-max 1e4; done
tn 1 $MSR --ns 256 --minsr-lambda 1e-4 --tau-max 1.42e4
for J in 0.5 0.7 0.85 1 1.1 1.2 1.3 1.5 2; do tn $J $MSR --ns 1024 --minsr-lambda 1e-4 --tau-max 1e4; done
# Fig. 5 (J = 0.5): the remaining batch sizes B and shifts lambda
tn 0.5 $MSR --ns 256  --minsr-lambda 1e-6 --tau-max 1.13e4           # also Fig. 1(a)
tn 0.5 $MSR --ns 256  --minsr-lambda 1e-5 --tau-max 1e3
for lam in 1e-5 1e-6; do tn 0.5 $MSR --ns 1024 --minsr-lambda $lam --tau-max 1e3; done
for lam in 1e-4 1e-5 1e-6; do tn 0.5 $MSR --ns 4096 --minsr-lambda $lam --tau-max 1e3; done
```

A run to τ = 10^4 is 10^6 steps. One step takes 0.1–0.2 s at B = 256 and 1024 on a single consumer GPU, so a run takes
1–2 days. B = 256 uses about 1 GB of GPU memory and B = 1024 a few GB. B = 4096 needs about 20 GB of GPU memory and
takes about 0.1 s per step on an H200: 3 h for 10^5 steps.

Runs that are interrupted continue from their checkpoint when the same command is given again (`--resume`).

## 5. Noise kernel of finite-batch SGD (`noise_kernel`)

This is the noise kernel N_k(t) of the finite-batch theory (Sec. IV A), for the batch exponents of Figs. 3(d) and 11.
Settings: N = 16, the fastest 800-step Lanczos modes treated exactly, t up to 10^8.

```bash
nk() { python -m lazynqs.run.noise_kernel --model tfimpin --N 16 --kern h3_exp0.6_cos_sb0.5 --deflate 800 --tmax 1e8 --par "$@"; }
for J in 0.3 0.4 0.5 0.6 0.7 0.8 0.85 0.9 0.95; do nk $J --steps 1000 --vectors 8; done
nk 1 --steps 500 --vectors 8
for J in 1.05 1.1 1.15 1.2 1.3 1.5 2 3 4; do nk $J --steps 500 --vectors 16 --probable 24; done
```

Each coupling runs on one or two cores. It needs up to about 8 GB of memory at J ≤ 1 and about 15 GB at J ≥ 1.05, and
takes well under an hour. At N = 12 the same settings take 20 s and 0.5 GB.

The SGD runs that test this theory directly are not drawn in the figures. They are made with
`python -m lazynqs.run.batch_sgd --model tfimpin --N 16 --kern h3_exp0.6_cos_sb0.5 --eta 0.3 --rho 0,100,300,1000,3000,10000 --R 8 --par <J>`
(J = 0.5, 0.7, 0.85, 1, 1.2, 1.5, 2, 3, 4; about 1.5 h per coupling on one core).

## 6. Exact imaginary-time evolution (Fig. 5)

```bash
python compute/tfim_chain/imaginary_time.py          # a few seconds
```

## Collect

```bash
python compute/tfim_chain/collect.py
```

This reads `runs/tfim_chain/` and writes `data/tfim_chain/` (the file contents are described in the docstring of
`collect.py`).

## Figures

```bash
for f in fig01_headline fig03_ising_chain_ntk fig04_trained_networks fig05_minsr_imaginary_time fig06_finite_size \
         fig11_ising_chain_fits fig13_trained_network_fits; do python figures/$f.py; done
```

Each writes `figures/output/<name>.pdf` in a few seconds to a few minutes.
