"""Frozen-kernel learning curve of a finite-width LCN: its empirical NTK at initialisation held fixed, linearised dynamics in the
VMC metric, started from f = 0 (Figs. 1, 3, 4, 11, 13: the "C = ... NTK" curves).

The dense empirical NTK K of the freshly initialised network (lazynqs.network.empirical_ntk, float64) is built on the whole basis.
It does not depend on the Hamiltonian: one build serves all couplings.  The linearised frozen flow  de/dtau = -2 K B e,
B = D (H - E0) D, D = diag psi*, started from e0 = -log psi*, is then solved as for the infinite-width kernel (lazynqs.frozen):
K B is self-adjoint in the B inner product, and Lanczos started from e0 gives the tridiagonal coefficients (alpha, beta) whose
Ritz values and weights are a Gauss quadrature of the spectral measure of the target,

    E_lin(tau) = sum_j W_j exp(-4 theta_j tau) / N.

The recursions of all couplings run together: one product of K with a block of vectors (one column per coupling) per step.
A finite-width kernel is not invariant under the lattice symmetries, so the whole basis is kept.

For 2^16 configurations K takes 34 GB, so the work is done in two stages in separate processes: `build` assembles K into a file in
--scratch (its device memory is released when the process ends); `lanczos` loads K onto the clean device in row slabs and runs the
recursion.  The default `--stage all` runs the first as a subprocess and then the second, and removes the scratch file.  The
scratch folder should be fast and node-local.  --kernel-dtype float32 holds K on the device in single precision (17 GB) while every
product is still done in double precision (each rate changes by at most a relative 2e-4 for the kernels here).

--group k builds the NTK of the grouped sparse network (lazynqs.network.GroupedLCN: C-to-C maps in groups of k channels, Sec. IV C),
gathered --channels channels at a time; run names carry C<C>k<k>.  With --ckpt-dir the build of a grouped network is resumable
(K and the number of finished assembly units are saved together every --ckpt-every seconds), for preemptible machines.

Output  <out>/<problem>/<kern>_C<C>[k<k>]_seed<seed>_ntk0.npz  (al, be: Lanczos coefficients; q0 = <e0, B e0>) and .json (omega_max
of this kernel, distance from the infinite-width kernel).  The same --seed as train_network gives the kernel that run starts from.

    python -m lazynqs.run.frozen_kernel --model tfimpin --N 16 --par 0.5,1,2 --kern h3_exp0.6_cos_sb0.5 --C 128 --steps 24000
    python -m lazynqs.run.frozen_kernel --model tfimpin --N 16 --par 0.5 --kern h3_exp0.6_cos_sb0.5 --C 2048 --group 32 --channels 512
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from lazynqs import frozen, models
from lazynqs.kernel import KernelSpec, kappa_table
from lazynqs.network import LCN, GroupedLCN, empirical_ntk, grouped_empirical_ntk
from lazynqs.run._common import default_folder, log


def size(a):
    """Width part of the run names: C<C>, or C<C>k<k> for the grouped network."""
    return f'C{a.C}k{a.group}' if getattr(a, 'group', 0) else f'C{a.C}'


def kernel_file(a):
    return Path(a.scratch) / f'ntk_{a.model}_N{a.N}_{a.kern}_{size(a)}_seed{a.seed}.npy'


def build_checkpoint(a):
    """The build checkpoint file of --ckpt-dir (None without it): K and the number of finished assembly units."""
    if not getattr(a, 'ckpt_dir', ''):
        return None
    d = Path(a.ckpt_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d / (kernel_file(a).stem + '_build.npz')


def distance_from_infinite_width(K, states, kappa, block=1024):
    """Relative Frobenius distance and trace ratio between K and the infinite-width kernel kappa[x ^ y]."""
    diff2 = norm2 = 0.
    for i in range(0, len(K), block):
        Kinf = kappa[states[i:i + block, None] ^ states[None, :]]
        diff2 += float(np.sum((K[i:i + block] - Kinf)**2))
        norm2 += float(np.sum(Kinf**2))
    return np.sqrt(diff2 / norm2), float(np.trace(K) / (len(K) * kappa[0]))


def build(a):
    """Stage 1: assemble the empirical NTK in the scratch file, with its distance from the infinite-width kernel beside it."""
    os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_gpu_autotune_level=0').strip()   # as in run(): no operand copies
    import jax
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_threefry_partitionable', True)            # the same random networks on every JAX version
    t0 = time.time()
    spec = KernelSpec.parse(a.kern)
    states = models.basis(a.model, a.N)
    group, channels = getattr(a, 'group', 0), getattr(a, 'channels', 0)
    net = GroupedLCN(a.N, a.C, spec, group) if group else LCN(a.N, a.C, spec)
    log(f'{spec.name} {size(a)} seed {a.seed}: {len(states)} configurations, {net.n_params()} parameters')
    f = kernel_file(a)
    f.parent.mkdir(parents=True, exist_ok=True)
    S = models.spins(states, a.N).astype(np.int8)
    P = net.init(jax.random.PRNGKey(a.seed))
    info = dict(n_params=net.n_params())
    ck = build_checkpoint(a)
    if group and ck is not None:
        # resumable build: K is summed in memory over the units (layer, channel chunk) of grouped_empirical_ntk, and K together with
        # the number of finished units is saved every --ckpt-every seconds into one file (written aside, then renamed).  A restarted
        # build continues after the last unit saved; the sum is the same as an uninterrupted build (same order of the units).
        total = (spec.depth + 1) * (a.C // (channels or a.C))
        start = 0
        if ck.exists():
            z = np.load(ck)
            K, start = z['K'], int(z['units'])
            log(f'build resumed from {ck}: {start} of {total} units already in K [{time.time() - t0:.0f}s]')
        else:
            K = np.zeros((len(states), len(states)))
        last = [time.time()]
        abort_after = int(os.environ.get('FROZEN_KERNEL_TEST_ABORT_AFTER', '0'))   # (test hook: stop after that unit's checkpoint)

        def on_unit(u, K):
            if time.time() - last[0] >= a.ckpt_every or u == total or (abort_after and u >= abort_after):
                tmp = ck.with_name(ck.name[:-len('.npz')] + '.tmp.npz')
                np.savez(tmp, K=K, units=np.int64(u))
                os.replace(tmp, ck)
                last[0] = time.time()
                log(f'  build checkpoint: {u}/{total} units [{time.time() - t0:.0f}s]')
                if abort_after and u >= abort_after:
                    raise SystemExit(f'test abort after unit {u}')
        grouped_empirical_ntk(net, P, S, block=a.block, channels=channels or None, log=log, out=K, start_unit=start, on_unit=on_unit)
        Kf = np.lib.format.open_memmap(f, mode='w+', dtype=np.float64, shape=K.shape)
        Kf[:] = K
        Kf.flush()
        del Kf
    else:
        K = np.lib.format.open_memmap(f, mode='w+', dtype=np.float64, shape=(len(states), len(states)))
        if group:
            grouped_empirical_ntk(net, P, S, block=a.block, channels=channels or None, log=log, out=K)
        else:
            empirical_ntk(net, P, S, block=a.block, log=log, out=K)
    log(f'empirical NTK built [{time.time() - t0:.0f}s], max asymmetry {np.max(np.abs(K[:2048, :2048] - K[:2048, :2048].T)):.1e} (first 2048 rows)')
    rel, trace_ratio = distance_from_infinite_width(K, states, kappa_table(a.N, spec))
    log(f'relative Frobenius distance from the infinite-width kernel {rel:.4f}, trace ratio {trace_ratio:.4f}')
    if hasattr(K, 'flush'):
        K.flush()
    f.with_suffix('.json').write_text(json.dumps(dict(frobenius_distance_inf=rel, trace_ratio_inf=trace_ratio, **info)))
    log(f'kernel written to {f} [{time.time() - t0:.0f}s]')


def run(a):
    """Stage 2 (after stage 1 in a subprocess if --stage all): Lanczos for all couplings with K on the device."""
    # the XLA autotuner copies the operands of the kernels it tunes, and a second copy of a slab does not fit beside K
    os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_gpu_autotune_level=0').strip()
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_threefry_partitionable', True)
    t0 = time.time()
    spec = KernelSpec.parse(a.kern)
    N = a.N
    f = kernel_file(a)
    pars = [float(x) for x in a.par.split(',')]
    try:
        if a.stage == 'all':
            src = str(Path(__file__).resolve().parents[2])           # the build runs on the same copy of lazynqs
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (src, os.environ.get('PYTHONPATH', '')) if x))
            subprocess.run([sys.executable, '-u', '-m', 'lazynqs.run.frozen_kernel', '--stage', 'build', '--model', a.model, '--N', str(N),
                            '--par', a.par, '--kern', a.kern, '--C', str(a.C), '--seed', str(a.seed), '--block', str(a.block),
                            '--scratch', str(a.scratch), '--group', str(getattr(a, 'group', 0)), '--channels', str(getattr(a, 'channels', 0)),
                            '--ckpt-dir', getattr(a, 'ckpt_dir', ''), '--ckpt-every', str(getattr(a, 'ckpt_every', 900.))], check=True, env=env)
        built = json.loads(f.with_suffix('.json').read_text())
        K = np.load(f, mmap_mode='r')
        n = len(K)
        slab = -(-n // a.slabs)
        slabs = [jnp.asarray(K[i:i + slab], dtype=a.kernel_dtype) for i in range(0, n, slab)]
        del K
    finally:
        if not a.keep_kernel:
            for g in (f, f.with_suffix('.json')):
                g.unlink(missing_ok=True)
    name = f'{spec.name}_{size(a)}_seed{a.seed}_ntk0'
    log(f'{name}: kernel on the device in {len(slabs)} slabs [{time.time() - t0:.0f}s]')
    pr = frozen.load_problems(a.model, N, pars)
    # K B Q, slab by slab: each product is awaited, so that only one double-precision copy of a slab exists at a time
    slab_product = jax.jit(lambda s, V: s.astype(jnp.float64) @ V)
    kmul = lambda V: jnp.concatenate([slab_product(s, V).block_until_ready() for s in slabs])
    alpha, beta, q0, om_max = frozen.lanczos(kmul, pr, a.steps, log)
    data = Path(a.data) if getattr(a, 'data', '') else default_folder(a.model, 'frozen_kernels')
    for c, par in enumerate(pars):
        problem = models.problem_tag(a.model, N, par)
        (data / problem).mkdir(parents=True, exist_ok=True)
        np.savez(data / problem / f'{name}.npz', al=alpha[:, c], be=beta[:, c], q0=q0[c])
        meta = dict(vars(a), name=name, problem=problem, par=par, E0=float(pr['E0'][c]), q0=float(q0[c]), E_lin0=float(q0[c]) / N,
                    om_max=om_max[c], n=n, **built, ground=pr['ground'][c])
        (data / problem / f'{name}.json').write_text(json.dumps(meta, indent=1))
        log(f'{problem} {name}: omega_max {om_max[c]:.10f}, q0 {q0[c]:.10f}')
    ck = build_checkpoint(a)
    if ck is not None:                                                # the results are written: the build checkpoint is no longer needed
        ck.unlink(missing_ok=True)
    log(f'DONE {name} [{time.time() - t0:.0f}s]')


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='tfim', choices=models.MODELS)
    ap.add_argument('--N', type=int, default=16)
    ap.add_argument('--par', required=True, help='comma-separated couplings J')
    ap.add_argument('--kern', default='h4_poly3_relu', help='architecture, named as its infinite-width kernel (lazynqs.kernel)')
    ap.add_argument('--C', type=int, default=256, help='channels per site')
    ap.add_argument('--group', type=int, default=0, help='k > 0: the grouped sparse network (GroupedLCN), C-to-C maps in groups of k channels')
    ap.add_argument('--channels', type=int, default=0, help='grouped network: channels gathered at a time in the NTK assembly (0: all)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=12000, help='Lanczos steps')
    ap.add_argument('--block', type=int, default=256, help='row block of the NTK assembly')
    ap.add_argument('--slabs', type=int, default=16, help='number of row slabs holding K on the device')
    ap.add_argument('--kernel-dtype', default='float64', choices=('float64', 'float32'), help='precision in which K is held on the device')
    ap.add_argument('--stage', default='all', choices=('all', 'build', 'lanczos'))
    ap.add_argument('--scratch', default=os.environ.get('SCRATCH') or os.environ.get('TMPDIR') or '/tmp', help='folder for the kernel file between the stages')
    ap.add_argument('--keep-kernel', action='store_true', help='do not delete the kernel file after it is loaded')
    ap.add_argument('--data', default='', help='output folder (default: runs/<model group>/frozen_kernels)')
    ap.add_argument('--ckpt-dir', default='', help='grouped network: resumable build, K and the number of finished units saved together '
                    'in this folder (persistent storage); removed when the run is done')
    ap.add_argument('--ckpt-every', type=float, default=900., help='seconds between build checkpoints (--ckpt-dir)')
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    (build if a.stage == 'build' else run)(a)


if __name__ == '__main__':
    main()
