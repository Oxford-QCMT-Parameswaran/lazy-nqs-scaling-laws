"""Dense linearised frozen flow of an infinite-width LCN NTK in the symmetric sector (chains up to N ~ 18).

The configurations are grouped into orbits of the symmetry group (site reflection, translations on a closed chain, global
spin flip) with sizes w_o.  For functions that are constant on orbits,

    K_red[a, b] = sum_{y in orbit b} kappa[rep_a XOR y],        H_red[a, b] = sum_{y in orbit b} H[rep_a, y],

and K_s = W^1/2 K_red W^-1/2, H_s = W^1/2 H_red W^-1/2 (W = diag w) are symmetric.  With psi the ground-state amplitude
per configuration, the VMC metric in the sector is B_s = diag(psi) (H_s - E0) diag(psi), and the flow of
u = B_s^1/2 W^1/2 (f - log psi*) is du/dtau = -2 M u with M = B_s^1/2 K_s B_s^1/2.  Its modes omega_i and the weights
c_i^2 = (q_i . u0)^2 of the start give  E_lin(t) = sum_i c_i^2 exp(-4 (omega_i / omega_max) t) / N.

Output per (problem, kernel): <out>/<problem>/<kernel>.json (summary) and .npz (oo = omega / omega_max, c2, El, tl).
"""
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from . import models, spectral
from .kernel import KernelSpec, kappa_table

# activation, weight variance, bias variance of the design scan
SCAN_ACTIVATIONS = (('relu', 1., 0.), ('gelu', 1., 0.), ('gelu', 4., 0.), ('cos', 1., 0.), ('relu', 1., .5), ('erf', 1., .5))


def design_grid(kind='full'):
    """Kernel designs of the scan: depths x activations x (two filter forms x scales + the flat filter); 'small' is the first pass.
    Ordered so that depths 2 and 4 at scales 1 and 3 come first."""
    scales = (0.5, 1., 1.5, 3., 6.) if kind == 'full' else (1., 3.)
    depths = (1, 2, 3, 4) if kind == 'full' else (2, 4)
    out = []
    for depth in depths:
        for act, sw2, sb2 in SCAN_ACTIVATIONS:
            for form in ('poly', 'exp'):
                for s in scales:
                    out.append(KernelSpec(depth, form, s, act, sw2, sb2))
            out.append(KernelSpec(depth, 'flat', 0., act, sw2, sb2))
    return sorted(out, key=lambda v: (v.depth not in (2, 4), v.s not in (1., 3., 0.)))


def reduced_kernel(kappa, orbit_data):
    """K_red[a, b] = sum_{y in orbit b} kappa[rep_a XOR y]."""
    states, reps, orbit_id, _ = orbit_data
    try:
        from .walsh import reduce_kernel
    except ImportError:      # no numba: the same sums in the same order, in numpy
        return np.array([np.bincount(orbit_id, weights=kappa[r ^ states], minlength=len(reps)) for r in reps])
    return reduce_kernel(kappa, reps, states, orbit_id, len(reps))


def symmetric_kernel(kappa, orbit_data):
    """K_s = W^1/2 K_red W^-1/2, symmetrised; also returns its relative asymmetry before symmetrisation (a rounding check)."""
    sw = np.sqrt(orbit_data[3].astype(float))
    Ks = (sw[:, None] * reduced_kernel(kappa, orbit_data)) / sw[None, :]
    asymmetry = float(np.max(np.abs(Ks - Ks.T)) / np.max(np.abs(Ks)))
    return (Ks + Ks.T) / 2, asymmetry


def metric_root(H_red, orbit_size):
    """Ground state in the sector and R = B_s^1/2, together with the start u0 = R W^1/2 e0, e0 = -log psi* (mean removed).

    Returns a dict with E0, psi (amplitude per configuration, one value per orbit), R, u0 and diagnostics."""
    w = np.asarray(orbit_size, float)
    sw = np.sqrt(w)
    m = len(w)
    Hs = models.symmetrised(H_red, w)
    E0, v, info = models.ground_state(Hs)
    psi = v / sw
    B = psi[:, None] * (Hs.toarray() - E0 * np.eye(m)) * psi[None, :]
    B = (B + B.T) / 2
    b, V = np.linalg.eigh(B)
    R = (V * np.sqrt(np.clip(b, 0, None))[None, :]) @ V.T
    y = np.log(psi)
    e0 = -(y - np.sum(w * y) / w.sum())
    return dict(E0=E0, psi=psi, R=R, u0=R @ (sw * e0), res=info['residual'], bmin=float(b[0]), bmax=float(b[-1]),
                polish_its=info['polish_its'], polish_change=info['polish_change'], amp_range=float(psi.min() / psi.max()))


def modes(Ks, metric):
    """Modes of M = R K_s R: (omega descending and clipped at 0, c2) with c2 the weights of the start u0."""
    A = metric['R'] @ Ks @ metric['R']
    A = (A + A.T) / 2
    om, Q = np.linalg.eigh(A)
    om = np.clip(om[::-1], 0, None)
    Q = Q[:, ::-1]
    return om, (Q.T @ metric['u0'])**2


def analyse(Ks, metric, N, taus=None):
    """Modes and linearised curve of the kernel K_s for the problem `metric`: (meta, arrays) with arrays = dict(oo, c2, El, tl)."""
    taus = spectral.time_grid() if taus is None else taus
    om, c2 = modes(Ks, metric)
    q0 = float(metric['u0'] @ metric['u0'])
    oo = om / om[0]
    p = c2 / q0
    meta, El = spectral.summarise(oo, c2, q0, N, taus)
    # alpha: decay of the mode spectrum with rank, omega_r ~ r^-alpha, for omega / omega_max in [1e-5, 1e-1]
    oo_r = np.sort(oo)[::-1]
    rank = np.arange(1, len(oo) + 1)
    win = (oo_r >= 1e-5) & (oo_r <= 1e-1)
    alpha = float(-np.polyfit(np.log(rank[win]), np.log(oo_r[win]), 1)[0]) if win.sum() > 5 else float('nan')
    # number of modes and target weight per decade of omega / omega_max
    per_decade = {}
    for lo in range(0, 14):
        sel = (oo <= 10.**-lo) & (oo > 10.**-(lo + 1))
        per_decade[str(lo)] = (int(sel.sum()), float(p[sel].sum()))
    meta.update(om_max=float(om[0]), alpha=alpha, frozen_weight=float(p[oo < 1e-13].sum()), per_decade=per_decade)
    return meta, dict(oo=oo, c2=c2, El=El, tl=taus)


def run(model, N, pars, specs, out_dir, bc='op', threads=4, log=print):
    """Analyse every kernel in `specs` on the problems (model, N, par in pars, bc); existing result files are kept."""
    out_dir = Path(out_dir)
    t0 = time.time()
    orbit_data = models.orbits(model, N, bc)
    states, reps, _, orbit_size = orbit_data
    problems = {}
    for par in pars:
        tag = models.problem_tag(model, N, par, bc)
        (out_dir / tag).mkdir(parents=True, exist_ok=True)
        M = metric_root(models.hamiltonian(model, N, par, bc, orbit_data), orbit_size)
        problems[tag] = (par, M)
        log(f'{tag}: {len(states)} states, {len(reps)} orbits, E0/N {M["E0"] / N:.10f}, residual {M["res"]:.1e}, polish {M["polish_its"]} its '
            f'({M["polish_change"]:.0e}), min/max amplitude {M["amp_range"]:.1e}, B eigs {M["bmin"]:.1e}..{M["bmax"]:.3e} [{time.time() - t0:.0f}s]')
    for spec in specs:
        name = spec.name
        todo = [tag for tag in problems if not (out_dir / tag / f'{name}.json').exists()]
        if not todo:
            continue
        t1 = time.time()
        common = dict(name=name, N=N, bc=bc, model=model, m=len(reps), **dataclasses.asdict(spec))
        try:
            kappa = kappa_table(N, spec, bc, threads=threads)
        except ArithmeticError as err:
            for tag in todo:
                (out_dir / tag / f'{name}.json').write_text(json.dumps(dict(common, problem=tag, par=problems[tag][0], error=str(err))))
            log(f'{name}: skipped ({err})')
            continue
        Ks, asymmetry = symmetric_kernel(kappa, orbit_data)
        for tag in todo:
            par, M = problems[tag]
            meta, arrays = analyse(Ks, M, N)
            meta.update(problem=tag, par=par, asym=asymmetry, seconds=time.time() - t1, method='dense', **common)
            np.savez(out_dir / tag / f'{name}.npz', **arrays)
            (out_dir / tag / f'{name}.json').write_text(json.dumps(meta, indent=1))
            fits = meta['fits']
            log(f"{tag} {name}: beta {meta['beta']:.3f} (mode {meta['beta_mode']:.3f}), alpha {meta['alpha']:.2f}, b_E[1e2-1e4] {fits['100-10000']:.2f}, "
                f"[1e3-1e5] {fits['1000-100000']:.2f}, tau(1e-4) {meta['tau_reach_rel']['0.0001']}, frozen {meta['frozen_weight']:.1e} [{time.time() - t1:.0f}s]")
    log(f'DONE {model} N{N}{bc} [{time.time() - t0:.0f}s]')
