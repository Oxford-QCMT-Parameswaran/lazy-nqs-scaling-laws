"""Dense symmetric-sector analysis: reduced against full space, and against stored results of the original runs
(reference/dense_scan.json)."""
import json
from pathlib import Path

import numpy as np
import pytest

from lazynqs import dense, models, spectral
from lazynqs.kernel import KernelSpec, kappa_table

REFERENCE = json.loads((Path(__file__).resolve().parent / 'reference' / 'dense_scan.json').read_text())


def test_reduced_kernel_numpy_fallback_is_identical():
    from lazynqs.walsh import reduce_kernel
    od = models.orbits('tfim', 8)
    states, reps, orbit_id, _ = od
    kappa = kappa_table(8, KernelSpec.parse('h2_poly1.5_relu'))
    fallback = np.array([np.bincount(orbit_id, weights=kappa[r ^ states], minlength=len(reps)) for r in reps])
    assert np.array_equal(reduce_kernel(kappa, reps, states, orbit_id, len(reps)), fallback)


@pytest.mark.parametrize('model, N, bc, par', [('xxz', 10, 'op', 1.0), ('xxz', 10, 'pp', 1.0), ('tfim', 9, 'op', 0.7), ('tfim', 8, 'pp', 1.3), ('xxz', 8, 'op', 0.5)])
def test_symmetric_sector_against_full_space(model, N, bc, par):
    """The curve from the orbit-reduced operators equals the curve from the full matrices (same unit of time)."""
    spec = KernelSpec.parse('h2_poly1.5_relu')
    kappa = kappa_table(N, spec, bc)
    od = models.orbits(model, N, bc)
    states, reps, orbit_id, orbit_size = od
    Mr = dense.metric_root(models.hamiltonian(model, N, par, bc, od), orbit_size)
    Ks, asymmetry = dense.symmetric_kernel(kappa, od)
    meta, arrays = dense.analyse(Ks, Mr, N)
    assert asymmetry < 1e-12
    Mf = dense.metric_root(models.hamiltonian(model, N, par, bc), np.ones(len(states)))
    assert np.max(np.abs(Mf['psi'] - Mr['psi'][orbit_id])) / Mf['psi'].max() < 1e-10      # psi* is constant on orbits
    assert abs(Mf['E0'] - Mr['E0']) < 1e-10
    om, c2 = dense.modes(kappa[states[:, None] ^ states[None, :]], Mf)
    taus = spectral.time_grid()
    El_full = spectral.energy_curve(om / meta['om_max'], c2, taus, N)      # in units of the symmetric-sector omega_max
    ok = El_full > 1e-10 * El_full[0]
    assert np.max(np.abs(arrays['El'] - El_full)[ok] / El_full[ok]) < 1e-6


@pytest.mark.parametrize('problem', ['tfim_N12op_J0.7', 'tfim_N12op_J1', 'tfim_N12op_J1.3', 'tfim_N12pp_J1', 'xxz_N12op_lam1', 'xxz_N12pp_lam1'])
@pytest.mark.parametrize('name', ['h4_poly3_relu', 'h4_exp3_relu', 'h2_poly1.5_gelu'])
def test_against_stored_scan_results(problem, name):
    """Summaries stored by the original dense scan are reproduced."""
    stored = REFERENCE[f'{problem}/{name}']
    model, N, bc = problem.split('_')[0], stored['N'], stored['bc']
    par = float(problem.split('_J')[1]) if model == 'tfim' else 1.0
    od = models.orbits(model, N, bc)
    M = dense.metric_root(models.hamiltonian(model, N, par, bc, od), od[3])
    Ks, _ = dense.symmetric_kernel(kappa_table(N, KernelSpec.parse(name), bc), od)
    meta, _ = dense.analyse(Ks, M, N)
    for key in ('om_max', 'q0', 'E_lin0'):
        assert abs(meta[key] / stored[key] - 1) < 1e-9, key
    # (the stored grid beta includes rounding-level weights of a gapped small chain and is not reproducible across machines;
    #  window slopes are compared where the curve is above rounding level at the end of the window)
    for key in ('alpha', 'beta_mode'):
        assert abs(meta[key] - stored[key]) < 1e-6, key
    for key, value in stored['fits'].items():
        hi = key.split('-', 1)[1]
        if stored['E_lin'][f'{float(hi):g}'] > 1e-12 * stored['E_lin0']:
            assert abs(meta['fits'][key] - value) < 1e-6, key
