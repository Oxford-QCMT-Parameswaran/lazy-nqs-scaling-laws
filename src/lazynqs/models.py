"""Spin-chain models and their ground states (explicit sparse matrices; chains up to N ~ 20).

Configurations are integers: bit r set  <=>  spin s_r = -1 (so s_r = 1 - 2 bit_r).

    tfim   H = -J sum_<ij> s_i s_j - sum_i X_i                 on all 2^N configurations (parameter J)
    annni  H = -J sum_i s_i s_{i+1} + kappa J sum_i s_i s_{i+2} - sum_i X_i, kappa = ANNNI_KAPPA = 1/2 (all 2^N configurations,
           parameter J; a paramagnet at every finite J, critical as J -> infinity; Appendix H of the paper)
    aatfim H = -(J / 2N) (sum_i s_i)^2 - sum_i X_i             all-to-all (mean-field) TFIM, all 2^N configurations (parameter J)
    tfimpin H = -J sum_<ij> s_i s_j - J s_0 - sum_i X_i        the tfim with its left end pinned: a fixed up spin next to site 0,
           coupled to it with J (all 2^N configurations, parameter J).  No reflection or spin-flip symmetry; for J > 1 the
           ground state is the polarised one instead of the symmetric superposition (Eq. (30) of the paper)
    xxz    H = sum_<ij> [ -(Sx Sx + Sy Sy) - (1 - 2 lam) Sz Sz ]  in the Sz = 0 sector, even N (parameter lam)

The xxz family is written in the sign-rotated basis in which all off-diagonal elements are -1/2: lam = 1 is the Heisenberg
antiferromagnet (after the sublattice rotation), lam = 1/2 the XX chain, lam = 0 the ferromagnet.  Both Hamiltonians are
stoquastic, so the ground state is positive and log psi* is a real function of the configuration.

The symmetric sector used throughout is the one invariant under site reflection (and translations on a closed chain) and the
global spin flip; for the all-to-all model it is invariant under all site permutations and the global flip (orbits: the number
of down spins k and d - k).  A function in this sector is constant on orbits; the reduced operators act on one value per orbit.
The pinned chain (tfimpin) has neither symmetry: every configuration is its own orbit.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

MODELS = ('tfim', 'xxz', 'aatfim', 'annni', 'tfimpin')
ANNNI_KAPPA = 0.5


def problem_tag(model, N, par, bc='op'):
    """Name of a problem in file and folder names: tfim_N22op_J1, xxz_N22op_lam0.5, aatfim_N16_J0.3 (no boundary),
    annni_k0.5_N16op_J4, tfimpin_N16op_J2."""
    if model == 'aatfim':
        return f'aatfim_N{N}_J{par:g}'
    if model == 'tfimpin':
        return f'tfimpin_N{N}{bc}_J{par:g}'
    if model == 'annni':
        return f'annni_k{ANNNI_KAPPA:g}_N{N}{bc}_J{par:g}'
    return f'tfim_N{N}{bc}_J{par:g}' if model == 'tfim' else f'xxz_N{N}{bc}_lam{par:g}'


def bonds(N, bc='op', d=1):
    """Bonds (i, i + d) of an open ('op') or closed ('pp') chain: nearest neighbours for d = 1, second neighbours for d = 2."""
    return [(i, i + d) for i in range(N - d)] + ([(i, (i + d) % N) for i in range(N - d, N)] if bc == 'pp' and N > 2 * d else [])


def basis(model, N):
    """Sorted configurations (int64): all 2^N for the tfim, tfimpin, annni and aatfim, the Sz = 0 sector for the xxz chain."""
    k = np.arange(1 << N, dtype=np.int64)
    if model in ('tfim', 'aatfim', 'annni', 'tfimpin'):
        return k
    popcount = np.zeros(1 << N, np.int8)
    for t in range(N):
        popcount += ((k >> t) & 1).astype(np.int8)
    return k[popcount == N // 2]


def spins(states, N):
    """Spin values s[x, r] = +-1 of the configurations."""
    return 1 - 2 * ((np.asarray(states)[:, None] >> np.arange(N)[None, :]) & 1)


def site_permutations(N, bc='op'):
    """Lattice symmetries as site permutations: reflection, and translations on a closed chain."""
    r = np.arange(N)
    if bc == 'pp':
        return [(q + t) % N for t in range(N) for q in (r, r[::-1])]
    return [r, r[::-1].copy()]


def orbits(model, N, bc='op'):
    """Orbits of the configurations under the lattice symmetries and the global spin flip.

    Returns (states, reps, orbit_id, orbit_size): orbit_id[i] is the orbit of states[i], reps the smallest member of each orbit.
    For the all-to-all model the symmetries are all site permutations: the orbit of a configuration is fixed by min(k, N - k),
    k the number of down spins.  The pinned chain has no symmetry: every configuration is an orbit of its own."""
    states = basis(model, N)
    full = (1 << N) - 1
    if model == 'tfimpin':
        return states, states, np.arange(len(states), dtype=np.int64), np.ones(len(states), np.int64)
    if model == 'aatfim':
        k = popcount(states, N)
        label = np.minimum(k, N - k)
        _, first = np.unique(label, return_index=True)
        _, orbit_id, orbit_size = np.unique(label, return_inverse=True, return_counts=True)
        return states, states[first], orbit_id.astype(np.int64), orbit_size
    best = np.full(len(states), np.iinfo(np.int64).max, dtype=np.int64)
    for p in site_permutations(N, bc):
        image = np.zeros_like(states)
        for t in range(N):
            image |= ((states >> t) & 1) << int(p[t])
        best = np.minimum(best, np.minimum(image, (~image) & full))
    reps, orbit_id, orbit_size = np.unique(best, return_inverse=True, return_counts=True)
    return states, reps, orbit_id.astype(np.int64), orbit_size


def translation_orbits(model, N):
    """Orbits of the configurations of a closed chain under translations only (no reflection, no spin flip): the sector in
    which a weight-shared network lives.  Same format as orbits()."""
    states = basis(model, N)
    best = states.copy()
    image = states.copy()
    for _ in range(N - 1):
        image = ((image << 1) & ((1 << N) - 1)) | (image >> (N - 1))        # cyclic shift of the bit pattern by one site
        best = np.minimum(best, image)
    reps, orbit_id, orbit_size = np.unique(best, return_inverse=True, return_counts=True)
    return states, reps, orbit_id.astype(np.int64), orbit_size


def popcount(states, N):
    """Number of down spins of each configuration."""
    k = np.zeros(len(states), np.int64)
    for t in range(N):
        k += (np.asarray(states) >> t) & 1
    return k


def bond_sum(states, N, bc='op', d=1):
    """sum over the bonds (i, i + d) of s_i s_j for each configuration."""
    s = spins(states, N)
    return sum(s[:, i] * s[:, j] for i, j in bonds(N, bc, d)).astype(float)


def hamiltonian(model, N, par, bc='op', orbit_data=None):
    """Sparse Hamiltonian on basis(model, N), or the symmetry-reduced one if orbit_data = orbits(model, N, bc) is given:
    H_red[a, b] = sum_{y in orbit b} H[rep_a, y]  (it acts on functions that are constant on orbits)."""
    if orbit_data is None:
        states = basis(model, N)
        rows_of, col_of = states, np.arange(len(states))
    else:
        states, rows_of, col_of, _ = orbit_data
    m = len(rows_of)
    s = spins(rows_of, N)
    rows, cols = [np.arange(m)], [np.arange(m)]
    if model == 'aatfim':
        M = N - 2 * popcount(rows_of, N)
        vals = [-par / (2 * N) * M.astype(float)**2]
        for i in range(N):
            rows.append(np.arange(m))
            cols.append(col_of[rows_of ^ (1 << i)])
            vals.append(np.full(m, -1.0))
        H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, m))
        H.sum_duplicates()
        return H
    zz = bond_sum(rows_of, N, bc)
    if model in ('tfim', 'annni', 'tfimpin'):
        vals = [-par * zz + (ANNNI_KAPPA * par * bond_sum(rows_of, N, bc, 2) if model == 'annni' else 0)
                - (par * s[:, 0] if model == 'tfimpin' else 0)]      # tfimpin: bond of site 0 to a fixed up spin
        for i in range(N):
            rows.append(np.arange(m))
            cols.append(col_of[rows_of ^ (1 << i)])
            vals.append(np.full(m, -1.0))
    elif model == 'xxz':
        vals = [(2 * par - 1) / 4 * zz]
        for i, j in bonds(N, bc):
            anti = np.flatnonzero(s[:, i] != s[:, j])
            target = np.searchsorted(states, rows_of[anti] ^ ((1 << i) | (1 << j)))
            rows.append(anti)
            cols.append(col_of[target])
            vals.append(np.full(len(anti), -0.5))
    else:
        raise ValueError(model)
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, m))
    H.sum_duplicates()
    return H


def symmetrised(H, orbit_size=None):
    """The symmetric matrix W^1/2 H_red W^-1/2 (W = orbit sizes) similar to a reduced Hamiltonian; H itself if not reduced."""
    if orbit_size is None:
        return ((H + H.T) / 2).tocsr()
    sw = np.sqrt(np.asarray(orbit_size, float))
    Hs = sp.diags(sw) @ H @ sp.diags(1 / sw)
    return ((Hs + Hs.T) / 2).tocsr()


def ground_state(Hs, max_polish=400000, tol=1e-13):
    """Lowest eigenpair of a symmetric stoquastic matrix, with all components accurate to a relative 1e-13.

    The amplitudes span more than 12 decades and log psi* is the learning target, so the small components need componentwise
    relative accuracy: the eigenvector of a standard solver is polished by power iteration with the entrywise non-negative matrix
    c - Hs (sums of positive terms only).  Returns (E0, v, info) with v > 0 normalised to 1."""
    m = Hs.shape[0]
    if m < 600:
        _, V = np.linalg.eigh(Hs.toarray())
    else:
        _, V = sla.eigsh(Hs.tocsc(), k=1, which='SA', tol=1e-13, ncv=40)
    c = Hs.diagonal().max()
    Pm = (c * sp.identity(m) - Hs).tocsr()
    assert Pm.data.min() > -1e-13, 'Hamiltonian is not stoquastic'
    v = np.maximum(np.abs(V[:, 0]), 1e-300)
    change = np.inf
    for it in range(max_polish):
        v2 = Pm @ v
        v2 /= np.linalg.norm(v2)
        if it % 100 == 99:
            change = float(np.max(np.abs(v2 / v - 1)))
            if change < tol:
                break
        v = v2
    v = v2
    E0 = float(v @ (Hs @ v))
    assert v.min() > 0 and change < 1e-9, f'ground state polish failed ({change:.1e})'
    info = dict(residual=float(np.linalg.norm(Hs @ v - E0 * v)), polish_its=it + 1, polish_change=change, amp_range=float(v.min() / v.max()))
    return E0, v, info
