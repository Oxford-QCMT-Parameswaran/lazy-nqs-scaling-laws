"""VMC training of the finite-width LCN (lazynqs.network): gradient descent / flow in the NTK or mean-field parametrisation, or MinSR
(Secs. IV and V; Figs. 1, 4, 5, 13: the "Grad. desc." and "MinSR" curves).

    log psi(x) = f(x) = (g_theta(x) - g_theta0(x)) / (gamma0 sqrt(d)),         d = N C  (fan-in of the readout),
    theta <- theta - (eta / omega_max) gamma0^2 d  grad_theta E.

In function space this is  df/dtau = -K_theta grad_f E  with the network's current NTK K_theta and tau = eta * steps measured in
units of 1 / omega_max, where omega_max (--om-max) is the top rate of the INFINITE-width kernel of the same architecture in the VMC
metric (lazynqs.run.infinite_lanczos: the unit of the infinite-width curves).  gamma0 = 1 / sqrt(d) is the NTK parametrisation
(lazy at large width), gamma0 = 1 the mean-field one (feature learning).  The network starts at f = 0, the uniform superposition.

Each step
  1. all amplitudes f(x) on the basis are evaluated (network arithmetic in --compute precision, bookkeeping in float64),
  2. --ns configurations are drawn exactly from |psi|^2 (independent samples, inverse-CDF),
  3. the gradient is the VMC estimator on the sample,  grad_theta E = 2 < (E_loc - <E_loc>) d f / d theta >_sample,
  4. plain gradient step.
The exact energy of the current state is a by-product of step 1 and is recorded; it does not enter the update.
--ns 0 replaces steps 2-3 by the exact gradient (sum over the whole basis).
--mode linearised replaces g_theta by its linearisation g_theta0 + J_theta0 (theta - theta0): the network's own NTK at
initialisation, frozen.
--start-from <state file> starts from a saved state (parameters, tau, step size, random key) of another run instead of the
initial network.  With --mode linearised the network is linearised around that state.

Step control: eta starts small (--eta) and grows by 10^(1/--grow-per-decade) every records/grow accepted records up to --eta-max,
so that eta / tau stays of order 10^-2 at early times.  If the exact energy error at a record exceeds --rise times the previous
record's, the run returns to the previous record and halves eta (gradient flow never raises the energy: a rise means an unstable
step).  The run stops when the energy error per site falls below --floor.

--integrator rkc (exact gradient only, --ns 0) integrates the same gradient flow d theta / d tau = -(gamma0^2 d / omega_max) grad E
with the second-order Runge-Kutta-Chebyshev scheme from tau = --rkc-from on (plain steps before, of at most --eta-stiff over the
measured largest rate).  It is an explicit scheme for stiff flows: a step H of s gradient evaluations is stable for
H * (largest rate) < 0.653 (s^2 - 1), against 2 for s plain steps of H / s, so the cost per unit of tau falls as 1 / s.  H is
--rkc-frac of tau; the largest rate of the flow at the current parameters is measured by a power iteration on gradient
differences and s is set from it; an energy rise at a record returns to the previous record with a larger safety factor.  With
--compute f32 the rounding noise of the gradient is amplified in the stiff modes; --rkc-damping 10 lowers the resulting floor of
the energy error (about 70 times) for 1.4 times the stages.  A rise that repeats unchanged with more stages is the error of the
macro step itself: the record is redone with macro steps 4 times shorter (down to --rkc-hmin of --rkc-frac; they grow back by
sqrt(2) per accepted record), and only a rise that survives the shortest steps stops the run.  History columns: stages (0: plain
steps), stiffness, macro_step; the column step counts gradient evaluations (the "steps" of the figures are counted from tau, see
the figure scripts).

--optimizer minsr replaces the gradient step by MinSR (Chen & Heyl, Nat. Phys. 2024; Sec. V A, App. D) on --ns exact samples from
|psi|^2:
    theta <- theta - eta Obar^T (Obar Obar^T + lambda)^-1 epsbar,   Obar = (O - <O>)/sqrt(M),  epsbar = (E_loc - <E_loc>)/sqrt(M),
with O = df/dtheta on the M samples (lazynqs.network.sample_ntk), so the step is one Euler step of imaginary-time evolution
projected through the network, and tau is imaginary time (eta per step, not in units of 1/omega_max).  Dense LCN only;
--integrator euler; fixed step: give --eta = --eta-max (and a large --rise to disable the roll-back on noisy rises).  Run names end
in _minsr_l<lambda>.
--group k trains the grouped sparse LCN (lazynqs.network.GroupedLCN, C-to-C maps in groups of k channels); run names carry C<C>k<k>.
--arch mlp --width n trains the fully connected network lazynqs.network.MLP of hidden width n instead of the LCN.

Checkpoints: the state (<run>_ckpt.npz) is written at records, at most every --ckpt-every seconds, and, while plain steps are
taken, also between records every --ckpt-every seconds.  A --resume from it continues the same trajectory (parameters, random key,
tau and step count are exact).  A run that stops at a rejected record saves the state of its last accepted record, so that a
--resume (e.g. with --compute f64) continues from there; a history that has been continued in float64 is never resumed with
--compute f32.

Output  <out>/<problem>/<run>.npz : history (one row per record, --records-per-decade), f snapshots on the whole basis
(--f-per-decade), metadata; <run>_ckpt.npz for --resume; <run>_params_tau<tau>.npz, the state at --params-per-decade points per
decade of tau (same format as the checkpoint: usable with --start-from).  <run> = <kern>_C<C>_<mode>_g<gamma0>_ns<ns>_seed<seed>
[_minsr_l<lambda>].

    python -m lazynqs.run.train_network --model tfimpin --N 16 --par 0.5 --kern h3_exp0.6_cos_sb0.5 --C 128 \\
        --gamma0 0.02209708691207961 --ns 0 --integrator rkc --rkc-frac 0.12 --rkc-damping 10 --chunk 4096 --om-max 0.0280114453364
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from lazynqs import models
from lazynqs.kernel import KernelSpec
from lazynqs.network import LCN, MLP, GroupedLCN, sample_ntk
from lazynqs.run._common import default_folder


def load_problem(model, N, par, bc='op'):
    """Basis, spins, Hamiltonian (diagonal + off-diagonal element lists) and exact ground state."""
    states = models.basis(model, N)
    H = models.hamiltonian(model, N, par, bc).tocoo()
    off = H.row != H.col
    orbit_data = models.orbits(model, N, bc)
    E0, v, info = models.ground_state(models.symmetrised(models.hamiltonian(model, N, par, bc, orbit_data), orbit_data[3]))
    psi = (v / np.sqrt(orbit_data[3]))[orbit_data[2]]                 # amplitude on every configuration, sum psi^2 = 1
    return dict(states=states, spins=models.spins(states, N).astype(np.int8), diag=H.diagonal(), row=H.row[off].astype(np.int32),
                col=H.col[off].astype(np.int32), val=H.data[off], E0=E0, psi=psi, ground=info)


def network(a, spec):
    """The network of the run: LCN with C channels per site (with --group k: the grouped sparse GroupedLCN), or an MLP of hidden
    width n."""
    if a.arch == 'mlp':
        return MLP(a.N, a.width, spec)
    return GroupedLCN(a.N, a.C, spec, a.group) if getattr(a, 'group', 0) else LCN(a.N, a.C, spec)


def rkc_coefficients(s, damping=2. / 13):
    """Second-order Runge-Kutta-Chebyshev scheme with s >= 2 stages (Sommeijer, Shampine, Verwer, J. Comput. Appl. Math. 88, 315
    (1998)).  For y' = F(y) and a step H:
        Y_0 = y,  Y_1 = Y_0 + mu1 H F(Y_0),
        Y_j = (1 - mu_j - nu_j) Y_0 + mu_j Y_{j-1} + nu_j Y_{j-2} + mut_j H F(Y_{j-1}) + gat_j H F(Y_0),   j = 2..s,
    and y(H) = Y_s.  Stable for rates up to RKC_BOUND (s^2 - 1) / H on the negative real axis.
    Returns mu1 and the rows (mu_j, nu_j, mut_j, gat_j)."""
    w0 = 1 + damping / s**2
    T, dT, d2T = np.zeros(s + 1), np.zeros(s + 1), np.zeros(s + 1)   # Chebyshev polynomials at w0 and their derivatives
    T[0], T[1], dT[1] = 1, w0, 1
    for j in range(2, s + 1):
        T[j] = 2 * w0 * T[j - 1] - T[j - 2]
        dT[j] = 2 * T[j - 1] + 2 * w0 * dT[j - 1] - dT[j - 2]
        d2T[j] = 4 * dT[j - 1] + 2 * w0 * d2T[j - 1] - d2T[j - 2]
    w1 = dT[s] / d2T[s]
    b = np.zeros(s + 1)
    b[2:] = d2T[2:] / dT[2:]**2
    b[0] = b[1] = b[2]
    c = 1 - b * T
    rows = [(2 * b[j] * w0 / b[j - 1], -b[j] / b[j - 2], 2 * b[j] * w1 / b[j - 1], -c[j - 1] * 2 * b[j] * w1 / b[j - 1]) for j in range(2, s + 1)]
    return b[1] * w1, rows


RKC_BOUND = 0.653                                                    # stable for H * rate < RKC_BOUND (s^2 - 1), standard damping


def rkc_bound(damping, s=200):
    """Stability bound per s^2 of the scheme with this damping: H * rate < rkc_bound (s^2 - 1).  A larger damping contracts the
    stiff modes more strongly in every step (factor 0.95 at the standard 2/13, 0.24 at 10) at the price of a smaller bound
    (0.653 and 0.347): it limits the build-up of float32 rounding noise of the gradient in the stiff modes."""
    w0 = 1 + damping / s**2
    T, dT, d2T = [1., w0], [0., 1.], [0., 0.]
    for j in range(2, s + 1):
        T.append(2 * w0 * T[-1] - T[-2]); dT.append(2 * T[-2] + 2 * w0 * dT[-1] - dT[-2]); d2T.append(4 * dT[-2] + 2 * w0 * d2T[-1] - d2T[-2])
    return (1 + w0) * d2T[s] / dT[s] / (s * s - 1)


def build(a, net, pr, with_flow=False):
    """Jitted pieces: amplitudes on the basis, energy terms, one SGD step (and, with_flow, the gradient-flow right-hand side)."""
    import jax
    import jax.numpy as jnp
    n = len(pr['states'])
    cdt = jnp.float32 if a.compute == 'f32' else jnp.float64
    chunk = min(a.chunk, n)
    nch = -(-n // chunk)
    pad = nch * chunk - n
    S = jnp.asarray(pr['spins'])
    Sc = jnp.concatenate([S, S[:pad]]).reshape(nch, chunk, -1)
    diag, row, col, val = (jnp.asarray(pr[k]) for k in ('diag', 'row', 'col', 'val'))
    scale = 1.0 / (a.gamma0 * math.sqrt(net.width))
    linearised = a.mode == 'linearised'
    minsr = getattr(a, 'optimizer', 'gd') == 'minsr'
    cast = lambda P: jax.tree_util.tree_map(lambda w: w.astype(cdt), P)
    sub = lambda P, Q: jax.tree_util.tree_map(lambda u, v: u - v, P, Q)

    def g_all(P):
        Pc = cast(P)
        return jax.lax.map(lambda s: net(Pc, s).astype(jnp.float64), Sc).reshape(-1)[:n]

    def f_all(P, base, ref):
        """f on the whole basis (float64).  learn: ref = g of the initial network (base is not used);
        linearised: base = the parameters linearised around, ref = f there."""
        if linearised:
            bc, dPc = cast(base), cast(sub(P, base))
            dg = jax.lax.map(lambda s: jax.jvp(lambda Q: net(Q, s), (bc,), (dPc,))[1].astype(jnp.float64), Sc).reshape(-1)[:n]
            return ref + dg * scale
        return (g_all(P) - ref) * scale

    def energy_terms(f):
        """Probabilities, local energies, exact energy and variance of the state psi = exp(f)."""
        p = jnp.exp(2 * (f - jnp.max(f)))
        p = p / p.sum()
        eloc = diag + jax.ops.segment_sum(val * jnp.exp(f[col] - f[row]), row, num_segments=n)
        E = jnp.sum(p * eloc)
        return p, eloc, E, jnp.sum(p * (eloc - E)**2)

    def weighted_gradient(P, s, w):
        """sum_k w_k dg(s_k)/dtheta, float64."""
        _, vjp = jax.vjp(lambda Q: net(Q, s), cast(P))
        return jax.tree_util.tree_map(lambda q: q.astype(jnp.float64), vjp(w.astype(cdt))[0])

    def exact_gradient(P, w):
        """The same sum over the whole basis, accumulated chunk by chunk in float64."""
        Wc = jnp.concatenate([w, jnp.zeros(pad)]).reshape(nch, chunk)
        zero = jax.tree_util.tree_map(jnp.zeros_like, P)
        body = lambda acc, sw: (jax.tree_util.tree_map(jnp.add, acc, weighted_gradient(P, sw[0], sw[1])), None)
        return jax.lax.scan(body, zero, (Sc, Wc))[0]

    @jax.jit
    def step(P, key, lr, base, ref):
        f = f_all(P, base, ref)
        p, eloc, E, var = energy_terms(f)
        at = base if linearised else P
        if minsr:
            key, k1 = jax.random.split(key)
            idx = jnp.clip(jnp.searchsorted(jnp.cumsum(p), jax.random.uniform(k1, (a.ns,), jnp.float64)), 0, n - 1)
            el = eloc[idx]
            Es = jnp.mean(el)
            M = a.ns
            Pc = jnp.eye(M) - 1.0 / M                                 # centring in sample space
            T = sample_ntk(net, cast(at), S[idx]) * scale**2          # O O^T on the samples (f = (g - ref) * scale)
            v = jnp.linalg.solve(Pc @ T @ Pc / M + a.minsr_lambda * jnp.eye(M), (el - Es) / math.sqrt(M))
            grad = weighted_gradient(at, S[idx], (Pc @ v) / math.sqrt(M) * scale)     # Obar^T v
            return jax.tree_util.tree_map(lambda q, gq: q - lr * gq, P, grad), key, E, Es
        if a.ns > 0:
            key, k1 = jax.random.split(key)
            idx = jnp.clip(jnp.searchsorted(jnp.cumsum(p), jax.random.uniform(k1, (a.ns,), jnp.float64)), 0, n - 1)
            el = eloc[idx]
            Es = jnp.mean(el)
            grad = weighted_gradient(at, S[idx], 2 * (el - Es) / a.ns * scale)
        else:
            Es = E
            grad = exact_gradient(at, 2 * p * (eloc - E) * scale)
        return jax.tree_util.tree_map(lambda q, gq: q - lr * gq, P, grad), key, E, Es

    @jax.jit
    def measure(P, base, ref, psi):
        f = f_all(P, base, ref)
        p, eloc, E, var = energy_terms(f)
        return E, var, jnp.sum(jnp.sqrt(p) * psi)**2, f

    @jax.jit
    def flow(P, lr, base, ref):
        """Right-hand side of the gradient flow, -lr grad_theta E with the exact gradient, and the energy at P."""
        p, eloc, E, var = energy_terms(f_all(P, base, ref))
        grad = exact_gradient(base if linearised else P, 2 * p * (eloc - E) * scale)
        return jax.tree_util.tree_map(lambda gq: -lr * gq, grad), E

    return (jax.jit(g_all), step, measure, flow) if with_flow else (jax.jit(g_all), step, measure)


class RunningMean:
    """Mean of the per-step energies between two records, accumulated as a running sum on the device (a list of device scalars
    stacked at the record would compile a new module for every length)."""

    def __init__(self):
        self.total, self.n = None, 0

    def add(self, x):
        self.total = x if self.total is None else self.total + x
        self.n += 1

    def value(self, default):
        return float(self.total) / self.n if self.n else default


def run(a):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_default_matmul_precision', 'highest')      # no TF32 in the float32 matrix products
    jax.config.update('jax_threefry_partitionable', True)            # the same random networks on every JAX version
    t_start = time.time()
    spec = KernelSpec.parse(a.kern)
    pr = load_problem(a.model, a.N, a.par)
    n, N, E0 = len(pr['states']), a.N, pr['E0']
    net = network(a, spec)
    problem = models.problem_tag(a.model, N, a.par)
    start = np.load(a.start_from) if a.start_from else None
    group = getattr(a, 'group', 0)
    size = (f'C{a.C}k{group}' if group else f'C{a.C}') if a.arch == 'lcn' else f'n{a.width}'
    minsr = getattr(a, 'optimizer', 'gd') == 'minsr'
    if minsr and (a.ns < 2 or a.integrator != 'euler' or a.arch != 'lcn' or group):
        raise SystemExit('--optimizer minsr needs --ns >= 2, --integrator euler and the dense LCN')
    name = a.tag or (f'{spec.name}_{size}_{a.mode}_g{a.gamma0:g}_ns{a.ns}_seed{a.seed}' + (f'_from_tau{float(start["tau"]):.5g}' if start else '')
                     + (f'_minsr_l{a.minsr_lambda:g}' if minsr else ''))
    data = Path(a.data) if a.data else default_folder(a.model, 'networks')
    out = data / problem / f'{name}.npz'
    ckpt = data / problem / f'{name}_ckpt.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    g_all, step, measure, flow = build(a, net, pr, with_flow=True)
    if a.integrator == 'rkc' and a.ns:
        raise SystemExit('--integrator rkc needs the exact gradient (--ns 0)')

    P0 = net.init(jax.random.PRNGKey(a.seed))
    g0 = g_all(P0)
    psi = jnp.asarray(pr['psi'])
    lr_unit = 1.0 if minsr else a.gamma0**2 * net.width / a.om_max   # parameter step per unit of eta (MinSR: imaginary time)
    leaves0, treedef = jax.tree_util.tree_flatten(P0)
    names = sorted(P0)                                                # tree_flatten orders dict leaves by key
    norm0 = [float(jnp.linalg.norm(l)) for l in leaves0]
    print(f'{problem} {name}: {n} configurations, E0/N {E0 / N:.10f}, {net.n_params()} parameters, compute {a.compute}, '
          f'omega_max {a.om_max:.8g}, setup {time.time() - t_start:.0f}s', flush=True)

    def movement(P):
        return {f'mv_{k}': float(jnp.linalg.norm(l - l0)) / nrm for k, l, l0, nrm in zip(names, jax.tree_util.tree_leaves(P), leaves0, norm0)}

    def read_state(c):
        return (treedef.unflatten([jnp.asarray(c[f'leaf{i}']) for i in range(len(leaves0))]), jnp.asarray(c['key']), float(c['tau']), int(c['step']), float(c['eta']))

    def write_state(path, P, key):
        part = path.with_suffix('.part.npz')
        np.savez(part, key=np.asarray(key), tau=tau, step=done, eta=eta, time=t_off + time.time() - t0,
                 **{f'leaf{i}': np.asarray(l) for i, l in enumerate(jax.tree_util.tree_leaves(P))})
        part.replace(path)

    rec_tau = np.unique(np.r_[0., 10**np.arange(np.log10(a.tau_min), np.log10(a.tau_max) + 1e-9, 1. / a.records_per_decade)])
    every = max(1, a.records_per_decade // a.f_per_decade)
    meta = dict(vars(a), problem=problem, name=name, n=n, E0=E0, width=net.width, n_params=net.n_params(), ground=pr['ground'])
    P, key, tau, done, eta = P0, jax.random.PRNGKey(a.seed + 1000), 0., 0, a.eta
    base, ref = P0, (jnp.zeros(n) if a.mode == 'linearised' else g0)   # see build(): f_all(P, base, ref)
    hist, f_rec, f_tau, t_off = [], [], [], 0.
    if start is not None:
        P, key, tau, done, eta = read_state(start)
        eta = min(eta, a.eta_max)
        if a.mode == 'linearised':                                    # the kernel of the starting state, frozen
            base, ref = P, (g_all(P) - g0) / (a.gamma0 * math.sqrt(net.width))
        rec_tau = np.unique(np.r_[rec_tau[rec_tau > tau], tau])       # first record at the start
        meta['start_tau'] = tau
        print(f'started from {a.start_from} at tau {tau:.5g} (step {done}, eta {eta:.4g})', flush=True)
    if a.resume and ckpt.exists() and out.exists():
        c = np.load(ckpt)
        P, key, tau, done, eta = read_state(c)
        t_off = float(c['time'])
        z = np.load(out)
        cols = [str(k) for k in z['columns']]
        hist = [dict(zip(cols, map(float, r))) for r in z['history'] if r[cols.index('tau')] <= tau * (1 + 1e-12)]
        keep = z['f_tau'] <= tau * (1 + 1e-12)
        f_rec, f_tau = list(z['f'][keep]), list(z['f_tau'][keep])
        try:                                                          # where the run was resumed and with which arithmetic
            earlier = json.loads(str(z['meta'])).get('resumes', [])
        except (KeyError, ValueError):
            earlier = []
        if a.compute == 'f32' and any(r.get('compute') == 'f64' for r in earlier):
            raise SystemExit(f'{name}: this run continues in float64 (resumed with --compute f64 at tau '
                             f'{[r["tau"] for r in earlier if r.get("compute") == "f64"][0]:.5g}); not resuming it with --compute f32')
        meta['resumes'] = earlier + [dict(tau=float(tau), step=int(done), compute=a.compute)]
        print(f'resumed at tau {tau:.5g} (step {done}, eta {eta:.4g}, compute {a.compute})', flush=True)

    def save(P, key):
        cols = list(hist[-1])                                         # rows of a file written before a column existed: nan there
        part = out.with_suffix('.part.npz')                           # written aside and renamed into place
        np.savez(part, history=np.array([[h.get(k, np.nan) for k in cols] for h in hist]), columns=np.array(cols), f=np.array(f_rec),
                 f_tau=np.array(f_tau), meta=json.dumps(meta))
        part.replace(out)
        write_state(ckpt, P, key)

    tmap = jax.tree_util.tree_map
    tnorm = lambda Q: float(jnp.sqrt(sum(jnp.sum(l**2) for l in jax.tree_util.tree_leaves(Q))))
    axpy = jax.jit(lambda Y, F, c: tmap(lambda y, f: y + c * f, Y, F))
    stage = jax.jit(lambda Y0, Y1, Y2, F1, F0, c: tmap(lambda y0, y1, y2, f1, f0: c[0] * y0 + c[1] * y1 + c[2] * y2 + c[3] * f1 + c[4] * f0,
                                                         Y0, Y1, Y2, F1, F0))

    def rkc_step(P, F0, H, s):
        """One Runge-Kutta-Chebyshev step of length H from P, where the flow is F0: s - 1 further gradient evaluations."""
        mu1, rows = rkc_coefficients(s, a.rkc_damping)
        Y2, Y1 = P, axpy(P, F0, mu1 * H)
        for mu, nu, mut, gat in rows:
            F1, _ = flow(Y1, lr_unit, base, ref)
            Y2, Y1 = Y1, stage(P, Y1, Y2, F1, F0, jnp.array([1 - mu - nu, mu, nu, mut * H, gat * H]))
        return Y1

    def stiffness(P, F0, v, iters):
        """Largest rate of the flow linearised at P, by a power iteration on differences of the flow (v: start direction)."""
        eps = a.rkc_eps * tnorm(P)
        lam = 0.
        for _ in range(iters):
            Fp, _ = flow(axpy(P, v, eps), lr_unit, base, ref)
            dF = axpy(Fp, F0, -1.)
            lam = tnorm(dF) / eps
            v = tmap(lambda l: l / (lam * eps), dF)
        return lam, v

    def measure_stiffness(P, F0):
        """Updates rkc['lam'] (and the warm-start direction) at P; returns the number of gradient evaluations used."""
        iters = a.rkc_power if rkc['v'] is not None else 10 * a.rkc_power
        if rkc['v'] is None:
            r = [jax.random.normal(kk, l.shape, l.dtype) for kk, l in zip(jax.random.split(jax.random.PRNGKey(a.seed + 2000), len(leaves0)), jax.tree_util.tree_leaves(P))]
            rn = float(jnp.sqrt(sum(jnp.sum(l**2) for l in r)))
            rkc['v'] = treedef.unflatten([l / rn for l in r])
        rkc['lam'], rkc['v'] = stiffness(P, F0, rkc['v'], iters)
        return iters

    rkc = None                                                        # state of the stabilised integrator, once it is in use
    bound = rkc_bound(a.rkc_damping)
    t0 = t_print = t_ckpt = time.time()
    done_print = done
    grow = 10**(1. / a.grow_per_decade)
    since_change = 0
    err_prev = hist[-1]['energy_error'] if hist else None
    if hist and a.resume:                                             # reference energy of the first step, measured with this run's
        err_now = (float(measure(P, base, ref, psi)[0]) - E0) / N    # arithmetic: near the float32 floor a float32 record differs from
        if abs(err_now / err_prev - 1) > 1e-3:                       # the float64 energy of the same state by percent, which the rise
            print(f'energy error of the resumed state {err_now:.4e} with --compute {a.compute} (last record {err_prev:.4e})', flush=True)
        err_prev = err_now                                            # test would otherwise read as a rise of the first step
    prev = (P, key, tau, done)                                        # state at the last accepted record
    i = int(np.searchsorted(rec_tau, tau * (1 + 1e-9) + 1e-12)) if hist else 0
    while i < len(rec_tau):
        target = rec_tau[i]
        E_steps, Es_steps = RunningMean(), RunningMean()
        use_rkc = a.integrator == 'rkc' and tau > 0 and tau >= a.rkc_from * (1 - 1e-9)
        if a.integrator == 'rkc' and rkc is None:
            rkc = dict(v=None, lam=float('nan'), safety=a.rkc_safety, s=0, H=0., on=False, hfac=1.)   # hfac: macro steps x hfac
        if use_rkc and not rkc['on']:
            rkc['on'] = True
            print(f'Runge-Kutta-Chebyshev steps from tau {tau:.5g} (step {done})', flush=True)
        eta_use = eta
        if a.integrator == 'rkc' and not use_rkc and tau > 0 and target > tau * (1 + 1e-9) + 1e-12:
            F0, _ = flow(P, lr_unit, base, ref)                       # plain steps: at most --eta-stiff / (largest rate), measured here
            done += 1 + measure_stiffness(P, F0)
            eta_use = min(eta, a.eta_stiff / rkc['lam'])
        if use_rkc and target > tau * (1 + 1e-9) + 1e-12:
            nsub = max(1, math.ceil((target - tau) / (a.rkc_frac * rkc['hfac'] * target) - 1e-9))
            H = (target - tau) / nsub
            for k in range(nsub):
                F0, E = flow(P, lr_unit, base, ref)
                done += 1
                if k == 0:                                            # stiffness once per record, warm-started
                    done += measure_stiffness(P, F0)
                s = max(2, math.ceil(math.sqrt(H * rkc['lam'] * rkc['safety'] / bound + 1)))
                P = rkc_step(P, F0, H, s)
                done += s - 1
                tau += H
                rkc['s'], rkc['H'] = s, H
                E_steps.add(E)
                Es_steps.add(E)
                if time.time() - t_print > 600:
                    jax.block_until_ready(E)
                    print(f'  ... tau {tau:.5g}, {done} gradients, {(time.time() - t_print) / max(done - done_print, 1):.3f} s/gradient, '
                          f'H {H:.4g} in {s} stages, stiffness {rkc["lam"]:.4g}', flush=True)
                    t_print, done_print = time.time(), done
            tau = float(target)
        while not use_rkc and tau < target * (1 - 1e-9) - 1e-12:
            P, key, E, Es = step(P, key, eta_use * lr_unit, base, ref)
            E_steps.add(E)
            Es_steps.add(Es)
            done += 1
            tau += eta_use
            if time.time() - t_print > 600:
                jax.block_until_ready(E)
                print(f'  ... tau {tau:.5g}, step {done}, {(time.time() - t_print) / max(done - done_print, 1):.3f} s/step, eta {eta:.4g}', flush=True)
                t_print, done_print = time.time(), done
            if hist and time.time() - t_ckpt > a.ckpt_every:          # checkpoint between records (plain steps only): late in a MinSR
                jax.block_until_ready(E)                              # run the records are hours apart
                save(P, key)
                t_ckpt = time.time()
        E, var, fid, f = measure(P, base, ref, psi)
        E, var, fid = float(E), float(var), float(fid)
        err = (E - E0) / N
        if use_rkc and (not np.isfinite(E) or (err_prev is not None and err > a.rise * err_prev)):
            if rkc['safety'] > 100 * a.rkc_safety:
                print(f'energy error {err:.3e} at tau {tau:.5g} with the safety factor at its maximum: stopping', flush=True)
                P, key, tau, done = prev                              # the saved state is that of the last accepted record
                break
            last = rkc.get('rise')
            if last is not None and last[0] == target and np.isfinite(err) and abs(err / last[1] - 1) < 2e-2:
                # the same rise with a different number of stages: not an instability of the stiff modes but the error of the macro
                # step H itself (second order in H, independent of the stages; repeats agree to about 1 %): the record is redone
                # with macro steps 4 times shorter, down to --rkc-hmin
                if rkc['hfac'] > a.rkc_hmin * (1 + 1e-9):
                    rkc.update(hfac=max(rkc['hfac'] / 4, a.rkc_hmin), rise=None)
                    P, key, tau, done = prev
                    print(f'  energy error rose to {err:.3e} by tau {target:.5g} again with more stages: back to tau {tau:.5g}, '
                          f'macro steps x{rkc["hfac"]:.3g}', flush=True)
                    continue
                print(f'energy error rose to {err:.3e} by tau {target:.5g} again, with the shortest macro steps too: stopping', flush=True)
                P, key, tau, done = prev                              # checkpoint = last accepted record, not the risen state:
                break                                                 # a --resume (e.g. --compute f64) continues the run from there
            rkc['rise'] = (target, err)
            P, key, tau, done = prev
            rkc.update(safety=1.5 * rkc['safety'], v=None)
            print(f'  energy error rose to {err:.3e} by tau {target:.5g}: back to tau {tau:.5g}, safety factor {rkc["safety"]:.3g}', flush=True)
            continue
        if not np.isfinite(E) or (err_prev is not None and err > a.rise * err_prev):
            if eta <= a.eta_min:
                print(f'energy error {err:.3e} at tau {tau:.5g} with eta at its minimum: stopping', flush=True)
                P, key, tau, done = prev                              # the saved state is that of the last accepted record
                break
            P, key, tau, done = prev
            eta /= 2
            since_change = -a.records_per_decade // a.grow_per_decade
            print(f'  energy error rose to {err:.3e} by tau {target:.5g}: back to tau {tau:.5g}, eta halved to {eta:.4g}', flush=True)
            continue
        row = dict(step=done, tau=tau, eta=eta, E=E, energy_error=err, infidelity=1 - fid, vscore=N * var / E**2, variance=var,
                   E_mean=E_steps.value(E), E_sample_mean=Es_steps.value(E),
                   time=t_off + time.time() - t0, **movement(P), stages=rkc['s'] if use_rkc else 0,
                   stiffness=rkc['lam'] if rkc else float('nan'), macro_step=rkc['H'] if use_rkc else eta_use)
        hist.append(row)
        if (len(hist) - 1) % every == 0 or i == len(rec_tau) - 1:
            f_rec.append(np.asarray(f))
            f_tau.append(tau)
        err_prev, prev = err, (P, key, tau, done)
        if rkc is not None and rkc['hfac'] < 1:                       # shortened macro steps grow back by sqrt(2) per accepted record
            rkc['hfac'] = min(1., rkc['hfac'] * 2**0.5)
        since_change += 1
        if since_change >= a.records_per_decade // a.grow_per_decade and eta < a.eta_max and not use_rkc:
            eta = min(eta * grow, a.eta_max)
            since_change = 0
        if len(hist) % 5 == 1 or i == len(rec_tau) - 1:
            mv = ' '.join(f'{k[3:]}:{v:.3f}' for k, v in row.items() if k.startswith('mv_'))
            how = f'H {rkc["H"]:.4g} stages {rkc["s"]} stiffness {rkc["lam"]:.4g}' if use_rkc else f'eta {eta_use:.4g}' + (f' stiffness {rkc["lam"]:.4g}' if rkc else '')
            print(f'step {done:8d} tau {tau:10.4g}: E err/site {err:.4e} infid {row["infidelity"]:.3e} vscore {row["vscore"]:.3e} {how} '
                  f'moved {mv} [{row["time"]:.0f}s]', flush=True)
        if a.params_per_decade and target > 0 and abs(np.log10(target) * a.params_per_decade - round(np.log10(target) * a.params_per_decade)) < 1e-6:
            write_state(data / problem / f'{name}_params_tau{target:.5g}.npz', P, key)       # named by the grid point; the exact tau is inside
        if time.time() - t_ckpt > a.ckpt_every or i == len(rec_tau) - 1:
            save(P, key)
            t_ckpt = time.time()
        if err < a.floor:
            print(f'energy error per site {err:.2e} below the floor {a.floor:.0e}: stopping', flush=True)
            break
        if a.wall and time.time() - t_start > a.wall:
            print('wall-time limit reached', flush=True)
            break
        i += 1
    if hist:
        save(P, key)
    print(f'done: {len(hist)} records, {time.time() - t0:.0f}s', flush=True)


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='tfim', choices=models.MODELS)
    ap.add_argument('--N', type=int, default=16)
    ap.add_argument('--par', type=float, required=True, help='coupling J')
    ap.add_argument('--kern', default='h4_poly3_relu', help='architecture, named as its infinite-width kernel (lazynqs.kernel)')
    ap.add_argument('--C', type=int, default=256, help='channels per site (LCN)')
    ap.add_argument('--arch', default='lcn', choices=('lcn', 'mlp'))
    ap.add_argument('--optimizer', default='gd', choices=('gd', 'minsr'), help='gd: (stochastic) gradient descent; minsr: MinSR on --ns samples')
    ap.add_argument('--minsr-lambda', type=float, default=1e-4, help='MinSR: diagonal shift of Obar Obar^T')
    ap.add_argument('--group', type=int, default=0, help='LCN: k > 0 gives the grouped sparse network (GroupedLCN, C-to-C maps in groups of k '
                    'channels); run names <kern>_C<C>k<k>_...')
    ap.add_argument('--width', type=int, default=4096, help='hidden width (MLP)')
    ap.add_argument('--data', default='', help='output folder (default: runs/<model group>/networks)')
    ap.add_argument('--mode', default='learn', choices=('learn', 'linearised'))
    ap.add_argument('--gamma0', type=float, default=1.0, help='1: mean field; 1/sqrt(N C): NTK parametrisation')
    ap.add_argument('--ns', type=int, default=1024, help='samples per step (0: exact gradient)')
    ap.add_argument('--om-max', type=float, required=True, help='top rate of the infinite-width kernel (time unit)')
    ap.add_argument('--eta', type=float, default=1e-6, help='initial step in units of 1/omega_max')
    ap.add_argument('--eta-max', type=float, default=0.2)
    ap.add_argument('--eta-min', type=float, default=1e-9)
    ap.add_argument('--rise', type=float, default=1.05)
    ap.add_argument('--grow-per-decade', type=int, default=2)
    ap.add_argument('--integrator', default='euler', choices=('euler', 'rkc'), help='plain steps, or Runge-Kutta-Chebyshev steps (--ns 0)')
    ap.add_argument('--eta-stiff', type=float, default=1., help='with --integrator rkc: plain steps before --rkc-from are at most this / (largest rate); 2 is the stability limit')
    ap.add_argument('--rkc-from', type=float, default=1., help='tau from which the Runge-Kutta-Chebyshev steps are used')
    ap.add_argument('--rkc-frac', type=float, default=0.06, help='largest Runge-Kutta-Chebyshev step as a fraction of tau')
    ap.add_argument('--rkc-safety', type=float, default=1.3, help='factor on the measured stiffness')
    ap.add_argument('--rkc-damping', type=float, default=2. / 13, help='damping of the scheme (standard 2/13; larger damps the stiff modes more, see rkc_bound)')
    ap.add_argument('--rkc-power', type=int, default=3, help='power iterations per record (ten times as many at the start)')
    ap.add_argument('--rkc-hmin', type=float, default=1. / 64, help='shortest macro step, as a fraction of --rkc-frac, after rises that '
                    'repeat with more stages')
    ap.add_argument('--rkc-eps', type=float, default=3e-5, help='parameter displacement of the power iteration, relative to |theta|')
    ap.add_argument('--tau-min', type=float, default=1e-4, help='first record')
    ap.add_argument('--tau-max', type=float, default=1e5)
    ap.add_argument('--floor', type=float, default=1e-12, help='stop below this energy error per site')
    ap.add_argument('--records-per-decade', type=int, default=20)
    ap.add_argument('--f-per-decade', type=int, default=5)
    ap.add_argument('--params-per-decade', type=int, default=0, help='saved parameter states per decade of tau (0: none)')
    ap.add_argument('--start-from', default='', help='state file (checkpoint or parameter state of another run) to start from')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--compute', default='f32', choices=('f32', 'f64'))
    ap.add_argument('--chunk', type=int, default=32768)
    ap.add_argument('--ckpt-every', type=float, default=1800.)
    ap.add_argument('--wall', type=float, default=0., help='stop after this many seconds (0: no limit)')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--tag', default='', help='run name (default: from the settings, see above)')
    return ap


def main(argv=None):
    run(parser().parse_args(argv))


if __name__ == '__main__':
    main()
