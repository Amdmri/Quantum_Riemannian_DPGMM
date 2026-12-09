"""
Amortized variational posterior q_phi(z_n | x_n) for the Kurihara VDPGM, produced by a
simulated parameterized quantum circuit (PQC) followed by a classical linear head.

This replaces ONLY the closed-form E-step  q(z) = softmax(log_lambda).  The M-step (closed
form, or closed form + Riemannian SPD refinement), the stick-breaking / alpha updates, the
KD-tree and the greedy splitting are unchanged.

Model  (Sec. "Quantum Variational Posterior")
---------------------------------------------
    x_tilde = minmax(x[:Q]) in [0,1]^Q        first Q coordinates (= first Q PCA components)
    |psi_0> = (x) RX(angle_scale * x_tilde_j)|0>             angle embedding, Q qubits
    |psi>   = U_phi |psi_0>,  U_phi = prod_l [CNOT ring] [(x)_j RX(phi_lj)]
                                                             (BasicEntanglerLayers)
    e_nj    = <psi| Z_j |psi>  in [-1, 1]                    Q Pauli-Z expectations
    s_n     = W e_n + b,   r_n = softmax(s_n)                classical head, K outputs

    trainable parameters: phi (L*Q) + W (K x Q) + b (K)  =  L*Q + (Q+1) K

The circuit is simulated exactly as a 2^Q state vector in PyTorch (U_phi is a 2^Q x 2^Q
matrix that does not depend on the data, so one forward pass is a single matrix product).
Gradients come from autograd; they equal the parameter-shift gradients of the circuit.
Optional shot noise: opts['quantum']['shots'] > 0 replaces each <Z_j> by a binomial estimate
(straight-through gradient).

Baselines with the SAME head and the SAME Q input features (opts['quantum']['kind']):
    'pqc'    : the quantum circuit above
    'mlp'    : e_n = tanh(A x_tilde_n + c),  A in R^{QxQ}      (classical nonlinear encoder)
    'linear' : e_n = 2 x_tilde_n - 1                           (no encoder, softmax regression)

E-step = fitting the posterior
------------------------------
With q(V), q(alpha), q(mu, Lambda) fixed, the terms of the free energy that depend on q(z) are
    F(q) = F*  +  sum_a N_a KL( q_a || r*_a ),     r*_a = softmax(log_lambda_a)
(F* = Kurihara's collapsed free energy = value at the closed-form optimum; this is Remark (ii)
of the paper).  The E-step minimises sum_a N_a KL(q_phi(.|x_a) || r*_a) over (phi, W, b) with
Adam.  phi is warm-started from the previous E-step; (W, b) are initialised by a weighted
least-squares fit of s_a to log r*_a, which makes changes of K (birth / death / sort / split)
trivial: no rows of (W, b) have to be carried along with the components.

Rows a are data points (no KD-tree) or KD-tree nodes (all points of node a share q_a; the
circuit input of a node is the node mean).

Responsibility floor
--------------------
A softmax output is never exactly 0, while Kurihara's VDP bookkeeping relies on exact zeros:
a new component is born whenever the empty buffer column receives mass > 1e-20, and a
component dies only when its mass is < 1e-10.  With an amortized posterior the buffer would
receive ~1e-11 in every iteration and K would grow without bound.  Therefore entries of q
below q_floor (default 1e-6) are set to 0 and each row is renormalised.  The free energy is
always evaluated for this (floored) q, so it remains the exact bound of the posterior used.

Reported free energy
--------------------
QuantumHelperMixin.mk_free_energy returns  F* + sum_a N_a KL(q_a || r*_a), i.e. the free energy
of the posterior that is actually used, so values are directly comparable with the closed-form
E-step (where the KL term is zero).  The Riemannian M-step still minimises the collapsed F*
(see RiemannianSPD.VariationalSPDRefiner), via helper.mk_free_energy_collapsed.
"""

import math
import torch

from Q_of_Z import VDPGM_QZ


QUANTUM_DEFAULTS = dict(
    kind="pqc",            # 'pqc' | 'mlp' | 'linear'
    n_qubits=4,            # Q: number of qubits = number of input features
    n_layers=3,            # L: number of BasicEntanglerLayers
    angle_scale=math.pi,   # angle = angle_scale * x_tilde  (the paper text uses 1.0)
    shots=0,               # 0 = exact expectation values; >0 = binomial shot noise
    lr=0.05,               # Adam learning rate
    max_steps=300,         # Adam steps per E-step
    min_steps=20,
    tol=1e-6,              # stop when the relative decrease over `patience` steps < tol
    patience=20,
    ridge=1e-3,            # ridge of the least-squares head initialisation
    logr_clip=30.0,        # log r* clipped at -logr_clip for the head initialisation
    q_floor=1e-6,          # responsibilities below this are set to exactly 0 (see below)
    seed=0,
    verbose=False,
)


# ======================================================================================
#  Amortized posterior networks
# ======================================================================================
class AmortizedPosterior:
    """Encoder (PQC / MLP / identity) for the Q input features; the head is kept separately."""

    def __init__(self, kind, n_qubits, n_layers, angle_scale, shots, seed, dtype=torch.float64):
        if kind not in ("pqc", "mlp", "linear"):
            raise ValueError(f"unknown posterior kind: {kind}")
        self.kind, self.Q, self.L = kind, int(n_qubits), int(n_layers)
        self.angle_scale, self.shots = float(angle_scale), int(shots)
        self.dtype = dtype
        self.cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        self.gen = torch.Generator().manual_seed(int(seed))

        if kind == "pqc":
            d = 2 ** self.Q
            # theta ~ U(0, 2 pi), as in PennyLane's BasicEntanglerLayers examples
            self.params = [2 * math.pi * torch.rand(self.L, self.Q, generator=self.gen, dtype=dtype)]
            # sign table: Z_j eigenvalue of basis state b (qubit 0 = most significant bit)
            b = torch.arange(d)
            bits = torch.stack([(b >> (self.Q - 1 - j)) & 1 for j in range(self.Q)], 1)
            self.signs = (1 - 2 * bits).to(dtype)                       # (d, Q)
            # CNOT ring (BasicEntanglerLayers): CNOT(j, j+1 mod Q) for j = 0..Q-1
            # (for Q = 2 a single CNOT(0,1); for Q = 1 none)
            pairs = [] if self.Q == 1 else ([(0, 1)] if self.Q == 2 else
                                            [(j, (j + 1) % self.Q) for j in range(self.Q)])
            perm = torch.arange(d)                                       # state index map
            for c, t in pairs:
                cbit = (perm >> (self.Q - 1 - c)) & 1
                perm = perm ^ (cbit << (self.Q - 1 - t))
            P = torch.zeros(d, d, dtype=self.cdtype)
            P[perm, torch.arange(d)] = 1.0                               # |b> -> |perm(b)>
            self.ring = P
        elif kind == "mlp":
            A = torch.randn(self.Q, self.Q, generator=self.gen, dtype=dtype) / math.sqrt(self.Q)
            c = torch.zeros(self.Q, dtype=dtype)
            self.params = [A, c]
        else:
            self.params = []

    # number of trainable encoder parameters
    def n_params(self):
        return sum(p.numel() for p in self.params)

    def state(self):
        return [p.detach().clone() for p in self.params]

    def load(self, state):
        self.params = [p.detach().clone() for p in state]

    # ---------------------------------------------------------------- PQC pieces
    @staticmethod
    def _rx(a, cdtype):
        """RX(a) = [[cos a/2, -i sin a/2], [-i sin a/2, cos a/2]] for a tensor of angles."""
        c = torch.cos(a / 2).to(cdtype)
        s = (-1j) * torch.sin(a / 2).to(cdtype)
        return torch.stack([torch.stack([c, s], -1), torch.stack([s, c], -1)], -2)

    def _unitary(self, theta):
        d = 2 ** self.Q
        U = torch.eye(d, dtype=self.cdtype)
        for l in range(self.L):
            R = self._rx(theta[l], self.cdtype)                          # (Q, 2, 2)
            layer = R[0]
            for j in range(1, self.Q):
                layer = torch.kron(layer, R[j])
            U = self.ring @ layer @ U
        return U

    def encode_states(self, xt):
        """Product state (x)_j RX(angle_scale * xt_j)|0>,  xt: (B, Q) -> (B, 2^Q) complex."""
        a = self.angle_scale * xt
        c = torch.cos(a / 2).to(self.cdtype)
        s = (-1j) * torch.sin(a / 2).to(self.cdtype)
        v = torch.ones(xt.shape[0], 1, dtype=self.cdtype)
        for j in range(self.Q):
            qj = torch.stack([c[:, j], s[:, j]], 1)                       # (B, 2)
            v = (v.unsqueeze(2) * qj.unsqueeze(1)).reshape(xt.shape[0], -1)
        return v

    # ---------------------------------------------------------------- encoder
    def features(self, xt, psi0=None, params=None):
        """e: (B, Q).  psi0 = precomputed encode_states(xt) (pqc only)."""
        params = self.params if params is None else params
        if self.kind == "linear":
            return 2.0 * xt - 1.0
        if self.kind == "mlp":
            A, c = params
            return torch.tanh(xt @ A.T + c)
        if psi0 is None:
            psi0 = self.encode_states(xt)
        U = self._unitary(params[0])
        psi = psi0 @ U.T
        prob = psi.real ** 2 + psi.imag ** 2                              # (B, 2^Q)
        e = prob @ self.signs                                             # (B, Q)
        if self.shots > 0:
            p1 = ((1.0 + e.detach()) / 2).clamp(0.0, 1.0)
            k = torch.binomial(torch.full_like(p1, float(self.shots)), p1, generator=self.gen)
            e_hat = 2.0 * k / self.shots - 1.0
            e = e + (e_hat - e).detach()                                  # straight-through
        return e


# ======================================================================================
#  E-step: fitting / evaluating the amortized posterior
# ======================================================================================
class QuantumEStep:
    def __init__(self, dtype=torch.float64):
        self.dtype = dtype
        self.cfg = dict(QUANTUM_DEFAULTS)
        self.net = None
        self.W = None
        self.b = None
        self.x_min = None
        self.x_rng = None
        self._cache_ll = None
        self._cache_ver = None
        self._cache_q = None
        self.last_info = {}
        self.n_fits = 0
        self.fit_time = 0.0

    # ---------------------------------------------------------------- setup
    def reset(self, given_data, opts):
        """Called once at the start of Main.vdpgm: options, feature scaling, fresh parameters."""
        self.cfg = dict(QUANTUM_DEFAULTS)
        self.cfg.update(opts.get("quantum", {}) or {})
        if "seed" not in (opts.get("quantum", {}) or {}) and "seed" in opts:
            self.cfg["seed"] = int(opts["seed"])
        Q = int(self.cfg["n_qubits"])
        X = given_data.to(self.dtype)                         # (D, N)
        Xq = self._pad(X.T, Q)                                # (N, Q)
        self.x_min = Xq.min(0).values
        rng = Xq.max(0).values - self.x_min
        self.x_rng = torch.where(rng > 0, rng, torch.ones_like(rng))
        c = self.cfg
        self.net = AmortizedPosterior(c["kind"], Q, c["n_layers"], c["angle_scale"],
                                      c["shots"], c["seed"], self.dtype)
        self.W, self.b = None, None
        self._cache_ll = self._cache_q = None
        self.n_fits, self.fit_time = 0, 0.0

    @staticmethod
    def _pad(X, Q):
        """(B, D) -> first Q columns, zero-padded if D < Q."""
        B, D = X.shape
        if D >= Q:
            return X[:, :Q]
        return torch.cat([X, torch.zeros(B, Q - D, dtype=X.dtype)], 1)

    def n_params(self, K):
        return self.net.n_params() + (self.net.Q + 1) * K

    # ---------------------------------------------------------------- rows of a call
    def _rows(self, data, opts):
        if opts.get("use_kd_tree", False):
            nodes = data["kdtree"]
            X = torch.stack([n["mean"] for n in nodes], 0).to(self.dtype)       # (A, D)
            Na = torch.tensor([float(n["N"]) for n in nodes], dtype=self.dtype)
        else:
            X = data["given_data"].T.to(self.dtype)                             # (N, D)
            Na = torch.ones(X.shape[0], dtype=self.dtype)
        Q = self.net.Q
        xt = ((self._pad(X, Q) - self.x_min) / self.x_rng).clamp(0.0, 1.0)
        return xt, Na

    # ---------------------------------------------------------------- state save / restore
    def get_state(self):
        return dict(enc=self.net.state(),
                    W=None if self.W is None else self.W.clone(),
                    b=None if self.b is None else self.b.clone())

    def set_state(self, st):
        self.net.load(st["enc"])
        self.W = None if st["W"] is None else st["W"].clone()
        self.b = None if st["b"] is None else st["b"].clone()
        self._cache_ll = self._cache_q = None

    def _floor(self, q):
        f = float(self.cfg.get("q_floor", 0.0))
        if f <= 0:
            return q
        q = torch.where(q < f, torch.zeros_like(q), q)
        return q / q.sum(1, keepdim=True)

    # ---------------------------------------------------------------- objective
    @staticmethod
    def _kl_rows(log_q, log_rstar):
        """sum_k q (log q - log r*) per row; 0 log 0 = 0."""
        q = log_q.exp()
        t = torch.where(q > 0, q * (log_q - log_rstar), torch.zeros_like(q))
        return torch.sum(t, 1)

    def _init_head(self, e, Na, log_rstar):
        """Weighted ridge regression of log r* (clipped) on [e, 1]."""
        T = log_rstar.clamp(min=-float(self.cfg["logr_clip"]))
        T = T - T.mean(1, keepdim=True)
        E = torch.cat([e, torch.ones(e.shape[0], 1, dtype=e.dtype)], 1)  # (A, Q+1)
        R = float(self.cfg["ridge"]) * torch.eye(E.shape[1], dtype=e.dtype)
        R[-1, -1] = 0.0
        G = E.T @ (Na.unsqueeze(1) * E) + R
        beta = torch.linalg.solve(G + 1e-12 * torch.eye(G.shape[0], dtype=e.dtype),
                                  E.T @ (Na.unsqueeze(1) * T))           # (Q+1, K)
        return beta[:-1].T.contiguous(), beta[-1].contiguous()          # W (K,Q), b (K)

    # ---------------------------------------------------------------- fit (= E-step)
    def fit(self, data, log_lambda, opts):
        """Fit (phi, W, b) to the target r* = softmax(log_lambda); return q (rows, K)."""
        if (self._cache_ll is not None and log_lambda is self._cache_ll
                and log_lambda._version == self._cache_ver):
            return self._cache_q
        import time
        t0 = time.time()
        cfg = self.cfg
        ll = log_lambda.detach().to(self.dtype)
        log_rstar = ll - torch.logsumexp(ll, 1, keepdim=True)
        xt, Na = self._rows(data, opts)
        Ntot = float(Na.sum())
        psi0 = self.net.encode_states(xt) if self.net.kind == "pqc" else None
        K = ll.shape[1]

        enc = [p.detach().clone().requires_grad_(True) for p in self.net.params]
        with torch.no_grad():
            e0 = self.net.features(xt, psi0, enc)
            W0, b0 = self._init_head(e0, Na, log_rstar)
            # keep the previous head instead if it fits better (same K only)
            if self.W is not None and self.W.shape[0] == K:
                f_new = float(Na @ self._kl_rows(torch.log_softmax(e0 @ W0.T + b0, 1), log_rstar))
                f_old = float(Na @ self._kl_rows(torch.log_softmax(e0 @ self.W.T + self.b, 1),
                                                 log_rstar))
                if f_old < f_new:
                    W0, b0 = self.W.clone(), self.b.clone()
        W = W0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        params = enc + [W, b]
        opt = torch.optim.Adam(params, lr=float(cfg["lr"]))

        def loss_fn():
            e = self.net.features(xt, psi0, enc)
            log_q = torch.log_softmax(e @ W.T + b, 1)
            return torch.dot(Na, self._kl_rows(log_q, log_rstar)) / Ntot

        best_f, best = float("inf"), None
        hist = []
        steps = 0
        for steps in range(1, int(cfg["max_steps"]) + 1):
            opt.zero_grad()
            f = loss_fn()
            fv = float(f.detach())
            if fv < best_f:
                best_f = fv
                best = [p.detach().clone() for p in params]
            hist.append(fv)
            f.backward()
            opt.step()
            P = int(cfg["patience"])
            if steps >= max(int(cfg["min_steps"]), P + 1):
                old = hist[-P - 1]
                if old - fv <= float(cfg["tol"]) * max(1.0, abs(old)):
                    break
        with torch.no_grad():
            f_last = float(loss_fn())
            if f_last < best_f:
                best_f, best = f_last, [p.detach().clone() for p in params]
            n_enc = len(enc)
            self.net.load(best[:n_enc])
            self.W, self.b = best[n_enc].clone(), best[n_enc + 1].clone()
            e = self.net.features(xt, psi0)
            q = self._floor(torch.softmax(e @ self.W.T + self.b, 1))
            log_q = torch.log(q.clamp(min=1e-300))
            gap = float(Na @ self._kl_rows(log_q, log_rstar))

        self.last_info = dict(steps=steps, gap=gap, gap_per_point=gap / Ntot, rows=xt.shape[0], K=K)
        self.n_fits += 1
        self.fit_time += time.time() - t0
        if cfg["verbose"]:
            print(f"    [{self.net.kind}] E-step fit: rows={xt.shape[0]} K={K} steps={steps} "
                  f"gap sum N KL = {gap:.4f}")
        self._cache_ll, self._cache_ver, self._cache_q = log_lambda, log_lambda._version, q
        return q

    # ---------------------------------------------------------------- predict (amortized)
    def predict(self, data, opts, K=None):
        """q for new rows with the current (phi, W, b); None if no head of size K exists."""
        if self.W is None or (K is not None and self.W.shape[0] != K):
            return None
        xt, _ = self._rows(data, opts)
        with torch.no_grad():
            e = self.net.features(xt)
            return self._floor(torch.softmax(e @ self.W.T + self.b, 1))

    def predict_points(self, X):
        """Amortized q(z|x) for raw points X (D, N) with the final parameters."""
        if self.W is None:
            return None
        Q = self.net.Q
        xt = ((self._pad(X.T.to(self.dtype), Q) - self.x_min) / self.x_rng).clamp(0.0, 1.0)
        with torch.no_grad():
            e = self.net.features(xt)
            return self._floor(torch.softmax(e @ self.W.T + self.b, 1))


# ======================================================================================
#  E-step class used by VDPGMUtils  (drop-in replacement of VDPGM_QZ)
# ======================================================================================
class QuantumQZ(VDPGM_QZ):

    def __init__(self, helper, estep, kd_tree=None, device=None, dtype=torch.float64, eps=1e-12):
        super().__init__(helper, kd_tree=kd_tree, device=device, dtype=dtype, eps=eps)
        self.estep = estep

    def mk_q_of_z(self, data, hp_posterior, hp_prior, opts, log_lambda=None):
        if log_lambda is None:
            log_lambda = self.helper.mk_log_lambda(data, hp_posterior, hp_prior, opts)
        q_of_z = self.estep.fit(data, log_lambda, opts)
        if opts["weight"] != 1:
            weight = opts["weight"]
            if isinstance(weight, torch.Tensor):
                weight = weight.to(q_of_z.device).unsqueeze(1)
            else:
                weight = torch.tensor(weight, device=q_of_z.device).unsqueeze(1)
            q_of_z = q_of_z * weight
        return q_of_z, data, log_lambda

    def predict_q_of_z(self, data, hp_posterior, hp_prior, opts):
        """Amortized prediction for new rows (KD-tree children); fit only if no head exists."""
        K = hp_posterior["eta"].shape[0]
        q = self.estep.predict(data, opts, K)
        if q is None:
            return self.mk_q_of_z(data, hp_posterior, hp_prior, opts)
        return q, data, None

    def get_state(self):
        return self.estep.get_state()

    def set_state(self, st):
        self.estep.set_state(st)


# ======================================================================================
#  Free energy of the amortized posterior
# ======================================================================================
class QuantumHelperMixin:
    """
    Put in front of Helper / RiemannianHelper:
        mk_free_energy            -> F* + sum_a N_a KL(q_a || r*_a)   (bound of the used q)
        mk_free_energy_collapsed  -> F*  (Kurihara; used by the Riemannian refiner)
    """
    estep = None

    def mk_free_energy_collapsed(self, data, hp_posterior, hp_prior, opts, fc=None, log_lambda=None):
        return super().mk_free_energy(data, hp_posterior, hp_prior, opts, fc, log_lambda)

    def mk_free_energy(self, data, hp_posterior, hp_prior, opts, fc=None, log_lambda=None):
        F_star, log_lambda = super().mk_free_energy(data, hp_posterior, hp_prior, opts, fc, log_lambda)
        q = self.estep.fit(data, log_lambda, opts)
        ll = log_lambda.detach()
        log_rstar = ll - torch.logsumexp(ll, 1, keepdim=True)
        if opts.get("use_kd_tree", False):
            Na = torch.tensor([float(n["N"]) for n in data["kdtree"]], dtype=ll.dtype)
        else:
            Na = torch.ones(ll.shape[0], dtype=ll.dtype)
        log_q = torch.log(q.clamp(min=1e-300))
        gap = torch.dot(Na, QuantumEStep._kl_rows(log_q, log_rstar))
        return F_star + gap, log_lambda


def make_quantum_helper(base_cls, estep, **kwargs):
    """Instance of a class (QuantumHelperMixin, base_cls) bound to `estep`."""
    cls = type("Quantum" + base_cls.__name__, (QuantumHelperMixin, base_cls), {})
    h = cls(**kwargs)
    h.estep = estep
    return h
