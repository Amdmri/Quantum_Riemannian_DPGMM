"""
Riemannian optimisation on the manifold of SPD matrices (Hosseini & Sra 2015/2020)
used to refine the cluster parameters of a Kurihara-style variational DP-GMM.

Contents
--------
SPDManifold          batched product manifold  (P^{n})^K  with the affine-invariant metric
                     (Table 1 of Hosseini & Sra 2020): metric, Riemannian gradient,
                     exponential map, parallel transport.
RiemannianLBFGS      Riemannian L-BFGS (Alg. 3) with a strong-Wolfe line search
                     (Alg. 4-5) and the initial step-length rule of eq. (32).
                     Uses the *standard* BFGS two-loop recursion (the update printed in
                     Alg. 3 / MixEst's desc_dir_cal.m does not satisfy the secant equation).
RiemannianSGD        Riemannian SGD (Alg. 2) with exponentially decaying step size.
VariationalSPDRefiner
                     Builds the collapsed variational free energy F*(S_1..S_K) of the
                     VDPGM (q(z) optimised out, q(V), eta, xi fixed) in the reformulated
                     parameters  S_c = [[Sigma_c + m_c m_c^T, m_c], [m_c^T, 1]],
                     Sigma_c = B_c / eta_c, and minimises it over S_c in SPD(D+1).

Mathematical summary (see the answer in the chat for the derivation)
---------------------------------------------------------------------
Kurihara's q(mu_c, Lambda_c) = NW(m_c, xi_c, eta_c, B_c).  The variational free energy
with q(z) optimised out is (exactly what Helper.mk_free_energy returns)

    F* = KL(q(V)||p(V)) + sum_c fc_c(m_c, B_c) - sum_a N_a log sum_c exp(log_lambda_ac)

log_lambda_ac = E[log pi_c] + E_q[log N(x_a | mu_c, Lambda_c)], and with
Sigma_c = B_c / eta_c and y = [x; 1]:

    E_q[log N] = { -1/2 logdet S_c - 1/2 E_a[y^T S_c^{-1} y] + 1/2 }      <- Hosseini-Sra form
                 - D/2 log eta_c + 1/2 psi_sum_c - D/2 log pi - D/(2 xi_c)

which equals Kurihara's expression exactly when s_c = S_c[D, D] = 1 (Theorem 1), and its
s-dependent part  -1/2 (log s + 1/s)  is maximised at s = 1 for every component, so the
optimum is faithful.  fc_c is Kurihara's KL(q(mu,Lambda)||p(mu,Lambda)) evaluated at
m_c = t(S_c), B_c = eta_c * U(S_c)  (block decomposition of Theorem 1), so F* is the
*same* free energy as the original code, and every refinement step decreases it.
"""

import math
import torch


# ======================================================================================
#  SPD manifold  (batched: X has shape (K, n, n))
# ======================================================================================
class SPDManifold:
    """Product of K copies of the SPD manifold with the affine-invariant metric."""

    @staticmethod
    def sym(A):
        return 0.5 * (A + A.transpose(-1, -2))

    @staticmethod
    def _eig_fun(X, fun):
        w, V = torch.linalg.eigh(SPDManifold.sym(X))
        return (V * fun(w).unsqueeze(-2)) @ V.transpose(-1, -2)

    def sqrt_and_isqrt(self, X):
        w, V = torch.linalg.eigh(self.sym(X))
        w = torch.clamp(w, min=torch.finfo(X.dtype).tiny)
        sw = torch.sqrt(w)
        P = (V * sw.unsqueeze(-2)) @ V.transpose(-1, -2)
        Pi = (V * (1.0 / sw).unsqueeze(-2)) @ V.transpose(-1, -2)
        return P, Pi

    # g_X(U, V) = sum_k tr(X_k^{-1} U_k X_k^{-1} V_k)
    def inner(self, X, U, V):
        A = torch.linalg.solve(X, U)
        B = torch.linalg.solve(X, V)
        return torch.sum(A * B.transpose(-1, -2))

    def norm(self, X, U):
        return torch.sqrt(torch.clamp(self.inner(X, U, U), min=0.0))

    # grad f(X) = X sym(G) X      (Table 1)
    def egrad2rgrad(self, X, G):
        return X @ self.sym(G) @ X

    # Exp_X(xi) = X^{1/2} expm(X^{-1/2} xi X^{-1/2}) X^{1/2}   (== X expm(X^{-1} xi))
    def exp(self, X, xi):
        P, Pi = self.sqrt_and_isqrt(X)
        M = self.sym(Pi @ xi @ Pi)
        return self.sym(P @ self._eig_fun(M, torch.exp) @ P)

    # Parallel transport X -> Y along the geodesic:  E xi E^T,  E = (Y X^{-1})^{1/2}
    #                                              = P (P^{-1} Y P^{-1})^{1/2} P^{-1}
    def transport_operator(self, X, Y):
        P, Pi = self.sqrt_and_isqrt(X)
        M = self.sym(Pi @ Y @ Pi)
        return P @ self._eig_fun(M, torch.sqrt) @ Pi

    @staticmethod
    def apply_transport(E, xi):
        return E @ xi @ E.transpose(-1, -2)


# ======================================================================================
#  Riemannian L-BFGS with strong-Wolfe line search
# ======================================================================================
class RiemannianLBFGS:
    """
    Minimise f over (P^n)^K.  `fun(X)` must return (f(X) as float tensor, Euclidean grad).
    """

    def __init__(self, manifold=None, memory=10, max_iter=20, tol_grad=1e-6, tol_f=1e-9,
                 c1=1e-4, c2=0.9, max_ls=20, verbose=False):
        self.M = manifold if manifold is not None else SPDManifold()
        self.memory = memory
        self.max_iter = max_iter
        self.tol_grad = tol_grad
        self.tol_f = tol_f
        self.c1, self.c2 = c1, c2
        self.max_ls = max_ls
        self.verbose = verbose

    # ---------------------------------------------------------------- line search
    def _phi(self, fun, X, xi, alpha):
        Y = self.M.exp(X, alpha * xi)
        f, eg = fun(Y)
        g = self.M.egrad2rgrad(Y, eg)
        E = self.M.transport_operator(X, Y)
        xi_t = self.M.apply_transport(E, xi)          # velocity of the geodesic at Y
        dphi = self.M.inner(Y, g, xi_t)
        return dict(alpha=alpha, f=f, df=dphi, Y=Y, g=g, E=E)

    @staticmethod
    def _interp(a_lo, f_lo, d_lo, a_hi, f_hi, d_hi):
        """Cubic interpolation minimiser, safeguarded to the inner 80% of the bracket."""
        lo, hi = min(a_lo, a_hi), max(a_lo, a_hi)
        try:
            d1 = d_lo + d_hi - 3.0 * (f_lo - f_hi) / (a_lo - a_hi)
            rad = d1 * d1 - d_lo * d_hi
            if rad >= 0:
                d2 = math.copysign(math.sqrt(rad), a_hi - a_lo)
                a = a_hi - (a_hi - a_lo) * (d_hi + d2 - d1) / (d_hi - d_lo + 2.0 * d2)
                if lo + 0.1 * (hi - lo) <= a <= hi - 0.1 * (hi - lo):
                    return a
        except (ZeroDivisionError, ValueError):
            pass
        return 0.5 * (lo + hi)

    def _line_search(self, fun, X, f0, df0, xi, alpha1):
        """Strong Wolfe (Nocedal & Wright Alg. 3.5/3.6) along the geodesic Exp_X(alpha xi)."""
        c1, c2 = self.c1, self.c2
        prev = dict(alpha=0.0, f=f0, df=df0)
        best = None
        alpha = alpha1
        n_eval = 0
        for i in range(self.max_ls):
            cur = self._phi(fun, X, xi, alpha)
            n_eval += 1
            if not math.isfinite(cur["f"]):
                alpha *= 0.1
                continue
            if cur["f"] <= f0 + c1 * alpha * df0 and (best is None or cur["f"] < best["f"]):
                best = cur
            if cur["f"] > f0 + c1 * alpha * df0 or (i > 0 and cur["f"] >= prev["f"]):
                return self._zoom(fun, X, f0, df0, xi, prev, cur, best, n_eval)
            if abs(cur["df"]) <= -c2 * df0:
                return cur, n_eval
            if cur["df"] >= 0:
                return self._zoom(fun, X, f0, df0, xi, cur, prev, best, n_eval)
            prev = cur
            alpha = min(alpha * 4.0, 1e3)
        return best, n_eval

    def _zoom(self, fun, X, f0, df0, xi, lo, hi, best, n_eval):
        c1, c2 = self.c1, self.c2
        while n_eval < self.max_ls:
            a = self._interp(lo["alpha"], lo["f"], lo["df"], hi["alpha"], hi["f"], hi["df"])
            cur = self._phi(fun, X, xi, a)
            n_eval += 1
            if not math.isfinite(cur["f"]):
                hi = cur | dict(f=float("inf"))
                continue
            if cur["f"] <= f0 + c1 * a * df0 and (best is None or cur["f"] < best["f"]):
                best = cur
            if cur["f"] > f0 + c1 * a * df0 or cur["f"] >= lo["f"]:
                hi = cur
            else:
                if abs(cur["df"]) <= -c2 * df0:
                    return cur, n_eval
                if cur["df"] * (hi["alpha"] - lo["alpha"]) >= 0:
                    hi = lo
                lo = cur
            if abs(hi["alpha"] - lo["alpha"]) < 1e-12:
                break
        return best, n_eval          # best Armijo point (or None -> no progress)

    # ---------------------------------------------------------------- two-loop recursion
    def _direction(self, X, g, S_list, Y_list, rho_list):
        q = g.clone()
        alphas = []
        for s, y, rho in zip(reversed(S_list), reversed(Y_list), reversed(rho_list)):
            a = rho * self.M.inner(X, s, q)
            alphas.append(a)
            q = q - a * y
        if S_list:
            s, y = S_list[-1], Y_list[-1]
            gamma = self.M.inner(X, s, y) / self.M.inner(X, y, y)
        else:
            gamma = 1.0 / max(self.M.norm(X, g).item(), 1e-300)
        r = gamma * q
        for (s, y, rho), a in zip(zip(S_list, Y_list, rho_list), reversed(alphas)):
            b = rho * self.M.inner(X, y, r)
            r = r + (a - b) * s
        return -r

    # ---------------------------------------------------------------- main loop
    def minimize(self, fun, X0):
        X = X0.clone()
        f, eg = fun(X)
        g = self.M.egrad2rgrad(X, eg)
        S_list, Y_list, rho_list = [], [], []
        f_prev, df_prev = None, None
        history = [float(f)]
        n_eval_total = 1

        for it in range(self.max_iter):
            gnorm = self.M.norm(X, g).item()
            if gnorm < self.tol_grad:
                break
            xi = self._direction(X, g, S_list, Y_list, rho_list)
            df0 = self.M.inner(X, g, xi).item()
            if df0 >= 0:                                    # safeguard: restart
                S_list, Y_list, rho_list = [], [], []
                xi = -g / gnorm
                df0 = self.M.inner(X, g, xi).item()

            # initial step length, eq. (32): alpha1 = 2 (f_t - f_{t-1}) / Df(x_t) xi_t
            if f_prev is None:
                alpha1 = 1.0
            else:
                alpha1 = min(1.0, 1.01 * 2.0 * (float(f) - f_prev) / df0)
                if not (alpha1 > 0 and math.isfinite(alpha1)):
                    alpha1 = 1.0

            res, n_eval = self._line_search(fun, X, float(f), df0, xi, alpha1)
            n_eval_total += n_eval
            if res is None or res["f"] >= float(f):
                break                                       # no further progress possible

            Y, f_new, g_new, E = res["Y"], res["f"], res["g"], res["E"]
            s = self.M.apply_transport(E, res["alpha"] * xi)
            y = g_new - self.M.apply_transport(E, g)
            # transport the memory to the new point (isometry -> inner products preserved)
            S_list = [self.M.apply_transport(E, v) for v in S_list]
            Y_list = [self.M.apply_transport(E, v) for v in Y_list]
            sy = self.M.inner(Y, s, y).item()
            if sy > 1e-12 * self.M.norm(Y, s).item() * self.M.norm(Y, y).item():
                S_list.append(s); Y_list.append(y); rho_list.append(1.0 / sy)
                if len(S_list) > self.memory:
                    S_list.pop(0); Y_list.pop(0); rho_list.pop(0)

            f_prev = float(f)
            X, f, g = Y, f_new, g_new
            history.append(float(f))
            if self.verbose:
                print(f"    R-LBFGS it {it+1:3d}  f = {float(f):.10g}  |grad| = {gnorm:.3e}")
            if abs(f_prev - float(f)) <= self.tol_f * max(1.0, abs(f_prev)):
                break
        return X, dict(f=float(f), history=history, n_eval=n_eval_total)


# ======================================================================================
#  Riemannian SGD  (Alg. 2, exponential map retraction, exponentially decaying step)
# ======================================================================================
class RiemannianSGD:
    def __init__(self, manifold=None, epochs=10, batch_size=None, lr=1.0, lr_final=1e-3,
                 seed=None, verbose=False):
        self.M = manifold if manifold is not None else SPDManifold()
        self.epochs, self.batch_size = epochs, batch_size
        self.lr, self.lr_final = lr, lr_final
        self.seed, self.verbose = seed, verbose

    def minimize(self, batch_fun, full_fun, X0, n_rows):
        """batch_fun(X, idx) -> (unbiased estimate of f, egrad); full_fun(X) -> (f, egrad)."""
        X = X0.clone()
        bs = self.batch_size or max(1, n_rows // 20)
        n_batches = max(1, math.ceil(n_rows / bs))
        total = self.epochs * n_batches
        decay = (self.lr_final / self.lr) ** (1.0 / max(total - 1, 1))
        gen = torch.Generator().manual_seed(self.seed) if self.seed is not None else None
        f_start = float(full_fun(X)[0])
        X_best, f_best = X.clone(), f_start
        step = 0
        for ep in range(self.epochs):
            perm = torch.randperm(n_rows, generator=gen)
            for b in range(n_batches):
                idx = perm[b * bs:(b + 1) * bs]
                if idx.numel() == 0:
                    continue
                _, eg = batch_fun(X, idx)
                g = self.M.egrad2rgrad(X, eg)
                X = self.M.exp(X, -(self.lr * decay ** step) * g)
                step += 1
            f_ep = float(full_fun(X)[0])
            if self.verbose:
                print(f"    R-SGD epoch {ep+1:3d}  f = {f_ep:.10g}")
            if f_ep < f_best:
                X_best, f_best = X.clone(), f_ep
        # keep the bound monotone: never return a point worse than the start
        return X_best, dict(f=f_best, f_start=f_start)


# ======================================================================================
#  Refinement of the NW variational parameters (m_c, B_c) of the VDPGM
# ======================================================================================
class VariationalSPDRefiner:
    """
    Given the closed-form (Kurihara) variational posterior `hp_posterior`, minimise the
    collapsed free energy F* over {m_c, B_c} (eta_c, xi_c, q(V) fixed) using the
    Hosseini-Sra reformulation  S_c = [[B_c/eta_c + m_c m_c^T, m_c], [m_c^T, 1]].
    """

    DEFAULTS = dict(enabled=True, solver="lbfgs", max_iter=20, memory=10,
                    tol_grad=1e-6, tol_f=1e-9,
                    sgd_epochs=5, sgd_batch_size=None, sgd_lr=1.0, sgd_lr_final=1e-3,
                    min_rows=2, verbose=False)

    def __init__(self, helper):
        self.helper = helper
        self.M = SPDManifold()
        self.last_info = None

    # ---------------------------------------------------------------- data statistics
    @staticmethod
    def _row_stats(data, opts):
        X = data["given_data"]
        D = X.shape[0]
        if opts.get("use_kd_tree", False):
            nodes = data["kdtree"]
            Na = torch.tensor([float(n["N"]) for n in nodes], dtype=X.dtype, device=X.device)
            Mxx = torch.stack([n["sum_xx"] for n in nodes], 0) / Na.view(-1, 1, 1)
            mu = torch.stack([n["sum_x"] for n in nodes], 0) / Na.view(-1, 1)
            A = len(nodes)
            Mrows = torch.zeros((A, D + 1, D + 1), dtype=X.dtype, device=X.device)
            Mrows[:, :D, :D] = Mxx
            Mrows[:, :D, D] = mu
            Mrows[:, D, :D] = mu
            Mrows[:, D, D] = 1.0
            return dict(kd=True, Na=Na, M=Mrows, A=A, D=D)
        N = X.shape[1]
        Y = torch.cat([X, torch.ones((1, N), dtype=X.dtype, device=X.device)], 0)
        return dict(kd=False, Na=torch.ones(N, dtype=X.dtype, device=X.device), Y=Y, A=N, D=D)

    # ---------------------------------------------------------------- pieces of F*
    @staticmethod
    def _logdet_chol(L):
        return 2.0 * torch.sum(torch.log(torch.diagonal(L, dim1=-2, dim2=-1)), -1)

    def _data_term(self, S, stats, const, idx=None):
        """-1/2 logdet S - 1/2 E_a[y^T S^{-1} y] + 1/2 + const_c   -> (A_sel, K')."""
        L = torch.linalg.cholesky(S)
        logdetS = self._logdet_chol(L)                         # (K',)
        if stats["kd"]:
            Mrows = stats["M"] if idx is None else stats["M"][idx]
            Sinv = torch.cholesky_inverse(L)
            quad = torch.einsum("kij,aij->ak", Sinv, Mrows)     # (A, K')
        else:
            Y = stats["Y"] if idx is None else stats["Y"][:, idx]
            Z = torch.linalg.solve_triangular(L, Y.unsqueeze(0).expand(S.shape[0], -1, -1),
                                              upper=False)
            quad = torch.sum(Z * Z, dim=1).transpose(0, 1)      # (A, K')
        return -0.5 * logdetS.unsqueeze(0) - 0.5 * quad + 0.5 + const.unsqueeze(0)

    def _fc(self, S, eta, xi, Nc, psi_sum, hp_prior, D):
        """Kurihara's E[log q(mu,Lambda)/p(mu,Lambda)] with m = t(S), B = eta U(S)."""
        s = S[:, D, D]
        t = S[:, :D, D] / s.unsqueeze(-1)
        U = S[:, :D, :D] - s.view(-1, 1, 1) * t.unsqueeze(-1) * t.unsqueeze(-2)
        U = self.M.sym(U)
        LU = torch.linalg.cholesky(U)
        logdetU = self._logdet_chol(LU)
        Uinv = torch.cholesky_inverse(LU)

        xi0, eta0 = hp_prior["xi0"], hp_prior["eta0"]
        m0, B0 = hp_prior["m0"], hp_prior["B0"]
        logdetB = logdetU + D * torch.log(eta)
        d = t - m0.unsqueeze(0)
        # eta * term_eta_1 = xi0 d^T U^{-1} d ;  eta * term_eta_2 = tr(U^{-1} B0) - eta D
        q1 = xi0 * torch.einsum("ki,kij,kj->k", d, Uinv, d)
        tr = torch.einsum("kij,ji->k", Uinv, B0)
        E_mean = 0.5 * D * (xi0 / xi - torch.log(xi0 / xi) - 1.0) + 0.5 * q1
        E_cov = (0.5 * eta0 * (logdetB - self.helper.detln(B0))
                 + 0.5 * Nc * psi_sum
                 + 0.5 * (tr - eta * D)
                 + self.helper.gamma_multivariate_ln(torch.as_tensor(eta0 * 0.5, dtype=S.dtype), D)
                 - self.helper.gamma_multivariate_ln(eta * 0.5, D))
        return E_mean + E_cov

    # ---------------------------------------------------------------- main entry
    def refine(self, data, hp_posterior, hp_prior, opts):
        ropts = dict(self.DEFAULTS)
        ropts.update(opts.get("riemannian", {}) or {})
        if not ropts["enabled"]:
            return hp_posterior
        if opts["algorithm"] in ("cdp", "csb"):
            return hp_posterior                     # collapsed priors: not supported

        stats = self._row_stats(data, opts)
        if stats["A"] < ropts["min_rows"]:
            return hp_posterior
        D = stats["D"]
        eta, xi, Nc = hp_posterior["eta"], hp_posterior["xi"], hp_posterior["Nc"]
        K = eta.shape[0]
        # components that are optimised (the VDP buffer = last column stays at the prior)
        opt_idx = list(range(K - 1)) if opts["algorithm"] == "vdp" else list(range(K))
        if len(opt_idx) == 0:
            return hp_posterior
        opt_idx_t = torch.tensor(opt_idx, dtype=torch.long)
        dtype = hp_posterior["m"].dtype

        with torch.no_grad():
            # psi_sum and per-component constants (identical to Helper.mk_log_lambda)
            dd = torch.arange(1, D + 1, dtype=dtype).view(D, 1)
            psi_sum = torch.sum(torch.digamma((eta.view(1, K) + 1 - dd) * 0.5), 0)
            const = (-0.5 * D * torch.log(eta) + 0.5 * psi_sum
                     - 0.5 * D * math.log(math.pi) - 0.5 * D / xi)

            # S0 from the closed-form posterior
            S0 = torch.zeros((K, D + 1, D + 1), dtype=dtype)
            for c in range(K):
                Sig = hp_posterior["B"][c] / eta[c]
                m = hp_posterior["m"][:, c]
                S0[c, :D, :D] = Sig + torch.outer(m, m)
                S0[c, :D, D] = m
                S0[c, D, :D] = m
                S0[c, D, D] = 1.0
            S0 = self.M.sym(S0)

            # fixed parts: E[log pi] (+ VDP correction) = log_lambda - data term at S0
            log_lambda0 = self.helper.mk_log_lambda(data, hp_posterior, hp_prior, opts)
            EP = log_lambda0 - self._data_term(S0, stats, const)
            fc0 = self.helper.mk_E_log_q_p_eta(data, hp_posterior, hp_prior, opts)
            # collapsed free energy F* (with the quantum E-step, helper.mk_free_energy adds
            # the amortization gap; the refiner always works on F*)
            mk_F = getattr(self.helper, "mk_free_energy_collapsed", self.helper.mk_free_energy)
            F0, _ = mk_F(data, hp_posterior, hp_prior, opts, fc0, log_lambda0)
            fixed_cols = [c for c in range(K) if c not in opt_idx]
            fc_fixed = fc0[fixed_cols].sum() if fixed_cols else torch.zeros((), dtype=dtype)
            extra = F0 - fc0.sum() + torch.dot(stats["Na"], torch.logsumexp(log_lambda0, 1))

        Ntot = float(stats["Na"].sum())
        Nsel, psel, csel = Nc[opt_idx_t], psi_sum[opt_idx_t], const[opt_idx_t]
        esel, xsel = eta[opt_idx_t], xi[opt_idx_t]

        def objective(Ssel, idx=None, scale=1.0):
            ll = log_lambda0.clone() if idx is None else log_lambda0[idx].clone()
            ep = EP if idx is None else EP[idx]
            ll[:, opt_idx_t] = ep[:, opt_idx_t] + self._data_term(Ssel, stats, csel, idx)
            Na = stats["Na"] if idx is None else stats["Na"][idx]
            F = (extra + fc_fixed
                 + self._fc(Ssel, esel, xsel, Nsel, psel, hp_prior, D).sum()
                 - scale * torch.dot(Na, torch.logsumexp(ll, 1)))
            return F / Ntot                         # per-point scale (as in the paper)

        def fun(Ssel):
            Sv = Ssel.detach().clone().requires_grad_(True)
            try:
                F = objective(Sv)
            except RuntimeError:                    # not PD (Cholesky failed)
                return float("inf"), torch.zeros_like(Ssel)
            (G,) = torch.autograd.grad(F, Sv)
            return float(F.detach()), G

        Ssel0 = S0[opt_idx_t]
        if ropts["solver"] == "sgd":
            A = stats["A"]

            def batch_fun(Ssel, idx):
                Sv = Ssel.detach().clone().requires_grad_(True)
                F = objective(Sv, idx, scale=A / idx.numel())
                (G,) = torch.autograd.grad(F, Sv)
                return float(F.detach()), G

            opt = RiemannianSGD(self.M, epochs=ropts["sgd_epochs"],
                                batch_size=ropts["sgd_batch_size"], lr=ropts["sgd_lr"],
                                lr_final=ropts["sgd_lr_final"], verbose=ropts["verbose"])
            Sopt, info = opt.minimize(batch_fun, fun, Ssel0, A)
        else:
            opt = RiemannianLBFGS(self.M, memory=ropts["memory"], max_iter=ropts["max_iter"],
                                  tol_grad=ropts["tol_grad"], tol_f=ropts["tol_f"],
                                  verbose=ropts["verbose"])
            Sopt, info = opt.minimize(fun, Ssel0)
        info["F_before"] = float(F0)
        info["F_after"] = info["f"] * Ntot
        self.last_info = info

        # ---- write back m_c = t, B_c = eta_c * U   (Theorem 1 block decomposition)
        with torch.no_grad():
            if not (info["F_after"] < info["F_before"]):
                return hp_posterior                   # never worsen the bound
            new_post = dict(hp_posterior)
            new_post["m"] = hp_posterior["m"].clone()
            new_post["B"] = list(hp_posterior["B"])
            new_post["inv_B"] = hp_posterior["inv_B"].clone()
            s_vals = []
            for j, c in enumerate(opt_idx):
                S = Sopt[j]
                s = S[D, D]
                t = S[:D, D] / s
                U = self.M.sym(S[:D, :D] - s * torch.outer(t, t))
                B = self.M.sym(eta[c] * U)
                new_post["m"][:, c] = t
                new_post["B"][c] = B
                new_post["inv_B"][:, :, c] = torch.linalg.inv(B)
                s_vals.append(float(s))
            info["s_range"] = (min(s_vals), max(s_vals))
        return new_post
