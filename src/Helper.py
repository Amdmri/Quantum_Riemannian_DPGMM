
import torch
import math
from torch.special import gammaln

class Helper:

    def __init__(self, device=None, dtype=torch.float32):
        self.device = device if device is not None else torch.device("cpu")
        self.dtype = dtype

    # -----------------------------------------------------------------------
    def disp_status(self, free_energy, hp_posterior, opts):
        if opts['algorithm'] == 'vdp':
            Nc = hp_posterior["true_Nc"]
        else:
            Nc = hp_posterior["Nc"]

        Nc_list = Nc.detach().cpu().numpy() if torch.is_tensor(Nc) else Nc

        Nc_str = " ".join([f"{x:0.5g}" for x in Nc_list])

        if "alpha_w1" in hp_posterior:
            print(f"F={free_energy};    Nc=[ {Nc_str} ];    E[alpha]={hp_posterior['E_alpha']:.4g}")
        else:
            print(f"F={free_energy};    Nc=[ {Nc_str} ];")

    # ---------------------------------------------------------------------------
    # mk_hp_prior
    # ---------------------------------------------------------------------------
    def mk_hp_prior(self, data, opts):
        """
        Construct hyper-prior parameters (HP prior) for VDPGM.

        data: dict containing
            - "given_data": (D, N)
            - optionally "kdtree": list of partitions (if use_kd_tree=True)

        opts: dictionary of options
        """

        hp_prior = {}

        # ============================================================
        # xi0
        # ============================================================
        if "xi0" in opts:
            hp_prior["xi0"] = opts["xi0"]
        else:
            hp_prior["xi0"] = 0.01

        # ============================================================
        # eta_p
        # ============================================================
        if "eta_p" in opts:
            eta_p = opts["eta_p"]
        else:
            eta_p = 1.0

        # ============================================================
        # alpha
        # ============================================================
        if "alpha" in opts:
            hp_prior["alpha"] = opts["alpha"]
        else:
            hp_prior["alpha"] = 1

        # ------------------------------------------------------------
        # Data-driven alpha (Blei & Jordan 2006): alpha ~ Gamma(s1, s2)
        # (shape s1, rate s2), with variational posterior q(alpha) = Gamma(w1, w2).
        # Enabled with opts['learn_alpha'] = True; prior opts['alpha_prior'] = (s1, s2).
        # hp_prior['alpha'] is then only the starting value of E[alpha].
        # ------------------------------------------------------------
        hp_prior["learn_alpha"] = bool(opts.get("learn_alpha", False))
        if hp_prior["learn_alpha"]:
            if opts["algorithm"] != "vdp":
                raise ValueError("learn_alpha is implemented for algorithm='vdp' only")
            s1, s2 = opts.get("alpha_prior", (1.0, 1.0))
            hp_prior["alpha_s1"] = float(s1)
            hp_prior["alpha_s2"] = float(s2)
            if "alpha" not in opts:
                hp_prior["alpha"] = float(s1) / float(s2)     # start at the prior mean

        # ============================================================
        # Data dimensions
        # ============================================================
        given_data = data["given_data"]  # (D, N)
        D, N = given_data.shape

        # ============================================================
        # Covariance estimation
        # ============================================================
        if opts.get("use_kd_tree", False):

            sum_xx = torch.zeros((D, D), device=self.device, dtype=self.dtype)
            sum_x = torch.zeros((D,), device=self.device, dtype=self.dtype)

            for node in data["kdtree"]:
                sum_xx = sum_xx + node["sum_xx"]
                sum_x = sum_x + node["sum_x"]

            covariance = sum_xx / N - torch.outer(sum_x, sum_x) / (N * N)

        else:
            X = given_data.T  # (N, D)
            X = X - X.mean(dim=0, keepdim=True)
            covariance = (X.T @ X) / N

        # ============================================================
        # m0 (mean of data)
        # ============================================================
        hp_prior["m0"] = torch.mean(given_data, dim=1)

        # ============================================================
        # max eigenvalue
        # ============================================================
        if D > 16:
            eigvec, max_eig = self.power_method(covariance)
        else:
            eigvals = torch.linalg.eigvalsh(covariance)
            max_eig = torch.max(eigvals)
            
        
        # ============================================================
        # eta0
        # ============================================================
        hp_prior["eta0"] = eta_p * D + 1.0

        # ============================================================
        # B0
        # ============================================================
        hp_prior["B0"] = (
            hp_prior["eta0"]
            * max_eig
            * torch.eye(D, device=self.device, dtype=self.dtype)
            * hp_prior["xi0"])

        return hp_prior

    # ------------------------------------------------------------------------------------------
    # detln (log determinant)
    # ------------------------------------------------------------------------------------------
    def detln(self, X):
        """
        log(det(X)) using Cholesky
        """
        try:
            L = torch.linalg.cholesky(X)
        except RuntimeError:
            raise ValueError("error in Cholesky decomposition for detln")

        return 2.0 * torch.sum(torch.log(torch.diag(L)))

    # ---------------------------------------------------------------------------------------------
    # normalize
    # ---------------------------------------------------------------------------------------------
    def normalize(self, m, dim):
        """
        Normalize tensor along dimension `dim`
        """
        sum_m = torch.sum(m, dim=dim, keepdim=True)
        return m / (sum_m + 1e-16)

    # --------------------------------------------------------------------------------------------------
    # power_method
    # --------------------------------------------------------------------------------------------------
    def power_method(self, A, start=None, precision=1e-10):
        """
        Power method identical to MATLAB implementation
        """

        D = A.shape[0]

        if start is None:
            x = torch.ones(D, device=self.device, dtype=self.dtype)
        else:
            x = start.clone()

        diff = precision + 1.0
        n = torch.norm(x) + diff
        i = 0

        while diff > precision:
            i += 1

            y = A @ x

            n2 = torch.norm(x)

            diff = abs((n2 - n).item())
            n = n2.item()

            if n < 1e-12:
                x = torch.zeros_like(x)
                break
            else:
                x = y / n

            if i > 100:
                break

        n_final = torch.norm(x)

        if n_final < 1e-12:
            vec = torch.zeros_like(x)
            value = 0.0
        else:
            vec = x / n_final
            value = n_final.item()

        return vec, value
    # ---------------------------------------------------------------------------------------------
    # divide_by_principal_component
    # ---------------------------------------------------------------------------------------------
    def divide_by_principal_component(self, data, covariance, mean):
        """
        data: (D, N)
        covariance: (D, D)
        mean: (D,)
        """
        D, N = data.shape

        if D <= 16:
            eigvals, eigvecs = torch.linalg.eigh(covariance)
            idx = torch.argmax(eigvals)
            principal_component = eigvecs[:, idx]
        else:
            principal_component, _ = self.power_method(covariance)

        centered = data - mean.view(-1, 1)
        direction = torch.sum(centered * principal_component.view(-1, 1), dim=0)

        return direction  # (N,)
    # ---------------------------------------------------------------------------------
    def mk_quad_term(self, data, q_of_z, hp_prior, opts):
        """
        calculate the quad_term in marginalizing out means
        quad_term : D x D x K
        """

        # --------------------------
        # Dimensions
        # --------------------------
        N, K = q_of_z.shape
        D = data["given_data"].shape[0]

        X = data["given_data"]  # (D, N)

        # --------------------------
        # Nc and xi
        # --------------------------
        Nc = torch.sum(q_of_z, dim=0)  # (K,)
        xi = Nc + hp_prior["xi0"]      # (K,)

        # --------------------------
        # coefficients
        # --------------------------
        f0 = 1.0 / (xi ** 2)
        f1 = -2.0 / (xi ** 3)
        f2 = 3.0 / (xi ** 4)

        # --------------------------
        # Bernoulli-style moments
        # --------------------------
        v = q_of_z * (1.0 - q_of_z)   # (N, K)
        c = v * ((1 - q_of_z) ** 2 + q_of_z ** 2)
        q = v * ((1 - q_of_z) ** 3 + q_of_z ** 3)

        # --------------------------
        # sufficient statistics
        # --------------------------
        p_x = X @ q_of_z              # (D, K)
        v_x = X @ v                  # (D, K)
        c_x = X @ c                  # (D, K)

        v_p_x = X @ (q_of_z + v)     # (D, K)
        c_p_x = X @ (q_of_z + c)     # (D, K)

        # --------------------------
        # output tensor
        # --------------------------
        quad_term = torch.zeros((D, D, K), device=X.device, dtype=X.dtype)

        # ==========================================================
        # LOOP OVER COMPONENTS
        # ==========================================================
        for t in range(K):

            # --------------------------
            # first term
            # --------------------------
            vt = v[:, t]  # (N,)

            first_term = f0[t] * (
                (vt.unsqueeze(0).unsqueeze(1) * X) @ X.T
                + torch.outer(p_x[:, t], p_x[:, t])
            )

            # --------------------------
            # second term
            # --------------------------
            ct = c[:, t]

            second_term = f1[t] * (
                (ct.unsqueeze(0).unsqueeze(1) * X) @ X.T
                + torch.outer(v_p_x[:, t], v_p_x[:, t])
                - torch.outer(v_x[:, t], v_x[:, t])
                - torch.outer(p_x[:, t], p_x[:, t])
            )

            # --------------------------
            # third term
            # --------------------------
            tmp = q[:, t] - 3 * vt ** 2 + vt * torch.sum(vt)

            third_term = f2[t] * (
                (tmp.unsqueeze(0).unsqueeze(1) * X) @ X.T
                + torch.outer(c_p_x[:, t], c_p_x[:, t])
                - torch.outer(c_x[:, t], c_x[:, t])
                - torch.outer(p_x[:, t], p_x[:, t])
                + 2 * torch.outer(v_x[:, t], v_x[:, t])
                + torch.sum(vt) * torch.outer(p_x[:, t], p_x[:, t])
            )

            # --------------------------
            # combine
            # --------------------------
            quad_term[:, :, t] = first_term + second_term + third_term

        return quad_term
# -------------------------------------------------------------------------------------------
# hp_posterior
# -------------------------------------------------------------------------------------------
    def mk_hp_posterior(self, data, q_of_z, hp_prior, opts):
        
        threshold_for_N = 1.0e-200
        K = q_of_z.shape[1]
        hp_posterior = {}
        # ============================================================
        # CASE 1: KD-TREE
        # ============================================================
        if opts.get("use_kd_tree", False):

            kdtree = data["kdtree"]
            N_nodes = len(kdtree)
            D = kdtree[0]["sum_x"].shape[0]

            # Na: (N_nodes,)
            Na = torch.tensor(
                [node["N"] for node in kdtree],
                device=self.device,
                dtype=self.dtype)

            # sum_x_nodes: (D, N_nodes)
            sum_x_nodes = torch.stack(
                [node["sum_x"] for node in kdtree],
                dim=1)

            # sum_xx_nodes: (D, D, N_nodes)
            sum_xx_nodes = torch.stack(
                [node["sum_xx"] for node in kdtree],
                dim=2)

            # --- Nc and sum_x ---
            if opts["algorithm"] == "vdp":
                true_Nc = Na @ q_of_z
                q_of_z = q_of_z.clone()
                q_of_z[:, -1] = 0.0
                
            Nc = Na @ q_of_z                      # (K,)
            sum_x = sum_x_nodes @ q_of_z          # (D, K)

        # ============================================================
        # CASE 2: STANDARD DATA
        # ============================================================
        else:

            given_data = data["given_data"]       # (D, N)
            D, N = given_data.shape

            if opts["algorithm"] == "vdp":
                true_Nc = torch.sum(q_of_z, dim=0)
                q_of_z = q_of_z.clone()
                q_of_z[:, -1] = 0.0

            Nc = torch.sum(q_of_z, dim=0)         # (K,)
            sum_x = given_data @ q_of_z           # (D, K)

        # ============================================================
        # inv_Nc
        # ============================================================
        inv_Nc = torch.zeros_like(Nc)
        mask = Nc > threshold_for_N
        inv_Nc[mask] = 1.0 / Nc[mask]

        # ============================================================
        # Hyperparameters
        # ============================================================

        hp_posterior["eta"] = hp_prior["eta0"] + Nc
        hp_posterior["xi"] = hp_prior["xi0"] + Nc

        means = torch.zeros_like(sum_x)
        means[:, mask] = sum_x[:, mask] / Nc[mask]   # (D, K)

        # ============================================================
        # B and inv_B
        # ============================================================
        hp_posterior["B"] = [None] * K
        hp_posterior["inv_B"] = torch.zeros((D, D, K),
                                       device=self.device,
                                       dtype=self.dtype)

        # ---------------------------
        # STANDARD: optional collapsed means
        # ---------------------------
        if (not opts.get("use_kd_tree", False)) and opts.get("collapsed_means", False):
            quad_term = self.mk_quad_term(data, q_of_z, hp_prior, opts)

        # ============================================================
        # LOOP OVER COMPONENTS
        # ============================================================
        for c in range(K):

            # =========================
            # KD-TREE CASE
            # =========================
            if opts.get("use_kd_tree", False):

                v0 = means[:, c] - hp_prior["m0"]

                q_c = q_of_z[:, c].view(1, 1, -1)
                # replicate multiply: repmat(q_of_z_c,[D,D,1]).*t1 (matlab equivalent)
                S = torch.sum(sum_xx_nodes * q_c, dim=2) \
                    - Nc[c] * torch.outer(means[:, c], means[:, c])

                Bc = (
                    hp_prior["B0"]
                    + S
                    + Nc[c] * hp_prior["xi0"]
                    * torch.outer(v0, v0)
                    / hp_posterior["xi"][c])

            # =========================
            # STANDARD CASE
            # =========================
            else:

                if opts.get("collapsed_means", False):

                    # MATLAB: (repmat(q_of_z(:,c),1,D)'.*X)*X'
                    q_rep = q_of_z[:, c].unsqueeze(0).repeat(D, 1)
                    weighted_X = q_rep * given_data

                    Bc = (
                        hp_prior["B0"]
                        + weighted_X @ given_data.T
                        + quad_term[:, :, c])

                else:
                    # v = X - repmat(mean,1,N)
                    v = given_data - means[:, c].unsqueeze(1)
                    v0 = means[:, c] - hp_prior["m0"]

                    # MATLAB: (repmat(q_of_z(:,c),1,D)'.*v)
                    q_rep = q_of_z[:, c].unsqueeze(0).repeat(D, 1)
                    weighted_v = q_rep * v

                    Bc = (
                        hp_prior["B0"]
                        + weighted_v @ v.T
                        + Nc[c] * hp_prior["xi0"]
                        * torch.outer(v0, v0)
                        / hp_posterior["xi"][c])

            hp_posterior["B"][c] = Bc
            hp_posterior["inv_B"][:, :, c] = torch.linalg.inv(Bc)

        # ============================================================
        # Posterior mean m
        # ============================================================
        hp_posterior["m"] = (
            sum_x + hp_prior["xi0"] * hp_prior["m0"].unsqueeze(1)
        ) / (Nc + hp_prior["xi0"]).unsqueeze(0)

        # ============================================================
        # Stick-breaking / weights
        # ============================================================
        if opts["algorithm"] == "vdp":

            if hp_prior.get("learn_alpha", False):
                gamma, w1, w2 = self.update_q_V_and_alpha(true_Nc, hp_prior)
                hp_posterior["alpha_w1"] = w1
                hp_posterior["alpha_w2"] = w2
                hp_posterior["E_alpha"] = w1 / w2
                hp_posterior["E_log_alpha"] = float(
                    torch.digamma(torch.tensor(w1, dtype=torch.float64))) - math.log(w2)
            else:
                gamma = torch.zeros((2, K), device=self.device, dtype=self.dtype)
                gamma[0, :] = 1.0 + true_Nc
                gamma[1, :] = (
                    hp_prior["alpha"]
                    + torch.sum(true_Nc)
                    - torch.cumsum(true_Nc, dim=0)
                )
                hp_posterior["E_alpha"] = float(hp_prior["alpha"])
                hp_posterior["E_log_alpha"] = math.log(float(hp_prior["alpha"]))

            hp_posterior["gamma"] = gamma

        elif opts["algorithm"] == "bj":

            gamma = torch.zeros((2, K - 1), device=self.device, dtype=self.dtype)
            gamma[0, :] = 1.0 + Nc[:K - 1]
            gamma[1, :] = (
                hp_prior["alpha"]
                + torch.sum(Nc)
                - torch.cumsum(Nc[:K - 1], dim=0)
            )

            hp_posterior["gamma"] = gamma

        elif opts["algorithm"] in ["non_dp", "cdp"]:
            hp_posterior["tilde_alpha"] = hp_prior["alpha"] / K + Nc

        elif opts["algorithm"] == "csb":
            pass

        else:
            raise ValueError("unknown algorithm")

        # ============================================================
        # Bookkeeping
        # ============================================================
        hp_posterior["Nc"] = Nc
        
        if opts["algorithm"] == "vdp":
            hp_posterior["true_Nc"] = true_Nc

        hp_posterior["q_of_z"] = q_of_z
        
        return hp_posterior
# ------------------------------------------------------------------------------------------
# Data-driven concentration parameter alpha
# ------------------------------------------------------------------------------------------
    def update_q_V_and_alpha(self, true_Nc, hp_prior, n_iter=100, tol=1e-10):
        """
        Coordinate ascent on q(V) and q(alpha) for fixed q(z) (Blei & Jordan 2006):
            q(V_c)   = Beta(1 + N_c,  E[alpha] + sum_{j>c} N_j)
            q(alpha) = Gamma(w1, w2),  w1 = s1 + K,  w2 = s2 - sum_c E[log(1 - V_c)]
        (K = number of sticks with a variational posterior, incl. the VDP buffer.)
        Each sweep decreases the free energy; iterate to the fixed point.
        Returns gamma (2, K), w1, w2.
        """
        K = true_Nc.shape[0]
        s1, s2 = hp_prior["alpha_s1"], hp_prior["alpha_s2"]
        tail = torch.sum(true_Nc) - torch.cumsum(true_Nc, dim=0)
        E_alpha = float(hp_prior["alpha"])
        w1 = s1 + K
        for _ in range(n_iter):
            gamma = torch.zeros((2, K), device=self.device, dtype=self.dtype)
            gamma[0, :] = 1.0 + true_Nc
            gamma[1, :] = E_alpha + tail
            E_log_1mV = torch.digamma(gamma[1, :]) - torch.digamma(gamma.sum(dim=0))
            w2 = s2 - float(E_log_1mV.sum())
            new_E_alpha = w1 / w2
            converged = abs(new_E_alpha - E_alpha) <= tol * max(1.0, E_alpha)
            E_alpha = new_E_alpha
            if converged:
                break
        gamma = torch.zeros((2, K), device=self.device, dtype=self.dtype)
        gamma[0, :] = 1.0 + true_Nc
        gamma[1, :] = E_alpha + tail
        E_log_1mV = torch.digamma(gamma[1, :]) - torch.digamma(gamma.sum(dim=0))
        w2 = s2 - float(E_log_1mV.sum())
        return gamma, float(w1), float(w2)

    @staticmethod
    def kl_gamma(w1, w2, s1, s2):
        """KL( Gamma(w1, w2) || Gamma(s1, s2) ), shape/rate parameterisation."""
        return ((w1 - s1) * float(torch.digamma(torch.tensor(w1, dtype=torch.float64)))
                - math.lgamma(w1) + math.lgamma(s1)
                + s1 * (math.log(w2) - math.log(s2))
                + w1 * (s2 - w2) / w2)

# ------------------------------------------------------------------------------------------
# mk_free_energy (ELBO)
# ------------------------------------------------------------------------------------------

    def mk_free_energy(self, data, hp_posterior, hp_prior, opts, fc=None, log_lambda=None):
        """
        PyTorch translation of MATLAB mk_free_energy.

        Parameters
        ----------
        data : object or dict
        Dataset information.
        hp_posterior : object
        Posterior hyperparameters.
        hp_prior : object
        Prior hyperparameters.
        opts : object
        Options structure.
        fc : torch.Tensor, optional
        E[log q(eta) - log p(eta)], shape (K,).
        log_lambda : torch.Tensor, optional
        Unnormalized log responsibilities, shape (N, K).

        Returns
        -------
        free_energy : torch.Tensor (scalar)
        Variational free energy (negative ELBO up to convention).
        log_lambda : torch.Tensor, shape (N, K)
        Unnormalized log assignment probabilities.
        """
    # ============================================================
    # Compute missing quantities 
    # ============================================================
        
        if fc is None or log_lambda is None:
            fc = self.mk_E_log_q_p_eta(data, hp_posterior, hp_prior, opts)       # (K,)
           
            log_lambda = self.mk_log_lambda(data, hp_posterior, hp_prior, opts)  # (N, K)

        N, K = log_lambda.shape
    # ============================================================
    # Case 1: Variational DP / Blocked Gibbs approximation
    # ============================================================
        if opts["algorithm"] in ['vdp', 'bj']:
            # For 'bj', gamma must have K-1 columns
            len_gamma = hp_posterior['gamma'].shape[1]
            if opts['algorithm'] == 'bj' and len_gamma != K - 1:
                raise ValueError('invalid length')

            gamma_sum = hp_posterior['gamma'].sum(dim=0)  # (K,) or (K-1,)

            # KL(q(V_c) || p(V_c | alpha)) per stick, with p(V|alpha) = Beta(1, alpha).
            # log Beta(1,alpha) normaliser = log alpha  ->  E[log alpha], and the
            # (alpha - 1) E[log(1-V)] term uses E[alpha].  For a fixed alpha these are
            # log(alpha) and alpha, i.e. exactly the original expression.
            E_alpha = hp_posterior.get('E_alpha', float(hp_prior['alpha']))
            E_log_alpha = hp_posterior.get('E_log_alpha', math.log(float(hp_prior['alpha'])))

            E_log_p_of_V = (
                torch.lgamma(gamma_sum)
                - E_log_alpha
                - torch.lgamma(hp_posterior['gamma']).sum(dim=0)
                + (hp_posterior['gamma'][0, :] - 1.0)
                * (torch.digamma(hp_posterior['gamma'][0, :])
                    - torch.digamma(gamma_sum))
                + (hp_posterior['gamma'][1, :] - E_alpha)
                * (torch.digamma(hp_posterior['gamma'][1, :])
                    - torch.digamma(gamma_sum))
            )

            extra_term = E_log_p_of_V.sum()

            if hp_prior.get('learn_alpha', False) and 'alpha_w1' in hp_posterior:
                extra_term = extra_term + self.kl_gamma(
                    hp_posterior['alpha_w1'], hp_posterior['alpha_w2'],
                    hp_prior['alpha_s1'], hp_prior['alpha_s2'])

    # ============================================================
    # Case 2: Finite mixture model
    # ============================================================
        elif opts['algorithm'] == 'non_dp':
            alpha_over_K = hp_prior['alpha'] / K
            tilde_alpha = hp_posterior['tilde_alpha']
            sum_tilde_alpha = tilde_alpha.sum()

            E_log_p_of_pi = (
                (
                    torch.lgamma(torch.full_like(tilde_alpha, alpha_over_K))
                    - torch.lgamma(tilde_alpha)
                    + hp_posterior['Nc']
                    * (torch.digamma(tilde_alpha)
                        - torch.digamma(sum_tilde_alpha))
                ).sum()
                + torch.lgamma(torch.tensor(hp_prior['alpha'] + data.shape[1],
                                            device=log_lambda.device,
                                            dtype=log_lambda.dtype))
                - torch.lgamma(torch.tensor(hp_prior['alpha'],
                                            device=log_lambda.device,
                                            dtype=log_lambda.dtype))
            )

            extra_term = E_log_p_of_pi

    # ============================================================
    # Case 3: Collapsed DP / Collapsed Stick-Breaking
    # ============================================================
        elif opts['algorithm'] in ['cdp', 'csb']:
            E_log_p_of_z_given_other_z = self.mk_E_log_p_of_z_given_other_z(
                hp_posterior, hp_prior, opts
            )  # (N, K)

            # q_of_z = self.mk_q_of_z(
            #     data, hp_posterior, hp_prior, opts, log_lambda
            # )  # (N, K)

            # Alternatively, if already stored:
            q_of_z = hp_posterior['q_of_z']

            E_Nc = hp_posterior['Nc']                       # (K,)
            V_Nc = (q_of_z * (1.0 - q_of_z)).sum(dim=0) # (K,)

            if opts['algorithm'] == 'cdp':
                alpha_over_K = hp_prior['alpha'] / K

                E_log_p_of_z = (
                    torch.lgamma(torch.tensor(hp_prior['alpha'],
                                               device=log_lambda.device,
                                               dtype=log_lambda.dtype))
                    - torch.lgamma(torch.tensor(N + hp_prior['alpha'],
                                                device=log_lambda.device,
                                                dtype=log_lambda.dtype))
                    + (
                        torch.lgamma(alpha_over_K + E_Nc)
                        - 0.5 * torch.polygamma(1, alpha_over_K + E_Nc) * V_Nc
                        - torch.lgamma(torch.full_like(E_Nc, alpha_over_K))
                    ).sum()
                )

            else:  # csb
                E_Nc_geq_to_i = torch.cumsum(E_Nc, dim=0)
                q_of_z_geq_to_i = torch.cumsum(q_of_z, dim=1)
                V_Nc_geq_to_i = (
                    q_of_z_geq_to_i * (1.0 - q_of_z_geq_to_i)
                ).sum(dim=0)

                E_Nc_greater_than_i = E_Nc_geq_to_i - E_Nc
                q_of_z_greater_than_i = q_of_z_geq_to_i - q_of_z
                V_Nc_greater_than_i = (
                    q_of_z_greater_than_i * (1.0 - q_of_z_greater_than_i)
                ).sum(dim=0)

                tmp = (
                    torch.lgamma(1.0 + E_Nc)
                    - 0.5 * torch.polygamma(1, 1.0 + E_Nc) * V_Nc
                    + torch.lgamma(1.0 + E_Nc_greater_than_i)
                    - 0.5 * torch.polygamma(1, 1.0 + E_Nc_greater_than_i)
                    * V_Nc_greater_than_i
                    - torch.lgamma(1.0 + hp_prior['alpha'] + E_Nc_geq_to_i)
                    + 0.5 * torch.polygamma(
                        1, 1.0 + hp_prior['alpha'] + E_Nc_geq_to_i
                    ) * V_Nc_geq_to_i
                )

                E_log_p_of_z = tmp[:-1].sum()

            extra_term = (E_log_p_of_z_given_other_z * q_of_z).sum() - E_log_p_of_z

        else:
            raise ValueError('unknown algorithm')

    # ============================================================
    # Final free energy
    # ============================================================
        if opts['use_kd_tree']:
            node_counts = torch.tensor(
                [node['N'] for node in data['kdtree']],
                device=log_lambda.device,
                dtype=log_lambda.dtype
            )
            free_energy = (
                extra_term
                + fc.sum()
                - torch.dot(node_counts, torch.logsumexp(log_lambda, dim=1))
            )
        else:
            free_energy = (
                extra_term
                + fc.sum()
                - torch.logsumexp(log_lambda, dim=1).sum()
            )
        
        return free_energy, log_lambda

# ------------------------------------------------------------------------------------------
    def mk_E_log_p_of_z_given_other_z(self, hp_posterior, hp_prior, opts):
        """
        returns E[log p(z_n | Z^{-n})]_q(Z^{-n})
        Output:
            E_log_p_of_z_given_other_z : (N, K)
        """
        eps = 1e-12
        q_of_z = hp_posterior["q_of_z"]  # shape: (N, K)
        N, K = q_of_z.shape

        # You must already have this function implemented
        E_Nc_minus_n, V_Nc_minus_n = self.mk_E_Nc_minus_n(q_of_z)  # both (N, K)

        use_variance = True

        if opts["algorithm"] == "cdp":

            if use_variance:
                denom = N - 1 + hp_prior["alpha"]
                E_log_p_of_z_given_other_z = (
                torch.log(E_Nc_minus_n + hp_prior["alpha"] / K + eps)
                - 0.5 * V_Nc_minus_n / (E_Nc_minus_n + hp_prior["alpha"] / K + eps) ** 2
                - torch.log(torch.as_tensor(denom, device=q_of_z.device, dtype=q_of_z.dtype))
            )
            else:
                E_log_p_of_z_given_other_z = (
                    torch.log(E_Nc_minus_n + hp_prior["alpha"] / K + eps)
                    - torch.log(torch.tensor(N - 1 + hp_prior["alpha"], device=q_of_z.device))
                )

        elif opts["algorithm"] == "csb":

            # ---- reverse cumulative sums ----
            E_Nc_minus_n_cumsum_geq = torch.flip(
                torch.cumsum(torch.flip(E_Nc_minus_n, dims=[1]), dim=1),
                dims=[1]
            )

            q_of_z_cumsum_geq = torch.flip(
                torch.cumsum(torch.flip(q_of_z, dims=[1]), dim=1),
                dims=[1]
            )

            dummy = q_of_z_cumsum_geq * (1 - q_of_z_cumsum_geq)
            v_Nc_cumsum_geq = torch.sum(dummy, dim=0, keepdim=True).repeat(N, 1) - dummy

            # ---- strict cumulative (exclude k) ----
            E_Nc_minus_n_cumsum = E_Nc_minus_n_cumsum_geq - E_Nc_minus_n
            q_of_z_cumsum = q_of_z_cumsum_geq - q_of_z

            dummy = q_of_z_cumsum * (1 - q_of_z_cumsum)
            v_Nc_cumsum = torch.sum(dummy, dim=0, keepdim=True).repeat(N, 1) - dummy

            if use_variance:

                first_term = (
                    torch.log(1 + E_Nc_minus_n + eps)
                    - 0.5 * V_Nc_minus_n / (1 + E_Nc_minus_n + eps) ** 2
                    - torch.log(1 + hp_prior["alpha"] + E_Nc_minus_n_cumsum_geq + eps)
                    + 0.5 * v_Nc_cumsum_geq / (1 + hp_prior["alpha"] + E_Nc_minus_n_cumsum_geq) ** 2
                )

                first_term[:, -1] = 0

                dummy = (
                    torch.log(hp_prior["alpha"] + E_Nc_minus_n_cumsum + eps)
                    - 0.5 * v_Nc_cumsum / (hp_prior["alpha"] + E_Nc_minus_n_cumsum) ** 2
                    - torch.log(1 + hp_prior["alpha"] + E_Nc_minus_n_cumsum_geq + eps)
                    + 0.5 * v_Nc_cumsum_geq / (1 + hp_prior["alpha"] + E_Nc_minus_n_cumsum_geq) ** 2
                )

                second_term = torch.cumsum(dummy, dim=1) - dummy

            else:

                first_term = (
                    torch.log(1 + E_Nc_minus_n + eps)
                    - torch.log(1 + hp_prior["alpha"] + E_Nc_minus_n_cumsum_geq + eps)
                )

                first_term[:, -1] = 0

                dummy = (
                    torch.log(hp_prior["alpha"] + E_Nc_minus_n_cumsum +eps)
                    - torch.log(1 + hp_prior["alpha"] + E_Nc_minus_n_cumsum_geq + eps)
                )

                second_term = torch.cumsum(dummy, dim=1) - dummy

            E_log_p_of_z_given_other_z = first_term + second_term

        else:
            raise ValueError("unsupported algorithm")

        return E_log_p_of_z_given_other_z
# ----------------------------------------------------------------------------------------------
    def mk_E_log_q_p_eta(self, data, hp_posterior, hp_prior, opts):
        """
        returns E[ log q(eta)/p(eta) ]_q
        fc : 1 x K
        """

        # =========================
        # Dimensions
        # =========================
        D = hp_posterior["m"].shape[0]
        eta = hp_posterior["eta"].view(-1)  # force shape (K,)
        K = eta.shape[0]
        device = hp_posterior["m"].device
        dtype = hp_posterior["m"].dtype

        log_det_B = torch.zeros(K, device=device, dtype=dtype)
        term_eta_1 = torch.zeros(K, device=device, dtype=dtype)
        term_eta_2 = torch.zeros(K, device=device, dtype=dtype)

        # =========================
        # Loop over clusters
        # =========================
        for c in range(K):
            Bc = hp_posterior["B"][c]              # (D, D)
            inv_Bc = hp_posterior["inv_B"][:, :, c]  # (D, D)

            log_det_B[c] = self.detln(Bc)

            d = hp_posterior["m"][:, c] - hp_prior["m0"]  # (D,)

            # term_eta(1,c)
            term_eta_1[c] = torch.sum(inv_Bc * (hp_prior["xi0"] * torch.outer(d, d)))

            # term_eta(2,c)
            term_eta_2[c] = torch.sum(inv_Bc * hp_prior["B0"]) - D

        # =========================
        # Mean term
        # =========================
        xi0 = hp_prior["xi0"]
        xi = hp_posterior["xi"]   # (K,)

        E_log_q_p_mean = (
            0.5 * D * (xi0 / xi - torch.log(xi0 / xi) - 1.0)
            + 0.5 * hp_posterior["eta"] * term_eta_1
        )

        # =========================
        # psi_sum
        # =========================
        eta = hp_posterior["eta"]  # (K,)

        i = torch.arange(1, D + 1, device=device, dtype=dtype).view(D, 1)  # (D,1)
        eta_mat = eta.view(1, K)  # (1,K)

        psi_sum = torch.sum(torch.digamma((eta_mat + 1 - i) * 0.5), dim=0)  # (K,)

        # =========================
        # Covariance term
        # =========================
        E_log_q_p_cov = (
            0.5 * hp_prior["eta0"] * (log_det_B - self.detln(hp_prior["B0"]))
            + 0.5 * hp_posterior["Nc"] * psi_sum
            + 0.5 * eta * term_eta_2
            + self.gamma_multivariate_ln(hp_prior["eta0"] * 0.5, D)
            - self.gamma_multivariate_ln(eta * 0.5, D)
        )

        # =========================
        # Debug checks
        # =========================
        # =========================
# Debug checks (numerically robust)
# =========================
        tol = 1e-3

        if torch.any(E_log_q_p_mean < -tol):
            print("E_log_q_p_mean:", E_log_q_p_mean)
            raise ValueError("E_log_q_p_mean is significantly negative.")

        if torch.any(E_log_q_p_cov < -tol):
            print("E_log_q_p_cov:", E_log_q_p_cov)
            raise ValueError("E_log_q_p_cov is significantly negative.")

            # Clamp tiny negative values (numerical artifacts)
        E_log_q_p_mean = torch.clamp(E_log_q_p_mean, min=0.0)
        E_log_q_p_cov = torch.clamp(E_log_q_p_cov, min=0.0)

        # =========================
        # Final
        # =========================
        fc = E_log_q_p_mean + E_log_q_p_cov  # (K,)

        return fc
# ----------------------------------------------------------------------------------------
# compute gamma_multivariate_ln = log multivariate gamma function log Γ_D(a), 
# This is built-in function in matlab, but for python we have to define it manually 
# ----------------------------------------------------------------------------------------
    def gamma_multivariate_ln(self, a, D):
        """
        Computes log multivariate gamma function log Γ_D(a)

        a: scalar or tensor (...,)
        D: int

        Returns:
            same shape as a
        """

        # Ensure tensor
        if not torch.is_tensor(a):
            a = torch.tensor(a, dtype=torch.float32)

        device = a.device
        dtype = a.dtype

        i = torch.arange(1, D + 1, device=device, dtype=dtype)

        term1 = (D * (D - 1) / 4.0) * torch.log(torch.tensor(torch.pi, device=device, dtype=dtype))

        term2 = torch.sum(torch.lgamma(a.unsqueeze(-1) + (1 - i) / 2.0), dim=-1)

        return term1 + term2

# ----------------------------------------------------------------------------------------
# log_lambda (for computing q(z))
# ----------------------------------------------------------------------------------------
    def mk_log_lambda(self, data, hp_posterior, hp_prior, opts):

        X = data["given_data"]  # (D, N) or unused if KD-tree
        D, N = X.shape
        K = hp_posterior["eta"].shape[0]
        # ------------------------------------------------------------
        # KD-tree or full data
        # ------------------------------------------------------------
        use_kd = opts.get("use_kd_tree", False)

        if use_kd:
            kdtree = data["kdtree"]
            N = len(kdtree)
            
            t1 = torch.stack([n["sum_xx"] for n in kdtree], dim=2)

            sum_x = torch.stack([n["sum_x"] for n in kdtree], dim=1)
            sum_x = sum_x.unsqueeze(1).repeat(1, D, 1)

            Na = torch.tensor(
                [n["N"] for n in kdtree],
                device=sum_x.device,
                dtype=sum_x.dtype
            ).view(1, 1, N).repeat(D, D, 1)

        else:
            D, N = X.shape

        # ------------------------------------------------------------
        # psi_sum 
        # ------------------------------------------------------------
        d = torch.arange(1, D + 1, device=X.device, dtype=X.dtype).view(D, 1)
        eta = hp_posterior["eta"].view(1, K)

        psi_sum = torch.sum(
            torch.digamma((eta + 1 - d) * 0.5),
            dim=0
        )

        log_lambda = torch.zeros((N, K), device=X.device, dtype=X.dtype)
        # ------------------------------------------------------------
        # CSB/CDP precompute
        # ------------------------------------------------------------
        if opts["algorithm"] in ["csb", "cdp"]:
            E_log_p_z_all = self.mk_E_log_p_of_z_given_other_z(
                hp_posterior, hp_prior, opts
            )
        # ============================================================
        # MAIN LOOP
        # ============================================================
        for c in range(K):
            # ========================================================
            # PRIOR TERM (EXACT MATLAB)
            # ========================================================
            if opts["algorithm"] == "vdp":

                gamma = hp_posterior["gamma"]

                term1 = (
                    torch.digamma(gamma[0, c])
                    - torch.digamma(gamma[:, c].sum())
                )

                if c > 0:
                    term2 = torch.sum(
                        torch.digamma(gamma[1, :c])
                        - torch.digamma(gamma[:, :c].sum(dim=0))
                    )
                else:
                    term2 = 0.0

                E_log_p_z = term1 + term2

            elif opts["algorithm"] == "bj":

                gamma = hp_posterior["gamma"]

                if c < K:
                    term1 = (
                        torch.digamma(gamma[0, c])
                        - torch.digamma(gamma[:, c].sum())
                    )

                    if c > 0:
                        term2 = torch.sum(
                            torch.digamma(gamma[1, :c])
                            - torch.digamma(gamma[:, :c].sum(dim=0))
                        )
                    else:
                        term2 = 0.0

                    E_log_p_z = term1 + term2

                else:
                    E_log_p_z = torch.sum(
                        torch.digamma(gamma[1, :c])
                        - torch.digamma(gamma[:, :c].sum(dim=0))
                    )

            elif opts["algorithm"] == "non_dp":

                ta = hp_posterior["tilde_alpha"]

                E_log_p_z = (
                    torch.digamma(ta[c])
                    - torch.digamma(ta.sum())
                )

            elif opts["algorithm"] in ["csb", "cdp"]:

                E_log_p_z = E_log_p_z_all[:, c]

            else:
                raise ValueError("unknown algorithm")
           
        # ========================================================
        # LIKELIHOOD TERM
        # ========================================================
            Precision = (
                0.5
                * hp_posterior["eta"][c]
                * hp_posterior["inv_B"][:, :, c]
            )

            m = hp_posterior["m"][:, c]

            const = (
                -0.5 * D * math.log(math.pi)
                -0.5 * self.detln(hp_posterior["B"][c])
                +0.5 * psi_sum[c]
                -0.5 * D / hp_posterior["xi"][c]
            )
            
            if use_kd:

                t2 = sum_x * m.view(1, D, 1)

                term = (
                    (t1 - t2 - t2.permute(1, 0, 2)) / Na
                    + m.view(D, 1, 1) * m.view(1, D, 1)
                )
               
                E_log_p_x = (
                    - torch.sum(
                        torch.sum(Precision.view(D, D, 1) * term, dim=0),
                        dim=0
                    )
                    + const
                )
                
            else:

                dX = X - m.unsqueeze(1)

                quad = torch.sum(
                    dX * (Precision @ dX),
                    dim=0
                )

                # Precision already contains the factor 0.5 (0.5 * eta * inv_B), so the
                # quadratic term is  -0.5 * eta * dX^T inv_B dX = -quad.
                # (Previously "-0.5 * quad", which halved the data term and disagreed
                #  with the kd-tree branch above.)
                E_log_p_x = -quad + const

            # ========================================================
            # COMBINE
            # ========================================================
            log_lambda[:, c] = E_log_p_x + E_log_p_z
            
        # ============================================================
        # VDP FINAL CORRECTION (MATLAB EXACT)
        # ============================================================
        if opts["algorithm"] == "vdp":

            alpha = hp_posterior.get("E_alpha", hp_prior["alpha"])

            corr = torch.log1p(
                -torch.exp(
                    torch.digamma(torch.tensor(alpha, device=X.device, dtype=X.dtype))
                    - torch.digamma(torch.tensor(1.0 + alpha, device=X.device, dtype=X.dtype))
                )
            )

            log_lambda[:, -1] -= corr
        return log_lambda
# -------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------
# mk_E_pi (stick-breaking / mixture weights expectation)
# -----------------------------------------------------------------------------------------------
    def mk_E_pi(self, hp_posterior, hp_prior, opts):

        alg = opts["algorithm"]

        # ============================================================
        # CDP / Non-DP
        # ============================================================
        if alg in ["cdp", "non_dp"]:
            tilde_alpha = hp_posterior["tilde_alpha"]
            return tilde_alpha / torch.sum(tilde_alpha)

        # ============================================================
        # BJ (Beta-Jacobi / stick-breaking form)
        # ============================================================
        elif alg == "bj":

            gamma = hp_posterior["gamma"]  # (2, K)
            K = gamma.shape[1]

            second_term = torch.zeros(K, device=self.device)

            for k in range(K):
                if k == 0:
                    second_term[k] = 0.0
                else:
                    num = gamma[1, :k]
                    den = torch.sum(gamma, dim=0)[:k]

                    second_term[k] = torch.sum(
                        torch.log(num) - torch.log(den)
                    )

            first = (
                torch.log(gamma[0, :])
                - torch.log(torch.sum(gamma, dim=0))
            )

            E_pi = torch.exp(first + second_term)

            return E_pi

        # ============================================================
        # VDP (truncated stick-breaking correction)
        # ============================================================
        elif alg == "vdp":

            opts_tmp = dict(opts)
            opts_tmp["algorithm"] = "bj"

            E_pi = self.mk_E_pi(hp_posterior, hp_prior, opts_tmp)

            # last component correction
            E_pi = E_pi.clone()
            E_pi[-1] = torch.clamp(1.0 - torch.sum(E_pi[:-1]), min=0.0)

            return E_pi

        # ============================================================
        # CSB (Chinese Stick Breaking / CRP-like form)
        # ============================================================
        elif alg == "csb":

            Nc = hp_posterior["Nc"]  # (K,)
            K = Nc.shape[0]
            N = torch.sum(Nc)

            a = 1.0 + Nc
            b = hp_prior["alpha"] + N - torch.cumsum(Nc, dim=0)

            first_term = a / (a + b)
            first_term[-1] = 1.0

            second_term = torch.cumprod(b / (a + b), dim=0) / (b / (a + b))

            E_pi = first_term * second_term

            return E_pi

        # ============================================================
        # unsupported
        # ============================================================
        else:
            raise ValueError(f"not supported algorithm: {alg}")
# -------------------------------------------------------------------------------------------------
# computes log p(x|c) for each cluster c for x~N(m_c, B_c), it is applied in split function
# it uses Normal_Wishart posterior parameters m_c and B_c not the fully bayesian \mu_c and \Sigma_c
# --------------------------------------------------------------------------------------------------

    def mk_map_log_p_of_x_given_c(self, data, clusters, hp_posterior, opts):
        
        D, N = data.shape

        K = len(clusters)

        log_p_of_x_given_c = torch.zeros((K, N), device=data.device, dtype=data.dtype)

        for i in range(K):

            c = clusters[i]

            m = hp_posterior["m"][:, c]
            
            precision = hp_posterior["inv_B"][:, :, c] * hp_posterior["eta"][c]
            
            d = data - m.unsqueeze(1)   # (D, N)

            pd = precision @ d          # (D, N)

            # sum(d .* (precision*d),1)
            quad = torch.sum(d * pd, dim=0)  # (N,)

            # (-D*0.5)*log(2*pi)
            term1 = (-D * 0.5) * math.log(2 * math.pi)

            # 0.5*detln(precision)
            term2 = 0.5 * self.detln(precision)

            # final
            log_p_of_x_given_c[i, :] = term1 + term2 - 0.5 * quad

        return log_p_of_x_given_c
# -------------------------------------------------------------------------------------
# KD → non-KD expansion
# --------------------------------------------------
    def mk_non_kdtree_q_of_z(self, data, q_of_z):

        print("data.type", type(data))

        # data is expected to be a dict
        if not isinstance(data, dict):
            raise TypeError(f"Expected data to be dict, got {type(data)}")

        given_data = data["given_data"]
        partitions = data["kdtree"]

        N = given_data.shape[1]
        K = q_of_z.shape[1]

        out = torch.zeros(
            (N, K),
            device=given_data.device,
            dtype=q_of_z.dtype
        )

        for a, p in enumerate(partitions):
            idx = p["indices"]
            out[idx, :] = q_of_z[a].unsqueeze(0).expand(len(idx), K)

        return out
# --------------------------------------------------------------------------------------------
# Leave-one-out cluster statistics
# ============================================================
    def mk_E_Nc_minus_n(self, q_of_z, eps= 1e-12):
        self.eps = eps
        """
        Compute leave-one-out expected cluster counts and variances.

        Parameters
        ----------
        q_of_z : torch.Tensor (N, K)
            Variational posterior over cluster assignments.

        Returns
        -------
        E_Nc_minus_n : torch.Tensor (N, K)
            E[N_k^{-n}] for each data point n and cluster k

        V_Nc_minus_n : torch.Tensor (N, K)
            Var[N_k^{-n}] for each data point n and cluster k
        """

        # Ensure numerical stability
        q_of_z = torch.clamp(q_of_z, self.eps, 1.0 - self.eps)

        # --------------------------------------------------------
        # Expected counts: E[N_k^{-n}] = sum_i q_ik - q_nk
        # --------------------------------------------------------
        Nc = q_of_z.sum(dim=0, keepdim=True)          # (1, K)
        E_Nc_minus_n = Nc - q_of_z                    # (N, K)

        # --------------------------------------------------------
        # Variance: Var(N_k^{-n})
        # Var(z_ik) = q_ik (1 - q_ik)
        # --------------------------------------------------------
        tmp = q_of_z * (1.0 - q_of_z)                 # (N, K)

        V_Nc = tmp.sum(dim=0, keepdim=True)           # (1, K)
        V_Nc_minus_n = V_Nc - tmp                     # (N, K)

        return E_Nc_minus_n, V_Nc_minus_n
# ===========================================================================================
# log_no_w(x)=log(x+eps)
# -------------------------------------------------------------------------------------------
    def log_no_w(self, x, eps=1e-300):
        return torch.log(torch.clamp(x, min=eps))
# ============================================================================================
# logmvtpdf (used in mk_log_likelihood)
# -------------------------------------------------------------------------------------------
    def logmvtpdf(self, X, mu, nu, Sigma):
        """
        X: (D, N)
        mu: (D,)
        Sigma: (D, D)
        Returns: (N,)
        """
        D, N = X.shape

        Xc = X - mu[:, None]

        L = torch.linalg.cholesky(Sigma)
        Y = torch.linalg.solve_triangular(L, Xc, upper=False)

        q = torch.sum(Y**2, dim=0)

        logdet = 2.0 * torch.sum(torch.log(torch.diag(L)))

        c = (
            torch.lgamma((nu + D) / 2)
            - torch.lgamma(nu / 2)
            - 0.5 * logdet
            - 0.5 * D * torch.log(nu * torch.pi)
        )

        return c - 0.5 * (nu + D) * torch.log1p(q / nu)

# -------------------------------------------------------------------------------------------
# Compute MAP Gaussian log-density of data under specified clusters
# -------------------------------------------------------------------------------------------

    def mk_map_log_p_of_x_given_c(self, data, clusters, hp_posterior, opts):
        """
        Compute MAP Gaussian log-density of data under specified clusters.

        Parameters
        ----------
        data : torch.Tensor, shape (D, N)
            Input data matrix, each column is one sample.
        clusters : int or list or torch.Tensor
            Cluster indices (0-based).
        hp_posterior : dict
            Posterior hyperparameters containing:
                - "m"      : (D, K)
                - "inv_B"  : (D, D, K)
                - "eta"    : (K,)
        opts : dict
            Options (included for interface consistency).

        Returns
        -------
        log_p_of_x_given_c : torch.Tensor, shape (K_sel, N)
            Log-density of each sample under each selected cluster.
        """
        # -------------------------------------------------------------
        # Ensure clusters is iterable
        # MATLAB: clusters can be [1:K]
        # -------------------------------------------------------------
        if isinstance(clusters, int):
            clusters = [clusters]
        elif torch.is_tensor(clusters):
            clusters = clusters.tolist()

        # -------------------------------------------------------------
        # Dimensions
        # MATLAB: [D,N] = size(data);
        # -------------------------------------------------------------
        D, N = data.shape
        K = len(clusters)

        # -------------------------------------------------------------
        # Allocate output
        # MATLAB: log_p_of_x_given_c = zeros(K,N);
        # -------------------------------------------------------------
        log_p_of_x_given_c = torch.zeros(
            (K, N),
            dtype=data.dtype,
            device=data.device
        )

        # Constant term
        const = -0.5 * D * torch.log(
            torch.tensor(2.0 * torch.pi, dtype=data.dtype, device=data.device)
        )

        # -------------------------------------------------------------
        # Loop over requested clusters
        # -------------------------------------------------------------
        for i, c in enumerate(clusters):
            # MATLAB: m = hp_posterior.m(:,c);
            m = hp_posterior["m"][:, c]  # (D,)

            # MATLAB:
            # precision = hp_posterior.inv_B(:,:,c)*hp_posterior.eta(c);
            precision = hp_posterior["inv_B"][:, :, c] * hp_posterior["eta"][c]

            # MATLAB: d = data - repmat(m,1,N);
            d = data - m.unsqueeze(1)  # (D, N)

            # MATLAB: detln(precision)
            logdet_precision = self.detln(precision)

            # MATLAB: sum(d.*(precision*d),1)
            mahal = torch.sum(d * (precision @ d), dim=0)

            # Final log-density
            log_p_of_x_given_c[i, :] = (
                const
                + 0.5 * logdet_precision
                - 0.5 * mahal
            )

        return log_p_of_x_given_c
# ------------------------------------------------------------------------------------------------


