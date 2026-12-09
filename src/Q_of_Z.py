import torch
from Helper import Helper
from KDTreePartition import KDTreePartitioner


class VDPGM_QZ:
    """
    Variational E-step for Dirichlet Process Gaussian Mixture Model.
    """

    def __init__(self, helper: Helper, kd_tree: KDTreePartitioner = None, device=None, dtype=torch.float64, eps=1e-12):
        self.helper = helper
        self.kd_tree = kd_tree
        self.device = device if device is not None else helper.device
        self.eps = eps
        self.dtype = dtype

    # ---------------------------------------------------------------------------------------------
    # Sequential Importance Sampling (SIS) for Initialization
    # ============================================================
    def sequential_importance_sampling(self, data, hp_prior, opts):
        print('start SIS.')
        X = data["given_data"].to(self.device)
        N = X.shape[1]
        hist = []
        hp_posterior = None

        for r in range(opts["sis"]):

            # --------------------------------------------------
            # I = randperm(N)
            # --------------------------------------------------
            I = torch.randperm(N, device=self.device)

            # data_r.given_data = data.given_data(:, I)
            data_r = {}
            data_r["given_data"] = X[:, I]

            # --------------------------------------------------
            # q_of_z = []
            # --------------------------------------------------
            q_of_z = None

            for n in range(N):

                # data_r_sub.given_data = data_r.given_data(:,1:n)
                data_r_sub = {}
                data_r_sub["given_data"] = data_r["given_data"][:, :n + 1]

                # q_of_z(n,:) = ones(1,K)/K
                if q_of_z is None:
                    K0 = opts["initial_K"] + (1 if opts["algorithm"] == "vdp" else 0)
                    q_of_z = torch.ones(
                        (1, K0),
                        device=self.device, dtype=self.dtype
                    ) / K0
                else:
                    new_row = torch.ones(
                        (1, q_of_z.shape[1]),
                        device=self.device, dtype=self.dtype
                    ) / q_of_z.shape[1]

                    q_of_z = torch.cat([q_of_z, new_row], dim=0)

                # hp_posterior update
                opts_local = dict(opts)
                opts_local["use_kd_tree"] = False

                hp_posterior = self.helper.mk_hp_posterior(
                data_r_sub, q_of_z, hp_prior, opts_local
                )

                # q_of_z update
                q_of_z, _, _ = self.mk_q_of_z(
                    data_r_sub, hp_posterior, hp_prior, opts_local
                )

                # sort_q_of_z is commented in MATLAB → ignored

            # --------------------------------------------------
            # hist(r).hp_posterior
            # hist(r).free_energy
            # --------------------------------------------------
            free_energy, _ = self.helper.mk_free_energy(
                data, hp_posterior, hp_prior, opts
            )
            free_energy = float(free_energy)

            hist.append({
                "hp_posterior": hp_posterior,
                "free_energy": free_energy
            })

            # --------------------------------------------------
            # [min_f, best_r] = min([hist(:).free_energy])
            # --------------------------------------------------
            free_energies = [h["free_energy"] for h in hist]
            min_f = min(free_energies)
            best_r = free_energies.index(min_f)

            # hp_posterior = hist(best_r).hp_posterior
            hp_posterior = hist[best_r]["hp_posterior"]

            # --------------------------------------------------
            # display
            # --------------------------------------------------
            Nc = hp_posterior["Nc"] if isinstance(hp_posterior, dict) else hp_posterior.Nc

            print(f"SIS: {r+1};  best f = {min_f};  best Nc = {Nc}")

        print('SIS done.')

        # --------------------------------------------------
        # final q_of_z
        # --------------------------------------------------
        q_of_z, _, _ = self.mk_q_of_z(
            data, hp_posterior, hp_prior, opts
        )

        return q_of_z
# ----------------------------------------------------------------------------------------------
    # Random Initialization
    # ============================================================
    def rand_q_of_z(self, data, K, opts):

        if opts.get("use_kd_tree", False):
            N = len(data["kdtree"])
        else:
            N = data["given_data"].shape[1]

        if opts["algorithm"] == "vdp":
            q = torch.zeros((N, K + 1), device=self.device)
        else:
            q = torch.zeros((N, K), device=self.device)

        q[:, :K] = torch.rand((N, K), device=self.device)
        q = self.helper.normalize(q, dim=1)

        return q
    # -----------------------------------------------------------------------------------------------------------
    # Uniform initialization
    # =============================================================
    def _init_uniform_q(self, N, K):
        return torch.ones((N, K), device=self.device) / K
    # ------------------------------------------------------------------------------------------------------------
    # E-step (computes posterior q(z))
    # ============================================================
    def mk_q_of_z(self, data, hp_posterior, hp_prior, opts, log_lambda=None):
        """
        q_of_z: (N, K)
        """

        # Equivalent of nargin == 4
        if log_lambda is None:
            log_lambda = self.helper.mk_log_lambda(data, hp_posterior, hp_prior, opts)

        # q_of_z = exp(normalizeln(log_lambda, 1))
        q_of_z= torch.exp(self.normalizeln(log_lambda, dimension=1))

        # Apply weights if needed
        if opts["weight"] != 1:
            weight = opts["weight"]

            if isinstance(weight, torch.Tensor):
                weight = weight.to(q_of_z.device).unsqueeze(1)  # (N,1)
            else:
                weight = torch.tensor(weight, device=q_of_z.device).unsqueeze(1)

            q_of_z = q_of_z * weight

        return q_of_z, data, log_lambda

    # ---------------------------------------------------------------------------------
    # Hooks used by the amortized (quantum) E-step; for the closed-form E-step a
    # "prediction" for new rows is the same closed-form update, and there is no state.
    # ---------------------------------------------------------------------------------
    def predict_q_of_z(self, data, hp_posterior, hp_prior, opts):
        return self.mk_q_of_z(data, hp_posterior, hp_prior, opts)

    def get_state(self):
        return None

    def set_state(self, state):
        pass
        # ---------------------------------------------------------------------------------
    def normalizeln(self, M, dimension):
        return self.lpt2lcpt(M, dimension)
        # ----------------------------------------------------------------------------------
    def lpt2lcpt(self, lpt, dimension):

        if dimension not in [1, 2]:
            raise ValueError("dimension must be 1 or 2")

        # convert MATLAB (1,2) → PyTorch (0,1)
        dim0 = dimension - 1
        dim1 = 1 - dim0

        # permute like MATLAB
        permuted = lpt.permute(dim0, dim1)

        # log-sum-exp along columns (dim=1)
        log_sum_exp_lpt = torch.logsumexp(permuted, dim=1, keepdim=True)

        lcpt = permuted - log_sum_exp_lpt

        # inverse permute
        lcpt = lcpt.permute(dim0, dim1)

        return lcpt    
    # ----------------------------------------------------------------------------------
    # KD-tree expansion support
    # ============================================================
    def expand_q_from_partitions(self, data, partitions, q_of_z_partitions):
        """
        Expand partition-level q(z) to data-point level.
        """
        if self.kd_tree is None:
            raise ValueError("KDTreePartitioner not provided")

        return self.helper.mk_non_kdtree_q_of_z(
            data["given_data"], partitions, q_of_z_partitions
        )

    # ------------------------------------------------------------------------------------
    # Sorting clusters (for stability / truncation)
    # ============================================================
    def sort_q_of_z(self, data, q_of_z, opts):

        print("Sorting q(z)...")

        if opts.get("use_kd_tree", False):
            Na = torch.tensor(
                [p["N"] for p in data["kdtree"]],
                device=self.device,
                dtype=q_of_z.dtype
            )
            Nc = Na @ q_of_z
        else:
            Nc = q_of_z.sum(dim=0)

        if opts["algorithm"] == "vdp":
            core = Nc[:-1]
            _, idx = torch.sort(core, descending=True)
            idx = torch.cat([idx, torch.tensor([len(Nc) - 1], device=self.device)])
        else:
            _, idx = torch.sort(Nc, descending=True)

        q_of_z = q_of_z[:, idx]

        print("Sorting done.")
        return q_of_z, idx

    # ---------------------------------------------------------------------------------------
