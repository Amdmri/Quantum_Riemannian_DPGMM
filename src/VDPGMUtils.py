from statistics import covariance
from numpy import info
import torch
from Helper import Helper
import warnings
import torch.nn.functional as F
from torch.special import digamma as psi
from torch.special import polygamma
from KDTreePartition import KDTreePartitioner
from Q_of_Z import VDPGM_QZ
import math
from sklearn.datasets import make_blobs
from sklearn.datasets import load_iris


class VDPGMUtils:
    def __init__(self, helper: Helper, QZ: VDPGM_QZ, kd_tree: KDTreePartitioner, device="cpu", dtype=torch.float64):
        self.helper = helper
        self.QZ = QZ
        self.kd_tree = kd_tree
        self.device = device
        self.dtype = dtype

    
# -----------------------------------------------------------------------------------
    def update_posterior2(self, data, hp_posterior, hp_prior, opts, upkdtree=None, ite=None, do_sort=None):
        # update q_of_z: N*K
        print('### updating posterior ...')

        free_energy = torch.tensor(float('inf'), dtype=torch.float64)

        # nargin handling
        if upkdtree is None:
            upkdtree = False
        if ite is None:
            ite = float('inf')
        if do_sort is None:
            do_sort = 1

        i = 0
        last_Nc = 0
        start_sort = 0

        while True:
            i += 1
            
            new_free_energy, log_lambda = self.helper.mk_free_energy(data, hp_posterior, hp_prior, opts)
            self.helper.disp_status(new_free_energy, hp_posterior, opts)
            
            # stopping condition
            cond1 = (not math.isinf(ite) and i >= ite)
            cond2 = (math.isinf(ite) and self.free_energy_improved(free_energy, new_free_energy, 0, opts) == 0)

            if cond1 or cond2:
                free_energy = new_free_energy
                if do_sort and opts['do_sort'] and not start_sort:
                    start_sort = 1
                else:
                    break
            
            
            last_Nc = hp_posterior['Nc']
            free_energy = new_free_energy
            
            q_of_z, data, log_lambda = self.QZ.mk_q_of_z(data, hp_posterior, hp_prior, opts, log_lambda)
            
            freq = opts['recursive_expanding_frequency']

            if (opts['use_kd_tree'] and upkdtree and (freq == 1 or (i % freq) == 1)):
                data, q_of_z = self.expand_recursively_until_convergence(
                    data,
                    q_of_z,
                    hp_posterior,
                    hp_prior,
                    opts
                )

            # -------------------------------------------------------
            # VDP birth / sort / death  (faithful to MATLAB vdpgm.m)
            # -------------------------------------------------------
            # BIRTH: if the buffer (last column) received any mass,
            # append a fresh empty buffer column.
            if opts['algorithm'] == 'vdp' and torch.sum(q_of_z[:, -1]) > 1.0e-20:
                zeros_col = torch.zeros(
                    (q_of_z.shape[0], 1),
                    device=q_of_z.device,
                    dtype=q_of_z.dtype
                )
                q_of_z = torch.cat([q_of_z, zeros_col], dim=1)

            # SORT: only after convergence was reached once (start_sort)
            if start_sort:
                q_of_z, _ = self.QZ.sort_q_of_z(data, q_of_z, opts)

            # DEATH: if the last real component (second-to-last column)
            # is empty, remove it; the buffer stays last.
            if (opts['algorithm'] == 'vdp'
                    and q_of_z.shape[1] > 1
                    and torch.sum(q_of_z[:, -2]) < 1.0e-10):
                q_of_z = torch.cat([q_of_z[:, :-2], q_of_z[:, -1:]], dim=1)

            hp_posterior = self.helper.mk_hp_posterior(data, q_of_z, hp_prior, opts)

        print('### updating posterior ... done.')

        return free_energy, hp_posterior, data, q_of_z
            

# --------------------------------------------------------------------------------

    def free_energy_improved(self,free_energy,
                             new_free_energy,
                             warn_when_increasing,
                             opts):
        """
        Decide whether free energy has improved.

        Returns:
            bool (int):
                1 → improved (accept update)
                0 → not improved (reject update)
        """

        # ------------------------------------------------------------
        # numerical difference
        # ------------------------------------------------------------
        diff = new_free_energy - free_energy
        # avoid division by zero / instability
        denom = torch.abs(free_energy) + 1e-16
        rel_change = torch.abs(diff / denom)

        threshold = opts["threshold"]

        # ------------------------------------------------------------
        # CASE 1: insignificant change
        # ------------------------------------------------------------
        if rel_change < threshold:
            return 0

        # ------------------------------------------------------------
        # CASE 2: free energy increased (bad in variational sense)
        # ------------------------------------------------------------
        if diff > 0:

            if warn_when_increasing:

                rel = abs(diff / denom)

                if rel > 1e-3:
                    raise RuntimeError(
                        f"free energy increased. diff = {new_free_energy - free_energy}"
                    )
                else:
                    warnings.warn(
                        f"free energy increased. diff = {new_free_energy - free_energy}",
                        RuntimeWarning
                    )

            return 0

        # ------------------------------------------------------------
        # CASE 3: exactly unchanged
        # ------------------------------------------------------------
        if diff == 0:
            return 0

        # ------------------------------------------------------------
        # CASE 4: improved (decrease in free energy)
        # ------------------------------------------------------------
        return 1

# ------------------------------------------------------------------------------
    def mk_log_likelihood(self, data, hp_posterior, hp_prior, opts):
        """
        Strict translation of MATLAB mk_log_likelihood into PyTorch
        """

        given_data = data["given_data"]   # (D, N)
        D, N = given_data.shape

        m = hp_posterior["m"]            # (D, K)
        K = m.shape[1]

        # log_likelihood: (K, N)
        log_likelihood = torch.zeros((K, N), device=given_data.device, dtype=given_data.dtype)

        # E_pi: (K,)
        E_pi = self.helper.mk_E_pi(hp_posterior, hp_prior, opts)

        for c in range(K):
            # mu: (D,)
            mu = m[:, c]

            # degrees of freedom
            f = hp_posterior["eta"][c] + 1 - D

            # Sigma: (D, D)
            Sigma = (
                (hp_posterior["xi"][c] + 1.0)
                / hp_posterior["xi"][c]
                / f
                * hp_posterior["B"][c]
            )

            # log π_c
            log_pi_c = self.helper.log_no_w(E_pi[c])

            # log Student-t pdf for all data points → (N,)
            log_pdf = self.helper.logmvtpdf(given_data, mu, f, Sigma)

            # combine
            log_likelihood[c, :] = log_pi_c + log_pdf

        # log-sum-exp over clusters → (N,)
        log_likelihood = torch.logsumexp(log_likelihood, dim=0)

        # sum over data points → scalar
        log_likelihood = torch.sum(log_likelihood, dim=0)

        return log_likelihood

# --------------------------------------------------------------------------------------
    def log_predictive_dist(self, data, q_of_z, hp_posterior, hp_prior, opts):

        q = q_of_z.clone()

        if opts['use_kd_tree']:
            D = data['kdtree'][0]['sum_x'].shape[0]

            Na = torch.tensor(
                [node['N'] for node in data['kdtree']],
                device=q.device,
                dtype=q.dtype
            )

            if opts['algorithm'] == 'vdp':
                true_Nc = Na @ q
                q[:, -1] = 0

            Nc = Na @ q

            sum_x_nodes = torch.stack(
                [node['sum_x'] for node in data['kdtree']],
                dim=1
            )

            sum_x = sum_x_nodes @ q

        else:
            D, _ = data['given_data'].shape

            if opts['algorithm'] == 'vdp':
                true_Nc = torch.sum(q, dim=0)
                q[:, -1] = 0

            Nc = torch.sum(q, dim=0)
            sum_x = data['given_data'] @ q

        E_pi = self.helper.mk_E_pi(hp_posterior, hp_prior, opts)

        
        xi_post = Nc + hp_prior['xi0']
        xi_post_safe = torch.clamp(xi_post, min=torch.finfo(Nc.dtype).tiny)

        m = (sum_x +
                    (hp_prior['xi0'] * hp_prior['m0']).unsqueeze(1)
                    ) / xi_post_safe.unsqueeze(0)
        
        E_pi[Nc == 0] = 0

        n = opts['test_data'].shape[1]

        log_prob = torch.zeros(
            (m.shape[1], n),
            device=q.device,
            dtype=q.dtype
        )

        for c in range(m.shape[1]):
            f = hp_posterior['eta'][c] + 1 - D

            sigma = (
                hp_posterior['B'][c]
                * (hp_posterior['xi'][c] + 1)
                / hp_posterior['xi'][c]
                / f
            )

            if E_pi[c].item() > 0:
                log_prob[c, :] = (
                    torch.log(E_pi[c]) +
                    self.log_T_dist(
                        opts['test_data'],
                        m[:, c],
                        sigma,
                        f
                    )
                )
            else:
                log_prob[c, :] = -torch.inf

        return torch.logsumexp(log_prob, dim=0)
# -----------------------------------------------------------------------------------------
    def log_T_dist(self, X, m, sigma, f):
        D, n = X.shape

        diff = X - m.unsqueeze(1)

        solve = torch.linalg.solve(f * sigma, diff)
        quadratic_term = torch.sum(diff * solve, dim=0)
        # This is differenet from quad_term() method in Helper, which is not used in VDPGMUtils.
        # The difference is that here we solve the linear system instead of explicitly computing the inverse of sigma,
        # which is more numerically stable.
        pi = torch.tensor(math.pi, device=X.device, dtype=X.dtype)

        log_prob = (
            torch.lgamma((f + D) / 2.0)
            - torch.lgamma(f / 2.0)
            - (D / 2.0) * torch.log(f * pi)
            - 0.5 * self.helper.detln(sigma)
            - ((f + D) / 2.0) * torch.log1p(quadratic_term)
        )

        return log_prob    
# -----------------------------------------------------------------------------------
# expansion-recursively-until-convergence (-,2)
# ----------------------------------------------------------------------------------
    def expand_recursively_until_convergence2(self, data, a, q_of_z, hp_posterior, hp_prior, opts, depth):
        """
        Strict MATLAB-equivalent KD-tree expansion.

        Constraints:
        - NO dynamic tensor growth
        - q_of_z shape remains stable (like MATLAB matrix)
        - only index updates are allowed
        """

    # ============================================================
    # 1. Stop recursion
    # ============================================================
        if depth == 0:
            return data, q_of_z

        node = data["kdtree"][a]

    # ============================================================
    # 2. Create or fetch children
    # ============================================================
        if "children" not in node or node["children"] is None:
            children = self.kd_tree.mk_children_of_partition(node)
            node["children"] = children
        else:
            children = node["children"]

        if children is None:
            return data, q_of_z

        if len(children) == 0:
            return data, q_of_z
        if len(children) == 1:
            return data, q_of_z

    # ============================================================
    # 3. Build subproblem
    # ============================================================
        sub_data = {
            "given_data": data["given_data"],
            "kdtree": children
        }

        # closed-form E-step: same as mk_q_of_z; amortized (quantum) E-step: q_phi(z|x)
        # of the child nodes with the current posterior parameters
        sub_q_of_z, _, _ = self.QZ.predict_q_of_z(sub_data, hp_posterior, hp_prior, opts)

    # ============================================================
    # 4. Compute deviation from parent assignment
    # ============================================================
        parent_q = q_of_z[a, :].unsqueeze(0).repeat(2, 1)  # (2, K)
        diff = sub_q_of_z - parent_q

        mse = torch.sum(diff * diff) / diff.numel()

        if mse < opts["recursive_expanding_threshold"]:
            return data, q_of_z

    # ============================================================
    # 5. Perform split (MATLAB-style in-place logic)
    # ============================================================

    # b = length(data.kdtree) + 1  (MATLAB)
        b = len(data["kdtree"])

    # IMPORTANT: MATLAB replaces current node + appends new node
        data["kdtree"][a] = children[0]
        data["kdtree"].append(children[1])
    # ============================================================
    # 6. Expand q_of_z if needed (MATLAB-style dynamic growth)
    # ============================================================

        if b >= q_of_z.shape[0]:

            extra_rows = b - q_of_z.shape[0] + 1

            padding = torch.zeros(
                (extra_rows, q_of_z.shape[1]),
                device=q_of_z.device,
                dtype=q_of_z.dtype
            )

            q_of_z = torch.cat([q_of_z, padding], dim=0)

        # now assignment is safe
        q_of_z[a, :] = sub_q_of_z[0, :]
        q_of_z[b, :] = sub_q_of_z[1, :]

    # ============================================================
    # 7. Recursive calls (same order as MATLAB)
    # ============================================================
        data, q_of_z = self.expand_recursively_until_convergence2(
            data, a, q_of_z, hp_posterior, hp_prior, opts, depth - 1
        )

        data, q_of_z = self.expand_recursively_until_convergence2(
            data, b, q_of_z, hp_posterior, hp_prior, opts, depth - 1
        )

        return data, q_of_z

# ----------------------------------------------------------------------------
    def expand_recursively_until_convergence(self, data, q_of_z, hp_posterior, hp_prior, opts):

        kdtree_size = len(data["kdtree"])

        # IMPORTANT: freeze iteration range like MATLAB
        initial_size = len(data["kdtree"])

        for a in range(initial_size):
            data, q_of_z = self.expand_recursively_until_convergence2(
                data, a,
                q_of_z, hp_posterior,
                hp_prior, opts,
                opts["recursive_expanding_depth"]
            )

        prob, best_c = torch.max(q_of_z, dim=1)

        print(
            "### building kd-tree done; #partition "
            + str(kdtree_size)
            + " -> "
            + str(len(data["kdtree"]))
        )

        return data, q_of_z
# ----------------------------------------------------------------------------------------
    def expand_all_nodes(self, data, q_of_z, hp_posterior, hp_prior, target_partitions, opts):
        """
        Parameters
        ----------
        data : dict
            {
                "kdtree": list of node dicts,
                "given_data": tensor (unused if kd-tree mode)
            }
        q_of_z : tensor (N_nodes, K)
        target_partitions : iterable of indices (0-based)
        """
        # Ensure row vector behavior
        target_partitions = torch.as_tensor(target_partitions, dtype=torch.long).flatten()

        new_data = {
            "kdtree": list(data["kdtree"]),   # copy list structure
            "given_data": data["given_data"]
        }

        original_len = len(data["kdtree"])

        for a in target_partitions.tolist():

            node = data["kdtree"][a]

            if ("children" not in node) or (node["children"] is None) or (len(node["children"]) == 0):
                children = self.kd_tree.mk_children_of_partition(node)
                data["kdtree"][a]["children"] = children
            else:
                children = node["children"]

            if len(children) == 1:
                continue

            new_data["kdtree"][a] = children[0]

            new_data["kdtree"].append(children[1])

        new_len = len(new_data["kdtree"])

        new_indices = list(range(original_len, new_len))

        updated_I = torch.tensor(
            list(target_partitions.tolist()) + new_indices,
            dtype=torch.long,
            device=q_of_z.device
        )

        sub_data = {
            "given_data": data["given_data"],   # unused in kd-tree mode
            "kdtree": [new_data["kdtree"][i] for i in updated_I.tolist()]
        }

        sub_q_of_z, _, _ = self.QZ.predict_q_of_z(sub_data, hp_posterior, hp_prior, opts)

        K = q_of_z.shape[1]

        new_q_of_z = torch.zeros(
            (new_len, K),
            dtype=q_of_z.dtype,
            device=q_of_z.device
        )

        new_q_of_z[:q_of_z.shape[0], :] = q_of_z

        new_q_of_z[updated_I, :] = sub_q_of_z

        print(f"### building kd-tree done; #partition {original_len} -> {new_len}")

        return new_data, new_q_of_z, updated_I
    
# ----------------------------------------------------------------------------------------------
# Split cluster c into two clusters
# ---------------------------------------------------------------------------------------------
    def split(self, c, data, q_of_z,
            hp_posterior, hp_prior, opts, update_kdtree=True):
        """
        Split cluster c into two clusters.

        Parameters
        ----------
        c : int
            Cluster index to split (0-based indexing).
        data : dict
            Data structure containing either:
            - data["given_data"]
            - optionally data["kdtree"]
        q_of_z : torch.Tensor, shape (N, K)
            Variational responsibilities.
        hp_posterior : dict
            Posterior hyperparameters.
        hp_prior : dict
            Prior hyperparameters.
        opts : object or dict
            Options structure.
        update_kdtree : bool, optional
            Whether KD-tree nodes should be expanded before splitting.

        Returns
        -------
        new_data : dict
            Updated data structure.
        new_q_of_z : torch.Tensor, shape (N, K+1)
            Updated responsibility matrix.
        info : dict
            Additional information.
        """
        info = {}

        if update_kdtree is None:
            update_kdtree = True

        new_data = data
       
        if opts.get("use_kd_tree", False) and update_kdtree:

            # [dummy, indices] = max(q_of_z,[],2);
            indices = torch.argmax(q_of_z, dim=1)
           
            # target_partitions = find(indices==c)';
            target_partitions = (indices == c).nonzero(as_tuple=False).flatten()
            
            if target_partitions.numel() > 0:

                # m = [data.kdtree(target_partitions).mean];
                m = torch.stack(
                    [data["kdtree"][i]["mean"] for i in target_partitions.tolist()],
                    dim=-1
                )
                
                # log_p_of_m_given_c
                log_p_of_m_given_c = self.helper.mk_map_log_p_of_x_given_c(
                    m, c, hp_posterior, opts
                )
                
                # sort descending (flatten first: result is (1, n), MATLAB length() = n)
                _, I = torch.sort(log_p_of_m_given_c.flatten(), descending=True)

                n_target = math.ceil(I.numel() * opts.get("max_target_ratio", 1.0))

                target_partitions = target_partitions[I[:n_target]]

                # expand nodes
                new_data, q_of_z, updated_I = self.expand_all_nodes(
                    new_data,
                    q_of_z,
                    hp_posterior,
                    hp_prior,
                    target_partitions,
                    opts
                )
                
                info["updated_I"] = updated_I
            else:
                info["updated_I"] = torch.empty(
                    0, dtype=torch.long, device=q_of_z.device
                )

        # -------------------------------------------------------------
        # Initialize split
        # -------------------------------------------------------------
        if opts.get("init_of_split") == "pc":
            # Principal component split
            if opts.get("use_kd_tree", False):
                arg1_data = torch.stack(
                    [node["mean"] for node in new_data["kdtree"]],
                    dim=-1
                )
            else:
                arg1_data = new_data["given_data"]

            dir = self.helper.divide_by_principal_component(
                arg1_data,
                hp_posterior["B"][c] / hp_posterior["eta"][c],
                hp_posterior["m"][:, c]
            )

            q = q_of_z[:, c]

            I = (dir >= 0)

            q_of_z_c1 = torch.zeros_like(q)
            q_of_z_c2 = torch.zeros_like(q)

            q_of_z_c1[I] = q[I]
            q_of_z_c2[~I] = q[~I]
        else:
            q_of_z_c = q_of_z[:, c]

            init_mode = opts.get("init_of_split")

            if init_mode == "rnd":
                r = torch.rand(
                    q_of_z.shape[0],
                    device=q_of_z.device,
                    dtype=q_of_z.dtype
                )

            elif init_mode == "rnd_close":
                r = 0.5 + (
                    torch.rand(
                        q_of_z.shape[0],
                        device=q_of_z.device,
                        dtype=q_of_z.dtype
                    ) - 0.5
                ) * 0.01

            elif init_mode == "close_f":
                r = 0.98 + torch.rand(
                    q_of_z.shape[0],
                    device=q_of_z.device,
                    dtype=q_of_z.dtype
                ) * 0.01

            else:
                raise ValueError(
                    f"unknown option: init_of_split = {init_mode}"
                )

            q_of_z_c1 = q_of_z_c * r
            q_of_z_c2 = q_of_z_c * (1.0 - r)

        # -------------------------------------------------------------
        # Create new responsibility matrix
        # new_q_of_z(:,[1:end-2 end]) = q_of_z;
        # -------------------------------------------------------------
        N, K = q_of_z.shape
    
        new_q_of_z = torch.zeros(
            N, K + 1,
            dtype=q_of_z.dtype,
            device=q_of_z.device
        )
    
        # Copy old columns except the last
        new_q_of_z[:, :K-1] = q_of_z[:, :K-1]

        # Move old last column to new last position
        new_q_of_z[:, K] = q_of_z[:, K-1]
        
        # Replace cluster c by first child
        new_q_of_z[:, c] = q_of_z_c1

        # Insert second child
        new_c = K - 1
        
        new_q_of_z[:, new_c] = q_of_z_c2

        info["new_c"] = new_c

        return new_data, new_q_of_z, info
# -----------------------------------------------------------------------------------------
# Find best cluster to split
# -----------------------------------------------------------------------------------------
    def find_best_splitting(self, data, hp_posterior, hp_prior, opts):
        """ find the best cluster to split"""
        
        c_max = 10

        K = hp_posterior["m"].shape[1]
        
        candidates = (hp_posterior["Nc"] > 2).nonzero(as_tuple=False).flatten()

        # ---------------------------------------------------------
        if candidates.numel() == 0:
            free_energy = 0.0
            c = -1
            return free_energy, hp_posterior, data, c

        # ---------------------------------------------------------
        q_of_z, _, _ = self.QZ.mk_q_of_z(data, hp_posterior, hp_prior, opts)

        new_free_energy = torch.full(
            (int(torch.max(candidates).item()) + 1,),
            float("inf"),
            device=self.device,
            dtype=self.dtype
        )
        
        # ---------------------------------------------------------
        fc = self.helper.mk_E_log_q_p_eta(data, hp_posterior, hp_prior, opts)

        log_lambda = self.helper.mk_log_lambda(data, hp_posterior, hp_prior, opts)
        
        new_data_candidates = {}
        new_q_of_z_cell = {}
        # amortized (quantum) E-step: every candidate split starts from the same
        # posterior parameters (no-op for the closed-form E-step)
        qz_state = self.QZ.get_state()
        print(f"******************Found {len(candidates)} candidates for splitting: {candidates.tolist()}********************")
        # ---------------------------------------------------------
        for idx in range(min(c_max, len(candidates))):

            c = candidates[idx].item()
            self.QZ.set_state(qz_state)

            print(f"splitting cluster c={c}...")

            candidate_data, new_q_of_z, info = self.split(
                c, data, q_of_z, hp_posterior, hp_prior, opts, True
            )
            new_data_candidates[c] = candidate_data
            
            # -----------------------------------------------------
            new_c = info["new_c"]

            relating_n = (new_q_of_z[:, [c, new_c]].sum(dim=1) > 0.5).nonzero(as_tuple=False).flatten()

            if relating_n.numel() == 0:
                continue

            # -----------------------------------------------------
            new_K = new_q_of_z.shape[1]
            
            sub_q_of_z = new_q_of_z[relating_n][:, [c, new_c, new_K - 1]]
            # print("sub_q_of_z.shape=======:",sub_q_of_z.shape)
            # print("sub_q_of_z===========:", sub_q_of_z)
            
            # -----------------------------------------------------
            sub_data = {"given_data": candidate_data["given_data"]}
            if opts.get("use_kd_tree", False):
                sub_data["kdtree"] = [
                    candidate_data["kdtree"][i]
                    for i in relating_n.tolist()
                ]
            else:
                sub_data["given_data"] = candidate_data["given_data"][:, relating_n]

            # -----------------------------------------------------
            sub_hp_posterior = self.helper.mk_hp_posterior(
                sub_data, sub_q_of_z, hp_prior, opts
            )
            
            _, sub_hp_posterior, _, sub_q_of_z = self.update_posterior2(
                sub_data,
                sub_hp_posterior,
                hp_prior,
                opts,
                0, 10, 0
            )
            
            # -----------------------------------------------------
            if sub_q_of_z.shape[1] < 3:
                continue

            if (sub_q_of_z.sum(dim=0) < 1e-10).sum() > 1:
                continue

            # -----------------------------------------------------
            if opts.get("use_kd_tree", False):
                num_new_nodes = len(candidate_data["kdtree"])
            else:
                num_new_nodes = candidate_data["given_data"].shape[1]
            
            # The sub-problem may have created extra components (VDP birth), so the
            # candidate has final_K = new_K + (sub_K - 3) columns. MATLAB grows its arrays
            # automatically on assignment; here they are allocated at the final width.
            final_K = new_K + sub_q_of_z.shape[1] - 3
            new_log_lambda = torch.zeros(
                (num_new_nodes, final_K),
                device=log_lambda.device,
                dtype=log_lambda.dtype
            )
            
            old_nodes = min(log_lambda.shape[0], num_new_nodes)
           
            old_K = log_lambda.shape[1]
            new_log_lambda[:old_nodes, :old_K] = log_lambda[:old_nodes]
            
            # Only in kd-tree mode do nodes change (split() expands them);
            # recompute log_lambda of the old clusters for those new/updated nodes.
            if opts.get("use_kd_tree", False) and info["updated_I"].numel() > 0:
                updated_data = {
                    "given_data": candidate_data["given_data"],
                    "kdtree": [
                        candidate_data["kdtree"][i]
                        for i in info["updated_I"].tolist()
                    ]
                }

                tmp = self.helper.mk_log_lambda(updated_data, hp_posterior, hp_prior, opts)

                new_log_lambda[info["updated_I"], :tmp.shape[1]] = tmp
            # -----------------------------------------------------
            sub_log_lambda = self.helper.mk_log_lambda(
                candidate_data, sub_hp_posterior, hp_prior, opts
            )
            
            insert_indices = torch.cat([
                torch.tensor([c, new_c], device=self.device),
                torch.arange(
                    new_K-1,
                    new_K + sub_q_of_z.shape[1] - 3,
                    device=self.device
                )
            ])
        
            new_log_lambda[:, insert_indices] = sub_log_lambda
            
            new_fc = torch.zeros(final_K, device=fc.device, dtype=fc.dtype)
            
            old_K = fc.shape[0] # old_K = K
            new_fc[:old_K] = fc[:old_K]
            new_fc[insert_indices] = self.helper.mk_E_log_q_p_eta(
                sub_data, sub_hp_posterior, hp_prior, opts
            )

            # -----------------------------------------------------
            tmp_new_free_energy, _ = self.helper.mk_free_energy(
                candidate_data,
                sub_hp_posterior,
                hp_prior,
                opts,
                new_fc,
                new_log_lambda
            )
            new_free_energy[c] = tmp_new_free_energy
            # -----------------------------------------------------
            if final_K > new_q_of_z.shape[1]:          # widen for the born components
                new_q_of_z = torch.cat([
                    new_q_of_z,
                    torch.zeros((new_q_of_z.shape[0], final_K - new_q_of_z.shape[1]),
                                device=new_q_of_z.device, dtype=new_q_of_z.dtype)], dim=1)
            new_q_of_z[relating_n] = 0
            new_q_of_z[relating_n[:, None], insert_indices] = sub_q_of_z

            new_q_of_z_cell[c] = new_q_of_z
        # ---------------------------------------------------------
        self.QZ.set_state(qz_state)
        best_free_energy, best_c = torch.min(new_free_energy, dim=0)

        best_c = best_c.item()
        c = best_c
        best_free_energy = best_free_energy.item()
        free_energy = best_free_energy
        
        if torch.isinf(torch.tensor(best_free_energy)):
            return best_free_energy, hp_posterior, data, -1

        
        # data = new_data[c.item()]
        data = new_data_candidates[best_c]
        # print("Available keys in data:", data.keys())
  
        hp_posterior = self.helper.mk_hp_posterior(
            data,
            new_q_of_z_cell[best_c],
            hp_prior,
            opts
        )

        return free_energy, hp_posterior, data, c
# ------------------------------------------------------------------------------------------------------
# greedy optimization
# ------------------------------------------------------------------------------------------------------
    def greedy(self, data, hp_posterior, hp_prior, opts):
        
        free_energy, _ = self.helper.mk_free_energy(data, hp_posterior, hp_prior, opts)

        self.helper.disp_status(free_energy, hp_posterior, opts)

        while True:

            print("finding the best one.... ")

            # 2. find best splitting candidate 
            new_free_energy, new_hp_posterior, new_data, c = self.find_best_splitting(
                data,
                hp_posterior,
                hp_prior,
                opts
            )

            if c == -1:
                break

            print(f"finding the best one.... done. component {c} was split.")
            self.helper.disp_status(new_free_energy, new_hp_posterior, opts)

            # 4. posterior refinement after split
            new_free_energy, new_hp_posterior, new_data, _ = self.update_posterior2(
                new_data,
                new_hp_posterior,
                hp_prior,
                opts,
                1,
                opts["ite"]
            )

            # 5. accept/reject based on free energy improvement
            if not self.free_energy_improved(
                free_energy,
                new_free_energy,
                0,
                opts
            ):
                break

            # 6. commit update
            free_energy = new_free_energy
            hp_posterior = new_hp_posterior
            data = new_data

        self.helper.disp_status(free_energy, hp_posterior, opts)

        return free_energy, hp_posterior, data

# ------------------------------------------------------------------------------------------
# Split-merge optimisation  (MATLAB: split_merge)
# ------------------------------------------------------------------------------------------
    def split_merge(self, data, hp_posterior, hp_prior, opts):
        """
        Split-merge optimisation of the free energy (used when opts['do_greedy'] == 0).

        split : try to split each of the c_max largest clusters (Nc >= 1);
                the first split that improves the free energy is accepted.
        merge : if no split helped and opts['do_merge'] is set, try to merge the
                c_max most similar pairs of clusters; the first merge that improves
                the free energy is accepted.
        The loop stops when neither a split nor a merge improves the free energy.

        Cluster indices are 0-based (as in find_best_splitting / split).

        Returns
        -------
        free_energy, hp_posterior, data
        """
        c_max = 3

        # [free_energy, hp_posterior] = update_posterior2(data, hp_posterior, hp_prior, opts, 0, opts.ite);
        # (MATLAB ignores the returned data / q_of_z here)
        free_energy, hp_posterior, _, _ = self.update_posterior2(
            data, hp_posterior, hp_prior, opts, 0, opts["ite"]
        )

        while True:
            new_free_energy = torch.tensor(float("inf"), dtype=self.dtype)
            new_hp_posterior = None
            new_data = None

            # ------------------------------------------------------------
            # split
            # ------------------------------------------------------------
            if not opts["do_split"]:
                break

            print("### start splitting")

            # [dummy, candidates] = sort(Nc, 2, 'descend'); drop candidates with Nc < 1
            Nc = hp_posterior["Nc"]
            order = torch.sort(Nc, dim=0, descending=True, stable=True)[1]
            candidates_for_splitting = order[Nc[order] >= 1]

            q_of_z, _, _ = self.QZ.mk_q_of_z(data, hp_posterior, hp_prior, opts)  # N x K

            for c in candidates_for_splitting[:c_max].tolist():
                print(f"### start splitting k={c}...")

                new_data, new_q_of_z, _ = self.split(
                    c, data, q_of_z, hp_posterior, hp_prior, opts
                )

                new_hp_posterior = self.helper.mk_hp_posterior(
                    new_data, new_q_of_z, hp_prior, opts
                )

                new_free_energy, new_hp_posterior, new_data, _ = self.update_posterior2(
                    new_data, new_hp_posterior, hp_prior, opts, 1
                )

                if self.free_energy_improved(free_energy, new_free_energy, 0, opts):
                    print(
                        f"### splitting k={c} improved the free energy.  "
                        f"{float(free_energy)} -> {float(new_free_energy)}"
                    )
                    break
                else:
                    print(f"### splitting k={c} did not improve the free energy.")

            print("### end splitting")

            if self.free_energy_improved(free_energy, new_free_energy, 0, opts):
                free_energy = new_free_energy
                hp_posterior = new_hp_posterior
                data = new_data
                continue

            # ------------------------------------------------------------
            # merge
            # ------------------------------------------------------------
            if not opts["do_merge"]:
                break

            print("### start merging")

            q_of_z, _, _ = self.QZ.mk_q_of_z(data, hp_posterior, hp_prior, opts)  # N x K
            candidates_for_merging = self.mkcandidates_to_merge(q_of_z, data, opts)  # 2 x #pairs

            for i in range(min(c_max, candidates_for_merging.shape[1])):
                c1, c2 = candidates_for_merging[:, i].tolist()
                print(f"### start merging c1={c1}, c2={c2} ...")

                new_q_of_z = q_of_z.clone()
                new_q_of_z[:, c1] = new_q_of_z[:, c1] + new_q_of_z[:, c2]
                new_q_of_z[:, c2] = 0.0

                new_hp_posterior = self.helper.mk_hp_posterior(
                    data, new_q_of_z, hp_prior, opts
                )

                # [new_free_energy, new_hp_posterior] = update_posterior2(data, ...)
                new_free_energy, new_hp_posterior, _, _ = self.update_posterior2(
                    data, new_hp_posterior, hp_prior, opts
                )

                if self.free_energy_improved(free_energy, new_free_energy, 0, opts):
                    print(
                        f"### merging c1={c1}, c2={c2} improved the free energy.  "
                        f"{float(free_energy):0.5g} -> {float(new_free_energy):0.5g}"
                    )
                    break
                else:
                    print(f"### merging c1={c1}, c2={c2} did not improve the free energy.")

            print("### end merging")

            if self.free_energy_improved(free_energy, new_free_energy, 0, opts):
                free_energy = new_free_energy
                hp_posterior = new_hp_posterior
                continue

            break  # neither split nor merge improved the free energy

        self.helper.disp_status(free_energy, hp_posterior, opts)

        return free_energy, hp_posterior, data

# ------------------------------------------------------------------------------------------
# Candidate pairs for merging  (MATLAB: mkcandidates_to_merge -- not in the uploaded files)
# ------------------------------------------------------------------------------------------
    def mkcandidates_to_merge(self, q_of_z, data=None, opts=None):
        """
        Rank pairs of clusters by the SMEM merge criterion (Ueda et al., 2000):
            J_merge(i, j) = q_i^T q_j     (inner product of responsibility columns)
        Most similar pairs come first.

        Parameters
        ----------
        q_of_z : torch.Tensor, shape (N, K)   (the MATLAB version receives q_of_z')
        data   : dict, optional; with use_kd_tree the rows are partitions and the
                 inner product is weighted by the partition sizes.
        opts   : dict, optional; for 'vdp' the last column (empty buffer component)
                 is never merged.

        Returns
        -------
        torch.LongTensor, shape (2, #pairs), 0-based cluster indices, sorted by
        decreasing J_merge.
        """
        K = q_of_z.shape[1]
        if opts is not None and opts.get("algorithm") == "vdp":
            K = K - 1  # exclude the buffer component

        if K < 2:
            return torch.empty((2, 0), dtype=torch.long, device=q_of_z.device)

        Q = q_of_z[:, :K]

        if (
            opts is not None
            and opts.get("use_kd_tree", False)
            and data is not None
            and "kdtree" in data
        ):
            Na = torch.tensor(
                [p["N"] for p in data["kdtree"]], dtype=Q.dtype, device=Q.device
            )
            J = Q.T @ (Q * Na.unsqueeze(1))
        else:
            J = Q.T @ Q

        iu = torch.triu_indices(K, K, offset=1, device=q_of_z.device)  # (2, K(K-1)/2)
        scores = J[iu[0], iu[1]]
        order = torch.sort(scores, dim=0, descending=True, stable=True)[1]

        return iu[:, order]
# --------------------------------------------------------------------------------------------------

