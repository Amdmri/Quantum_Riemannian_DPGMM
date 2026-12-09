import os
import sys
import time
import torch

# ------------------------------------------------------------------
# Project layout
#   main.py
#   src/          Helper.py, KDTreePartition.py, Q_of_Z.py, QuantumPosterior.py,
#                 RiemannianHelper.py, RiemannianSPD.py, VDPGMUtils.py
#   experiments/  one script per dataset (its  if __name__ == '__main__':  block)
# The folders are put on the import path so that the modules in 'src' can keep
# importing each other by name (e.g. "from Helper import Helper") and the
# experiment scripts can keep using "from main import Main".
# ------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
for _p in (SRC_DIR, ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Helper import Helper
from VDPGMUtils import VDPGMUtils
from KDTreePartition import KDTreePartitioner
from Q_of_Z import VDPGM_QZ
from RiemannianHelper import RiemannianHelper
from QuantumPosterior import QuantumEStep, QuantumQZ, make_quantum_helper


class Main:
    def __init__(self, m_step="closed_form", e_step="closed_form"):
        """
        m_step : "closed_form"  -> original Kurihara VDPGM M-step
                 "riemannian"   -> closed-form M-step followed by Riemannian (SPD)
                                   refinement of (m_c, B_c), Hosseini & Sra (2020).
                                   Tune it with opts['riemannian'] (see vdpgm()).
        e_step : "closed_form"  -> original mean-field update q(z) = softmax(log_lambda)
                 "pqc"          -> amortized posterior q_phi(z|x): simulated parameterized
                                   quantum circuit + linear head (QuantumPosterior.py)
                 "mlp"          -> same head, matched classical tanh encoder (baseline)
                 "linear"       -> same head, no encoder (softmax-regression baseline)
                                   Tune them with opts['quantum'] (see vdpgm()).
        """
        if m_step not in ("closed_form", "riemannian"):
            raise ValueError(f"unknown m_step: {m_step}")
        if e_step not in ("closed_form", "pqc", "mlp", "linear"):
            raise ValueError(f"unknown e_step: {e_step}")
        self.m_step = m_step
        self.e_step = e_step

        base = RiemannianHelper if m_step == "riemannian" else Helper
        if e_step == "closed_form":
            self.estep = None
            self.helper = base(dtype=torch.float64) if m_step == "riemannian" else base()
        else:
            self.estep = QuantumEStep(dtype=torch.float64)
            self.helper = make_quantum_helper(base, self.estep, dtype=torch.float64)

        self.kdtree_partition = KDTreePartitioner(
            depth=4,
            helper=self.helper
        )

        if self.estep is None:
            self.q_of_z_utils = VDPGM_QZ(helper=self.helper)
        else:
            self.q_of_z_utils = QuantumQZ(helper=self.helper, estep=self.estep)

        self.utils = VDPGMUtils(
            helper=self.helper,
            QZ=self.q_of_z_utils,
            kd_tree=self.kdtree_partition
        )

    def vdpgm(self, given_data, opts=None):
        """
        Parameters
        ----------
        given_data : torch.Tensor
            Data matrix of shape (D, N).
        opts : dict, optional
            Options dictionary.

        Returns
        -------
        results : dict
            Dictionary containing model outputs.
        """
        start_time = time.time()

        if opts is None:
            opts = {}

        results = {}

        # ------------------------------------------------------------
        # Convert sparse input to dense if needed
        # ------------------------------------------------------------
        if given_data.is_sparse:
            given_data = given_data.to_dense()

        # ------------------------------------------------------------
        # Default options
        # ------------------------------------------------------------
        opts.setdefault('algorithm', 'vdp')
        opts.setdefault('collapsed_means', 0)
        opts.setdefault('do_sort', 0)
        opts.setdefault('get_q_of_z', 0)
        opts.setdefault('weight', 1)
        opts.setdefault('get_log_likelihood', 0)
        opts.setdefault('use_kd_tree', 1)
        opts.setdefault('threshold', 1.0e-5)
        opts.setdefault('sis', 0)
        opts.setdefault('initial_depth', 4)
        opts.setdefault('initial_K', 1)
        opts.setdefault('ite', float('inf'))
        opts.setdefault('do_split', 0)
        opts.setdefault('do_merge', 0)
        opts.setdefault('do_greedy', 0)
        opts.setdefault('max_target_ratio', 0.5)
        opts.setdefault('init_of_split', 'pc')
        opts.setdefault('recursive_expanding_depth', 2)
        opts.setdefault('recursive_expanding_threshold', 1.0e-1)
        opts.setdefault('recursive_expanding_frequency', 3)

        # Riemannian (Hosseini & Sra 2020) refinement of the cluster parameters.
        # Only used when Main(m_step="riemannian").  Keys (all optional):
        #   solver: "lbfgs" | "sgd",  max_iter, memory, tol_grad, tol_f   (L-BFGS)
        #   sgd_epochs, sgd_batch_size, sgd_lr, sgd_lr_final              (SGD)
        #   verbose
        if self.m_step == "riemannian":
            opts.setdefault('riemannian', {})
            opts['riemannian'].setdefault('enabled', True)
            opts['riemannian'].setdefault('solver', 'lbfgs')
            opts['riemannian'].setdefault('max_iter', 20)

        # Data-driven concentration parameter (Blei & Jordan 2006):
        #   opts['learn_alpha'] = True   -> alpha ~ Gamma(s1, s2), q(alpha) learned
        #   opts['alpha_prior'] = (s1, s2)  shape / rate of the Gamma prior
        # With learn_alpha = False (default) alpha = opts['alpha'] stays fixed.
        opts.setdefault('learn_alpha', False)
        opts.setdefault('alpha_prior', (1.0, 1.0))

        # Amortized (quantum / classical) E-step, used if Main(e_step != 'closed_form').
        # All keys optional (defaults in QuantumPosterior.QUANTUM_DEFAULTS):
        #   opts['quantum'] = {'n_qubits': 4, 'n_layers': 3, 'angle_scale': pi, 'shots': 0,
        #                      'lr': 0.05, 'max_steps': 300, 'tol': 1e-6, 'verbose': False}
        if self.estep is not None:
            opts.setdefault('quantum', {})
            opts['quantum']['kind'] = self.e_step

        # ------------------------------------------------------------
        # Random seed handling
        # ------------------------------------------------------------
        if 'seed' in opts:
            torch.manual_seed(int(opts['seed']))
        else:
            results['seed'] = torch.initial_seed()

        # ------------------------------------------------------------
        # Construct data structure
        # ------------------------------------------------------------
        data = {
            'given_data': given_data
        }

        if opts['use_kd_tree']:
            partitions = self.kdtree_partition.init_kdtree_partitions(given_data)
            data['kdtree'] = partitions

        # ------------------------------------------------------------
        # Prior hyperparameters
        # ------------------------------------------------------------
        hp_prior = self.helper.mk_hp_prior(data, opts)

        if self.estep is not None:
            # feature scaling from all data, fresh circuit / head parameters
            self.estep.reset(given_data, opts)

        # ------------------------------------------------------------
        # Posterior-only mode
        # ------------------------------------------------------------
        if 'hp_posterior' in opts:
            opts['use_kd_tree'] = 0

            if opts['get_q_of_z']:
                results['q_of_z'], _, _ = self.q_of_z_utils.mk_q_of_z(
                    data,
                    opts['hp_posterior'],
                    opts['hp_prior'],
                    opts
                )

            if opts['get_log_likelihood']:
                results['log_likelihood'] = self.utils.mk_log_likelihood(
                    data,
                    opts['hp_posterior'],
                    opts['hp_prior'],
                    opts
                )

            if 'test_data' in opts:
                results['predictive_posterior'] = self.utils.log_predictive_dist(
                    data,
                    opts['q_of_z'],
                    opts['hp_posterior'],
                    opts['hp_prior'],
                    opts
                )

            return results

        # ------------------------------------------------------------
        # Initialize q(z)
        # ------------------------------------------------------------
        if opts['sis'] > 0:
            q_of_z = self.q_of_z_utils.sequential_importance_sampling(
                data,
                hp_prior,
                opts
            )
        elif 'q_of_z' in opts:
            q_of_z = opts['q_of_z']
        else:
            q_of_z = self.q_of_z_utils.rand_q_of_z(
                data,
                opts['initial_K'],
                opts
            )

        # ------------------------------------------------------------
        # Initial posterior hyperparameters
        # ------------------------------------------------------------
        hp_posterior = self.helper.mk_hp_posterior(
            data,
            q_of_z,
            hp_prior,
            opts
        )

        # ------------------------------------------------------------
        # Main optimization
        # ------------------------------------------------------------
        if opts['do_greedy']:
            free_energy, hp_posterior, data = self.utils.greedy(
                data,
                hp_posterior,
                hp_prior,
                opts
            )
        else:
            free_energy, hp_posterior, data = self.utils.split_merge(
                data,
                hp_posterior,
                hp_prior,
                opts
            )

        # ------------------------------------------------------------
        # Populate results
        # ------------------------------------------------------------
        results['algorithm'] = opts['algorithm']
        results['elapsed_time'] = time.time() - start_time
        results['free_energy'] = free_energy
        results['hp_prior'] = hp_prior
        results['hp_posterior'] = hp_posterior
        results['K'] = hp_posterior['eta'].numel()
        # concentration parameter: E[alpha] (learned) or the fixed value
        results['alpha'] = hp_posterior.get('E_alpha', hp_prior['alpha'])
        if 'alpha_w1' in hp_posterior:
            results['alpha_posterior'] = (hp_posterior['alpha_w1'], hp_posterior['alpha_w2'])
        results['opts'] = opts

        if opts['get_q_of_z']:
            results['q_of_z'], _, _ = self.q_of_z_utils.mk_q_of_z(
                data,
                hp_posterior,
                hp_prior,
                opts
            )

        if opts['use_kd_tree']:
            results['q_of_z'] = self.helper.mk_non_kdtree_q_of_z(
                data,
                results['q_of_z']
            )

        if self.estep is not None:
            # amortized posterior: final parameters and diagnostics
            fe = self.estep
            results['e_step'] = self.e_step
            results['q_of_z_amortized'] = fe.predict_points(given_data)   # q_phi(z|x_n), (N, K)
            results['posterior_params'] = dict(
                encoder=fe.net.state(), W=fe.W.clone(), b=fe.b.clone(),
                n_params=fe.n_params(fe.W.shape[0]), kind=fe.net.kind)
            # F (reported free energy) = F* + sum_a N_a KL(q_a || r*_a);  gap = F - F*
            F_star, _ = self.helper.mk_free_energy_collapsed(data, hp_posterior, hp_prior, opts)
            results['free_energy_collapsed'] = float(F_star)
            results['amortization_gap'] = float(free_energy) - float(F_star)
            results['estep_fits'] = fe.n_fits
            results['estep_time'] = fe.fit_time

        if opts['get_log_likelihood']:
            results['log_likelihood'] = self.utils.mk_log_likelihood(
                data,
                hp_posterior,
                hp_prior,
                opts
            )

        return results
#===================================================================================


# ***********************************************************************************
# Experiment runner
# ===================================================================================
# Every dataset has its own script in the folder 'experiments', e.g.
#     experiments/Curet.py, experiments/KTH-TIPS.py, experiments/Kylberg(6class).py,
#     experiments/Kylberg(Fulldataset).py, experiments/SuroTex.py, experiments/Syntheticdata.py
# Each script contains the complete  if __name__ == '__main__':  block of that dataset and
# imports the model with  "from main import Main".
#
# Usage (from any folder):
#     python main.py                        -> runs the experiment(s) in DEFAULT_EXPERIMENTS
#     python main.py SuroTex                -> runs experiments/SuroTex.py
#     python main.py SuroTex KTH-TIPS       -> runs both, one after the other
#     python main.py all                    -> runs every script in 'experiments'
#     python main.py --list                 -> lists the available experiments
# Names are matched ignoring case, '.py', spaces, '-', '_' and brackets, so
# "kth-tips", "KTH_TIPS" and "kthtips" all select KTH-TIPS.py, and "kylberg6class"
# selects "Kylberg(6class).py". A unique beginning of a name is enough
# (e.g. "synthetic" -> Syntheticdata.py, "curet" -> Curet.py).
# ===================================================================================

EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")
DEFAULT_EXPERIMENTS = ["SuroTex"]       # used when no name is given on the command line


def _key(name):
    """Normalized experiment name: lower case, letters and digits only."""
    name = os.path.splitext(os.path.basename(name))[0]
    return "".join(ch for ch in name.lower() if ch.isalnum())


def available_experiments(exp_dir=EXPERIMENTS_DIR):
    """List of (display name, path) of the scripts in the experiments folder."""
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError(f"experiments folder not found: {exp_dir}")
    return [(os.path.splitext(f)[0], os.path.join(exp_dir, f))
            for f in sorted(os.listdir(exp_dir))
            if f.endswith(".py") and not f.startswith("_")]


def find_experiment(name, experiments):
    """Return the path of the experiment that matches `name` (exact, then unique prefix)."""
    k = _key(name)
    exact = [p for n, p in experiments if _key(n) == k]
    if exact:
        return exact[0]
    prefix = [(n, p) for n, p in experiments if _key(n).startswith(k)] if k else []
    if len(prefix) == 1:
        return prefix[0][1]
    known = ", ".join(n for n, _ in experiments)
    if len(prefix) > 1:
        raise SystemExit(f"Experiment name '{name}' is ambiguous: "
                         f"{', '.join(n for n, _ in prefix)}")
    raise SystemExit(f"Unknown experiment '{name}'. Available: {known}")


def run_experiment(path):
    """Execute experiments/<name>.py as if it were started directly, so that its
    if __name__ == '__main__': block runs. Inside the script, __file__ is its own
    path, so outputs written next to the script land in the 'experiments' folder."""
    import runpy
    print("#" * 70)
    print(f"# EXPERIMENT: {os.path.splitext(os.path.basename(path))[0]}  ({path})")
    print("#" * 70)
    runpy.run_path(path, run_name="__main__")


if __name__ == '__main__':
    experiments = available_experiments()
    args = sys.argv[1:]

    if args and args[0] in ("--list", "-l"):
        print("Available experiments:")
        for n, _ in experiments:
            print(f"  {n}")
        sys.exit(0)

    names = args or DEFAULT_EXPERIMENTS
    if len(names) == 1 and names[0].lower() == "all":
        selected = [p for _, p in experiments]
    else:
        selected = [find_experiment(n, experiments) for n in names]

    for path in selected:
        run_experiment(path)
