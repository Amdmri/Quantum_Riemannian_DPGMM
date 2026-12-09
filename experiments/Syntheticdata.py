# Full factorial comparison on a SYNTHETIC Gaussian-mixture dataset with known ground truth:
# KD-tree-accelerated / plain variational DPGMM (Kurihara), greedy splitting, learned alpha,
# initial_K = 1 (the number of clusters is always chosen by the algorithm).
#
# Synthetic data
# --------------
# For every dimension D in DIMS (16, 32, 64) a ground-truth Gaussian mixture is drawn once
# (seed DATA_SEED):
#   * K_TRUE components with mixing weights ~ Dirichlet(WEIGHT_CONC) (None = equal weights),
#     every component keeps at least MIN_WEIGHT of the mass;
#   * means m_k ~ N(0, s^2 I) with s = SEPARATION / sqrt(2 D), so the expected distance between
#     two means is SEPARATION (in units of the average cluster standard deviation) for every D;
#   * ILL-CONDITIONED covariances Sigma_k = Q_k diag(lambda) Q_k^T with a random rotation Q_k and
#     eigenvalues spaced log-uniformly between 1 and 1/COND_NUMBER, rescaled to trace / D = 1.
# Run r draws a fresh training sample (N_TRAIN points) and a test sample (N_TEST points) from
# this mixture (seed SEEDS[r]); all 8 models of a D use the same sample in run r (paired design).
# Standardisation + a full PCA rotation (no reduction, D components) are fitted on the training
# sample, exactly as for the real datasets, so the first PCA coordinates are the high-variance
# ones (these are the inputs of the PQC). The true parameters are transformed with the same map.
#
# For every D all 2 x 2 x 2 = 8 models are run:
#   KD-tree   : with (use_kd_tree = 1)  /  without (use_kd_tree = 0)
#   M-step    : 'riemannian'  = Kurihara closed-form update + Riemannian (SPD) L-BFGS refinement
#                               (Hosseini & Sra, Math. Programming 2020)
#               'closed_form' = Kurihara's closed-form (Euclidean) update only
#   E-step    : 'closed_form' = mean-field update q(z) = softmax(log_lambda)
#               'pqc'         = amortized posterior q_phi(z|x) from a simulated parameterized
#                               quantum circuit + linear head (QuantumPosterior.py)
#
# Metrics: the same as for the real datasets (active K, E[alpha], free energy, amortization gap,
# time, Accuracy, ARI, NMI, Purity, normalised dispersion), plus ground-truth metrics:
#   K error    = active K - K_TRUE
#   CovErr     = mean affine-invariant distance || log(Sigma_true^-1/2 Sigma_hat Sigma_true^-1/2) ||_F
#                between each true component and the estimated cluster matched to it
#                (Hungarian matching on the confusion matrix; Sigma_hat = B / eta)
#   MeanErr    = mean Euclidean distance between matched true and estimated means
#   LL gap     = held-out log predictive likelihood per test point minus the TRUE log density
#                per test point (an estimate of -KL(p_true || p_model); closer to 0 = better)
#
# Output: four tables, printed at the end and saved separately (next to this script)
#   Table 1-3  <OUT_PREFIX>_table_D16.txt / _D32.txt / _D64.txt   (one row per model)
#   Table 4    <OUT_PREFIX>_table_effects.txt
#              A1. Riemannian vs Euclidean M-step with the closed-form E-step (main result)
#              A2. the same comparison with the PQC E-step
#              B.  PQC E-step vs closed-form E-step
#              cells: mean paired difference | pairs better / pairs | Wilcoxon p | [mark]
#   plus <OUT_PREFIX>_runs.csv with every single run.
#
# Notes
# * Free energies are only compared within pairs (same D, same sample, same KD-tree setting).
# * With a PQC E-step the free energy is F = F* + amortization gap.
# * Change COND_NUMBER (e.g. 1, 10, 100, 1000) to study the effect of ill-conditioning, and
#   SEPARATION to make the clusters overlap more (smaller) or less (larger).
# * Requires main.py / QuantumPosterior.py with Main(m_step=..., e_step=...).


if __name__ == '__main__':

    import os
    import io
    import csv
    import time
    import contextlib
    import numpy as np
    import torch
    from scipy.stats import wilcoxon
    from scipy.optimize import linear_sum_assignment
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    from main import Main

    torch.manual_seed(42)
    np.random.seed(42)

    # ================================================================
    # 1. Configuration
    # ================================================================
    # ---- synthetic ground truth ----
    DIMS        = (16, 32, 64)  # data dimension D (one table each)
    K_TRUE      = 10            # number of true clusters
    N_TRAIN     = 2000          # training points per run
    N_TEST      = 1000          # held-out points per run (for the LL gap)
    SEPARATION  = 6.0           # expected distance between two true means (in cluster std units)
    COND_NUMBER = 100.0         # condition number of every true covariance (1 = spherical)
    WEIGHT_CONC = 5.0           # Dirichlet concentration of the weights (None = equal weights)
    MIN_WEIGHT  = 0.03          # minimum weight of a true component
    DATA_SEED   = 123           # seed of the true mixture parameters

    PCA_DIMS  = DIMS          # (name used by the code below)
    KD_DEPTH  = 4             # KD-tree depth
    SEED      = 42            # seed of the single run (N_RUNS = 1)

    # the 2 x 2 x 2 design (remove an entry to skip it)
    KD_SETTINGS = (1, 0)                        # 1 = with KD-tree, 0 = without
    M_STEPS     = ('riemannian', 'closed_form')
    E_STEPS     = ('pqc', 'closed_form')

    # repeated runs: every run draws a new sample from the same true mixture
    N_RUNS      = 5
    SEEDS       = list(range(N_RUNS)) if N_RUNS > 1 else [SEED]

    QUIET_MODEL = True                          # hide the per-iteration output of the model
    OUT_DIR     = os.path.dirname(os.path.abspath(__file__))
    OUT_PREFIX  = "results_synthetic_comparison"

    # Concentration parameter alpha of the Dirichlet process
    LEARN_ALPHA = True          # True: data-driven alpha (Gamma prior, learned q(alpha))
    ALPHA_PRIOR = (1.0, 1.0)    # Gamma(shape s1, rate s2) prior on alpha
    ALPHA       = 1.0           # fixed value if LEARN_ALPHA = False

    # Riemannian optimisation settings (M-step 'riemannian')
    RIEMANNIAN_OPTS = {
        'enabled':  True,
        'solver':   'lbfgs',   # 'lbfgs' (recommended) or 'sgd'
        'max_iter': 20,        # L-BFGS iterations per M-step
        'memory':   10,        # L-BFGS memory
        'tol_grad': 1e-6,      # stop when the Riemannian gradient norm is below this
        'tol_f':    1e-9,      # stop when the relative decrease of F is below this
        'verbose':  False,
    }

    # Amortized-posterior settings (E-step 'pqc')
    QUANTUM_OPTS = {
        'n_qubits':    4,        # Q: qubits = number of input features (first Q PCA coordinates)
        'n_layers':    3,        # BasicEntanglerLayers
        'angle_scale': 3.14159,  # angle = angle_scale * x_tilde, x_tilde in [0, 1]
        'shots':       0,        # 0 = exact expectations; e.g. 100 = shot noise
        'lr':          0.05,     # Adam learning rate
        'max_steps':   300,      # Adam steps per E-step
        'verbose':     False,
    }

    # from here on everything runs in float64
    torch.set_default_dtype(torch.float64)

    # ================================================================
    # 2. Synthetic Gaussian mixture with known ground truth
    # ================================================================
    def random_rotation(rng, D):
        Q, R = np.linalg.qr(rng.normal(size=(D, D)))
        return Q * np.sign(np.diag(R))

    def make_truth(D):
        """True mixture for dimension D: weights (K,), means (K, D), covariances (K, D, D)."""
        rng = np.random.default_rng(DATA_SEED + D)
        if WEIGHT_CONC is None:
            w = np.full(K_TRUE, 1.0 / K_TRUE)
        else:
            w = rng.dirichlet(np.full(K_TRUE, WEIGHT_CONC))
            w = np.maximum(w, MIN_WEIGHT)
            w = w / w.sum()
        means = rng.normal(size=(K_TRUE, D)) * SEPARATION / np.sqrt(2.0 * D)
        lam = np.logspace(0.0, -np.log10(COND_NUMBER), D)
        lam = lam * D / lam.sum()                                  # trace / D = 1
        covs = np.stack([(Q * lam) @ Q.T for Q in (random_rotation(rng, D) for _ in range(K_TRUE))])
        return w, means, covs

    def sample(truth, n, rng):
        w, means, covs = truth
        z = rng.choice(K_TRUE, size=n, p=w)
        X = np.empty((n, means.shape[1]))
        for k in range(K_TRUE):
            idx = np.where(z == k)[0]
            if len(idx):
                X[idx] = rng.multivariate_normal(means[k], covs[k], size=len(idx))
        return X, z

    def log_density(truth, X):
        """log p_true(x) for every row of X."""
        w, means, covs = truth
        out = np.empty((X.shape[0], K_TRUE))
        for k in range(K_TRUE):
            L = np.linalg.cholesky(covs[k])
            Z = np.linalg.solve(L, (X - means[k]).T)
            out[:, k] = (np.log(w[k]) - 0.5 * (Z ** 2).sum(0)
                         - np.log(np.diag(L)).sum() - 0.5 * X.shape[1] * np.log(2 * np.pi))
        mx = out.max(1, keepdims=True)
        return (mx + np.log(np.exp(out - mx).sum(1, keepdims=True))).ravel()

    TRUTH = {D: make_truth(D) for D in DIMS}

    print("=" * 70)
    print("SYNTHETIC GAUSSIAN-MIXTURE DATASET")
    print("=" * 70)
    print(f"True clusters (K)   : {K_TRUE}")
    print(f"Dimensions (D)      : {', '.join(str(D) for D in DIMS)}")
    print(f"Points per run      : {N_TRAIN} train + {N_TEST} test, {N_RUNS} run(s)")
    print(f"Separation          : {SEPARATION} (expected distance between means, cluster-std units)")
    print(f"Condition number    : {COND_NUMBER} (every true covariance)")
    for D in DIMS:
        print(f"True weights (D={D:<2d}): " + " ".join(f"{x:.3f}" for x in TRUTH[D][0]))
    print("=" * 70)

    def prepare(D, seed):
        """Train/test sample of run `seed`, standardised + PCA-rotated (fitted on train);
        the true parameters are mapped with the same affine transformation."""
        rng = np.random.default_rng(10_000 * D + seed)
        truth = TRUTH[D]
        Xtr, ztr = sample(truth, N_TRAIN, rng)
        Xte, zte = sample(truth, N_TEST, rng)
        sc = StandardScaler().fit(Xtr)
        pca = PCA(n_components=D, random_state=seed).fit(sc.transform(Xtr))
        A = pca.components_ / sc.scale_                            # x' = A x + b
        b = -pca.components_ @ (sc.mean_ / sc.scale_ + pca.mean_)
        f = lambda X_: X_ @ A.T + b
        w, means, covs = truth
        truth_t = (w, means @ A.T + b, np.einsum('ij,kjl,ml->kim', A, covs, A))
        ll_true = float(log_density(truth_t, f(Xte)).mean())
        return (torch.tensor(f(Xtr).T).contiguous(), torch.tensor(f(Xte).T).contiguous(),
                ztr, zte, truth_t, ll_true)

    # ================================================================
    # 3. Helpers: metrics, data, one model run
    # ================================================================
    def clustering_accuracy(y_true, y_pred):
        classes, clusters = np.unique(y_true), np.unique(y_pred)
        cont = np.zeros((len(classes), len(clusters)), dtype=np.int64)
        for i, c in enumerate(classes):
            for j, k in enumerate(clusters):
                cont[i, j] = np.sum((y_true == c) & (y_pred == k))
        row, col = linear_sum_assignment(-cont)
        return float(cont[row, col].sum() / len(y_true))

    def overall_purity(y_true, y_pred):
        cp = [np.bincount(y_true[y_pred == k]).max() / np.sum(y_pred == k) for k in np.unique(y_pred)]
        lp = [np.bincount(y_pred[y_true == c]).max() / np.sum(y_true == c) for c in np.unique(y_true)]
        return 0.5 * (float(np.mean(cp)) + float(np.mean(lp)))

    def dispersion(Xn, labels):
        tot = 0.0
        for k in np.unique(labels):
            Xk = Xn[labels == k]
            if len(Xk) > 1:
                tot += float(((Xk - Xk.mean(0)) ** 2).sum())
        return tot

    def sym_sqrt_inv(S):
        w, V = np.linalg.eigh(S)
        return (V / np.sqrt(w)) @ V.T

    def airm(S_true, S_hat):
        """Affine-invariant distance || log(S_true^-1/2 S_hat S_true^-1/2) ||_F."""
        P = sym_sqrt_inv(S_true)
        ev = np.linalg.eigvalsh(P @ S_hat @ P)
        return float(np.sqrt(np.sum(np.log(np.clip(ev, 1e-300, None)) ** 2)))

    def recovery(res, y_true, lab, truth_t):
        """Match true components to estimated clusters (Hungarian on the confusion matrix)
        and return mean covariance (AIRM) and mean errors over the matched pairs."""
        hp = res['hp_posterior']
        clusters = np.unique(lab)
        cont = np.array([[np.sum((y_true == k) & (lab == c)) for c in clusters] for k in range(K_TRUE)])
        rows_, cols_ = linear_sum_assignment(-cont)
        ce, me = [], []
        for k, j in zip(rows_, cols_):
            c = int(clusters[j])
            S_hat = (hp['B'][c] / hp['eta'][c]).detach().cpu().numpy()
            m_hat = hp['m'][:, c].detach().cpu().numpy()
            ce.append(airm(truth_t[2][k], S_hat))
            me.append(float(np.linalg.norm(m_hat - truth_t[1][k])))
        # unmatched true components (fewer clusters than K_TRUE) count with the error of the
        # matched worst case, so merging true clusters is penalised
        miss = K_TRUE - len(ce)
        if miss > 0 and ce:
            ce += [max(ce)] * miss
            me += [max(me)] * miss
        return (float(np.mean(ce)) if ce else float('nan'), float(np.mean(me)) if me else float('nan'))

    def run_model(given_data, y_true, kd, m_step, e_step, seed, Xte, truth_t, ll_true):
        torch.manual_seed(seed); np.random.seed(seed)
        model = Main(m_step=m_step, e_step=e_step)
        model.helper.dtype = torch.float64
        model.kdtree_partition.depth = KD_DEPTH
        opts = {'algorithm': 'vdp', 'initial_K': 1, 'do_greedy': 1, 'do_sort': 1, 'seed': seed,
                'use_kd_tree': kd, 'get_q_of_z': 1, 'get_log_likelihood': 0,
                'threshold': 1e-5, 'ite': float('inf'), 'do_split': 0, 'do_merge': 0,
                'recursive_expanding_depth': 2, 'recursive_expanding_threshold': 1e-1,
                'recursive_expanding_frequency': 3, 'max_target_ratio': 0.5,
                'init_of_split': 'pc', 'collapsed_means': 0, 'weight': 1, 'sis': 0,
                'learn_alpha': LEARN_ALPHA, 'alpha_prior': ALPHA_PRIOR}
        if not LEARN_ALPHA:
            opts['alpha'] = ALPHA
        if m_step == 'riemannian':
            opts['riemannian'] = dict(RIEMANNIAN_OPTS)
        if e_step != 'closed_form':
            opts['quantum'] = dict(QUANTUM_OPTS)
        t0 = time.time()
        if QUIET_MODEL:
            with contextlib.redirect_stdout(io.StringIO()):
                res = model.vdpgm(given_data, opts)
        else:
            res = model.vdpgm(given_data, opts)
        wall = time.time() - t0
        q = res['q_of_z']
        q = q if torch.is_tensor(q) else torch.tensor(q)
        lab = q.argmax(1).numpy()
        n = len(y_true)
        sizes = q.sum(0).detach().numpy()
        Xn = given_data.numpy().T
        d_true = dispersion(Xn, y_true)
        K = int(res['K'])
        cov_err, mean_err = recovery(res, y_true, lab, truth_t)
        o_nokd = dict(res['opts']); o_nokd['use_kd_tree'] = 0
        ll_model = float(model.utils.mk_log_likelihood({'given_data': Xte}, res['hp_posterior'],
                                                       res['hp_prior'], o_nokd)) / Xte.shape[1]
        active = int((sizes > 0.005 * n).sum())
        return dict(
            kerr=active - K_TRUE, cov_err=cov_err, mean_err=mean_err, ll_gap=ll_model - ll_true,
            K=K, active=int((sizes > 0.005 * n).sum()), alpha=float(res['alpha']),
            F=float(res['free_energy']),
            gap=float(res.get('amortization_gap', 0.0)) / n,          # per point
            n_params=(res['posterior_params']['n_params'] if e_step != 'closed_form' else n * K),
            time=wall, acc=clustering_accuracy(y_true, lab),
            ari=adjusted_rand_score(y_true, lab), nmi=normalized_mutual_info_score(y_true, lab),
            pur=overall_purity(y_true, lab),
            nd=(dispersion(Xn, lab) / d_true) if d_true > 0 else 1.0)

    # ================================================================
    # 4. Run the 2 x 2 x 2 design for every PCA dimension
    # ================================================================
    MODELS = [(kd, m, e) for kd in KD_SETTINGS for m in M_STEPS for e in E_STEPS]
    rows_out, var_of = [], {}
    total = len(PCA_DIMS) * len(SEEDS) * len(MODELS)
    done = 0
    t_all = time.time()
    for D in PCA_DIMS:
        for seed in SEEDS:
            given_data, Xte, y_true, _, truth_t, ll_true = prepare(D, seed)
            var = 100.0
            for kd, m, e in MODELS:
                done += 1
                tag = f"D={D:<3d} seed={seed:<3d} kd={kd} M={m:<11s} E={e:<11s}"
                try:
                    r = run_model(given_data, y_true, kd, m, e, seed, Xte, truth_t, ll_true)
                except Exception as ex:                       # keep going if one run fails
                    print(f"  [{done:>3}/{total}] {tag}  FAILED: {ex}")
                    continue
                r.update(D=D, seed=seed, kd=kd, m_step=m, e_step=e, N=N_TRAIN, var=var)
                rows_out.append(r)
                print(f"  [{done:>3}/{total}] {tag} active={r['active']:<3d} F={r['F']:.1f} "
                      f"ARI={r['ari']:.4f} NMI={r['nmi']:.4f} CovErr={r['cov_err']:.3f} "
                      f"LLgap={r['ll_gap']:.3f} t={r['time']:.1f}s")
    print(f"\nAll runs finished in {time.time() - t_all:.1f} s")

    # ================================================================
    # 5. Table helpers
    # ================================================================
    def fmt_table(headers, body, aligns=None):
        """Plain-text table with automatic column widths."""
        cols = len(headers)
        aligns = aligns or (['<'] * cols)
        w = [max(len(str(headers[i])), *(len(str(r[i])) for r in body)) for i in range(cols)]
        line = lambda r: "  " + "  ".join(f"{str(r[i]):{aligns[i]}{w[i]}}" for i in range(cols))
        sep = "  " + "  ".join("-" * w[i] for i in range(cols))
        return [line(headers), sep] + [line(r) for r in body]

    def msd(vals, fmt):
        v = np.asarray(vals, float)
        if len(v) == 0:
            return "-"
        if len(v) == 1:
            return fmt.format(v[0])
        return f"{fmt.format(v.mean())} +- {fmt.format(v.std(ddof=1))}"

    def sel(**kw):
        return [r for r in rows_out if all(r[k] == v for k, v in kw.items())]

    alpha_txt = f"learned alpha, prior Gamma{ALPHA_PRIOR}" if LEARN_ALPHA else f"fixed alpha={ALPHA}"
    run_txt = (f"single sample (seed {SEED})" if N_RUNS == 1 else
               f"mean +- sd over {N_RUNS} independent samples")
    synth_txt = (f"K_true = {K_TRUE}, N = {N_TRAIN} (+{N_TEST} test), separation {SEPARATION}, "
                 f"condition number {COND_NUMBER:g}")
    tables = {}

    # ================================================================
    # 6. Tables 1-3: all models for one PCA dimension
    # ================================================================
    for t_no, D in enumerate(PCA_DIMS, 1):
        head = ["#", "KD-tree", "M-step", "E-step", "Active K", "E[alpha]", "Free energy",
                "Gap/pt", "Time (s)", "Acc", "ARI", "NMI", "Purity", "CovErr", "MeanErr", "LL gap"]
        body = []
        for i, (kd, m, e) in enumerate(MODELS, 1):
            rs = sel(D=D, kd=kd, m_step=m, e_step=e)
            if not rs:
                body.append([i, "yes" if kd else "no", m, e] + ["failed"] + [""] * 11)
                continue
            g = lambda k, f: msd([r[k] for r in rs], f)
            body.append([i, "yes" if kd else "no",
                         "Riemannian" if m == 'riemannian' else "Euclidean",
                         "PQC" if e == 'pqc' else "closed-form",
                         g('active', "{:.1f}" if N_RUNS > 1 else "{:.0f}"), g('alpha', "{:.3f}"),
                         g('F', "{:.1f}"), g('gap', "{:.3f}") if e == 'pqc' else "-",
                         g('time', "{:.1f}"), g('acc', "{:.4f}"), g('ari', "{:.4f}"),
                         g('nmi', "{:.4f}"), g('pur', "{:.4f}"), g('cov_err', "{:.3f}"),
                         g('mean_err', "{:.3f}"), g('ll_gap', "{:.3f}")])
        lines = [f"TABLE {t_no} - SYNTHETIC Gaussian mixture, D = {D} ({synth_txt})",
                 f"  greedy VDPGM, initial_K = 1, {alpha_txt}; {run_txt}; "
                 f"PQC = {QUANTUM_OPTS['n_qubits']} qubits, {QUANTUM_OPTS['n_layers']} layers"]
        lines += fmt_table(head, body, ['>', '<', '<', '<'] + ['>'] * 12)
        lines += ["  Gap/pt = amortization gap (F - F*) per point, PQC only. CovErr = affine-invariant distance of",
                  "  matched true / estimated covariances, MeanErr = distance of matched means (lower = better);",
                  "  LL gap = test log-likelihood per point minus the true log density (closer to 0 = better).",
                  "  Free energies are comparable only between rows with the same KD-tree setting."]
        tables[f"D{D}"] = lines

    # ================================================================
    # 7. Table 4: effects of the Riemannian M-step and of the PQC E-step
    # ================================================================
    def pairs(factor, a, b, key, D=None, where=None):
        """Paired differences a - b of `key`, matching all other factors, D and seed.
        where = dict of fixed factor values (e.g. {'e_step': 'closed_form'})."""
        out_ = []
        for r in rows_out:
            if r[factor] != a or (D is not None and r['D'] != D):
                continue
            if where and any(r[k] != v for k, v in where.items()):
                continue
            match = [s for s in rows_out if s[factor] == b and all(
                s[k] == r[k] for k in ('D', 'seed', 'kd', 'm_step', 'e_step') if k != factor)]
            if match:
                out_.append((r[key], match[0][key]))
        return out_

    def pstats(pr, better):
        if not pr:
            return None
        a = np.array([x for x, _ in pr], float); b = np.array([y for _, y in pr], float)
        d = a - b
        tol = 1e-9 * max(1.0, float(np.abs(a).max()))
        good = d if better == 'higher' else -d
        w, l = int((good > tol).sum()), int((good < -tol).sum())
        d0 = np.where(np.abs(d) <= tol, 0.0, d)
        try:
            p = float(wilcoxon(d0, zero_method='wilcox').pvalue) if w + l > 0 else 1.0
        except ValueError:
            p = 1.0
        return dict(mean=float(d.mean()), w=w, l=l, n=len(d), p=p)

    def mark(st):
        if st is None:
            return " "
        n, w, l, p = st['n'], st['w'], st['l'], st['p']
        if (p < 0.05 or (w == n and n >= 5)) and w > l:
            return "+"
        if (p < 0.05 or (l == n and n >= 5)) and l > w:
            return "-"
        return "(+)" if w > l else ("(-)" if l > w else "0")

    def cell(st, fmt):
        if st is None:
            return "-"
        return f"{fmt.format(st['mean'])} {st['w']}/{st['n']} p={st['p']:.3f} [{mark(st)}]"

    VERDICT = {"+": "YES", "(+)": "TREND", "0": "NO EFFECT", "(-)": "WORSE (trend)",
               "-": "WORSE", " ": ""}

    def ratio(factor, a, b, key, D=None, where=None):
        pr = [(x, y) for x, y in pairs(factor, a, b, key, D, where) if y > 0]
        return f"x {np.mean([x / y for x, y in pr]):.2f}" if pr else "-"

    cols = [f"D = {D}" for D in PCA_DIMS] + ["all D (pooled)"]
    Ds = list(PCA_DIMS) + [None]

    def effect_block(title, factor, a, b, specs, extra, where=None):
        body = []
        for lab, key, better, fmt in specs:
            sts = [pstats(pairs(factor, a, b, key, D, where), better) for D in Ds]
            body.append([lab] + [cell(s, fmt) for s in sts] + [VERDICT[mark(sts[-1])]])
        body += extra
        return [title] + fmt_table(["Quantity"] + cols + ["verdict"], body,
                                   ['<'] + ['>'] * len(cols) + ['<'])

    lines = [f"TABLE 4 - EFFECTS on the SYNTHETIC Gaussian mixture ({synth_txt}); {run_txt}",
             "  cells: mean paired difference | pairs better / pairs | Wilcoxon p | [mark];"
             "  verdict from the pooled column", ""]
    if 'riemannian' in M_STEPS and 'closed_form' in M_STEPS:
        n_pairs = len(KD_SETTINGS) * len(SEEDS)
        specsA = [("Free energy (lower = better optimum)", 'F', 'lower', "{:+.1f}"),
                  ("ARI", 'ari', 'higher', "{:+.4f}"),
                  ("NMI", 'nmi', 'higher', "{:+.4f}"),
                  ("Accuracy", 'acc', 'higher', "{:+.4f}"),
                  ("Purity", 'pur', 'higher', "{:+.4f}"),
                  ("Covariance error (lower)", 'cov_err', 'lower', "{:+.3f}"),
                  ("Mean error (lower)", 'mean_err', 'lower', "{:+.3f}"),
                  ("Test LL gap to truth (higher)", 'll_gap', 'higher', "{:+.3f}")]
        partsA = [('A1', 'closed_form', "CLOSED-FORM E-STEP  (main result)"),
                  ('A2', 'pqc', "PQC E-STEP")]
        for tagA, e_fixed, e_txt in partsA:
            if e_fixed not in E_STEPS:
                continue
            wh = {'e_step': e_fixed}
            extra = [["Run time Riemannian / Euclidean"] +
                     [ratio('m_step', 'riemannian', 'closed_form', 'time', D, wh) for D in Ds] + ["COST"],
                     ["Active K (Riemannian - Euclidean)"] +
                     [cell(pstats(pairs('m_step', 'riemannian', 'closed_form', 'active', D, wh), 'higher'),
                           "{:+.2f}").rsplit(' [', 1)[0] for D in Ds] + ["INFO"]]
            lines += effect_block(
                f"{tagA}. RIEMANNIAN vs EUCLIDEAN M-STEP, with the {e_txt}   "
                f"[pairs per D = KD-tree x runs = {n_pairs}; same data, same KD-tree]",
                'm_step', 'riemannian', 'closed_form', specsA, extra, where=wh)
            lines.append("")
    if 'pqc' in E_STEPS and 'closed_form' in E_STEPS:
        n_pairs = len(KD_SETTINGS) * len(M_STEPS) * len(SEEDS)
        gap_cells, par_cells = [], []
        for D in Ds:
            P = [r for r in rows_out if r['e_step'] == 'pqc' and (D is None or r['D'] == D)]
            C = [r for r in rows_out if r['e_step'] == 'closed_form' and (D is None or r['D'] == D)]
            gap_cells.append(f"{np.mean([r['gap'] for r in P]):.3f}" if P else "-")
            par_cells.append(f"{np.mean([r['n_params'] for r in P]):.0f} vs {np.mean([r['n_params'] for r in C]):.0f}"
                             if P and C else "-")
        extra = [["Amortization gap per point (PQC)"] + gap_cells + ["COST"],
                 ["Posterior params: PQC vs mean-field"] + par_cells + ["GAIN"],
                 ["Run time PQC / closed-form"] + [ratio('e_step', 'pqc', 'closed_form', 'time', D)
                                                  for D in Ds] + ["COST"]]
        lines += effect_block(
            f"B. PQC E-STEP vs CLOSED-FORM E-STEP   "
            f"[pairs per D = KD-tree x M-step x runs = {n_pairs}; same data, same KD-tree, same M-step]",
            'e_step', 'pqc', 'closed_form',
            [("Free energy (lower; PQC incl. gap)", 'F', 'lower', "{:+.1f}"),
             ("ARI", 'ari', 'higher', "{:+.4f}"),
             ("NMI", 'nmi', 'higher', "{:+.4f}"),
             ("Accuracy", 'acc', 'higher', "{:+.4f}"),
             ("Purity", 'pur', 'higher', "{:+.4f}"),
             ("Covariance error (lower)", 'cov_err', 'lower', "{:+.3f}"),
             ("Mean error (lower)", 'mean_err', 'lower', "{:+.3f}"),
             ("Test LL gap to truth (higher)", 'll_gap', 'higher', "{:+.3f}")], extra)
        lines.append("")
    lines += ["  Marks: [+] clear gain (p < 0.05, or better in all pairs with >= 5 pairs)  [(+)] gain, not",
              "         significant  [0] no effect  [(-)] loss, not significant  [-] clear loss.",
              "  With few pairs per D (fewer than 6) a single dimension cannot reach p < 0.05; use the pooled",
              "  column or a larger N_RUNS."]
    tables["effects"] = lines

    # ================================================================
    # 8. Save every run and the four tables; print the tables
    # ================================================================
    keys = ['D', 'seed', 'kd', 'm_step', 'e_step', 'N', 'K', 'active', 'kerr', 'alpha', 'F', 'gap',
            'n_params', 'time', 'acc', 'ari', 'nmi', 'pur', 'nd', 'cov_err', 'mean_err', 'll_gap']
    saved = []
    if rows_out:
        p = os.path.join(OUT_DIR, f"{OUT_PREFIX}_runs.csv")
        with open(p, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows({k: r[k] for k in keys} for r in rows_out)
        saved.append(p)
    for name, lines in tables.items():
        p = os.path.join(OUT_DIR, f"{OUT_PREFIX}_table_{name}.txt")
        with open(p, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")
        saved.append(p)

    width = max(len(l) for lines in tables.values() for l in lines)
    for name, lines in tables.items():
        print("\n" + "=" * width)
        print("\n".join(lines))
    print("=" * width)
    print("\nSaved:")
    for p in saved:
        print(f"  {p}")