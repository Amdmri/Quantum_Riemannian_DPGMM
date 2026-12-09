# KTH-TIPS texture dataset (pretrained deep features): all experiments reported in the paper.
# Greedy variational DPGMM (Kurihara): initial_K = 1, learned alpha; the number of clusters is
# always chosen by the algorithm. The script has two parts; each can be switched on or off.
#
# PART A - full factorial comparison (RUN_FACTORIAL)                 -> results_kth_tips_full_*
#   For every PCA dimension D in PCA_DIMS (16, 32, 64) all 2 x 2 x 2 = 8 models are run:
#     KD-tree   : with (use_kd_tree = 1)  /  without (use_kd_tree = 0)
#     M-step    : 'riemannian'  = Kurihara closed-form update + Riemannian (SPD) L-BFGS refinement
#                                 (Hosseini & Sra, Math. Programming 2020)
#                 'closed_form' = Kurihara's closed-form (Euclidean) update only
#     E-step    : 'closed_form' = mean-field update q(z) = softmax(log_lambda)
#                 'pqc'         = amortized posterior q_phi(z|x) from a simulated parameterized
#                                 quantum circuit + linear head (QuantumPosterior.py)
#   Runs: N_RUNS = 1: one run per model on all 810 images (seed SEED); N_RUNS > 1: run r uses a
#   stratified random subsample (SUBSAMPLE_FRAC of every class, seed SEEDS[r]); standardisation +
#   PCA are re-fitted on it; ALL 8 models of a D use the same subsample in run r (paired design).
#   Output (next to this script):
#     Table 1-3  results_kth_tips_full_table_D16.txt / _D32.txt / _D64.txt
#                one row per model: active K, E[alpha], free energy F, amortization gap F - F*
#                (PQC only), time, Accuracy, ARI, NMI, Purity, normalised dispersion
#     Table 4    results_kth_tips_full_table_effects.txt
#                A1. Riemannian vs Euclidean M-step with the closed-form E-step (main result)
#                A2. the same comparison with the PQC E-step
#                B.  PQC vs closed-form E-step
#                cells: mean paired difference | pairs better / pairs | Wilcoxon p | [mark]
#     results_kth_tips_full_runs.csv with every single run.
#
# PART B - supporting experiments on held-out images (RUN_EXP_R1 / R2 / Q) -> results_kth_tips_claims_*
#   R1  convergence, per-M-step gain, held-out likelihood (both M-steps): for each D and seed a
#       stratified train/test split (TEST_FRAC per class), standardisation + PCA fitted on the
#       training images only; VB iterations, free-energy traces, F* before / after every
#       Riemannian M-step, final F, held-out log predictive likelihood, active K, ARI/NMI/Acc,
#       median log10 condition number of the cluster covariances.
#   R2  stability across initialisations: all images, init_of_split = 'rnd', both M-steps with
#       the same seed; spread of F, ARI and K over the seeds.
#   Q   amortized posterior on new points: the model is trained on the training images with each
#       E-step in Q_E_STEPS ('closed_form', 'pqc', 'mlp' = tanh encoder, 'linear' = softmax
#       regression; same head and same n_qubits input features). On the TEST images:
#         * amortized assignment q_phi(z|x) without any inference;
#         * reference: optimal closed-form responsibilities r*(z|x) computed with the SAME fitted
#           global factors (mixture components) of the trained model;
#         * test amortization gap mean_n KL(q_phi(.|x_n) || r*_n), agreement of the argmax with
#           r* ("Agreement with optimal r* (test)"), ARI / NMI / Acc, time per test point;
#         * training free energy F, F*, gap F - F*, number of posterior parameters.
#   Output: results_kth_tips_claims_runs.csv, _traces.csv, _mgain.csv and _summary.txt (all
#   printed tables, ending with the OVERALL EFFECT table).
#
# Notes
# * Free energies are only compared within pairs (same D, same data, same KD-tree setting).
# * With a PQC E-step the free energy is F = F* + amortization gap, F* being the value with the
#   closed-form q(z); so "free energy" of PQC vs closed-form includes the gap.
# * The data are flat PCA vectors in R^D; "Riemannian" refers only to how the cluster parameters
#   are optimised (on the SPD manifold).
# * In this conjugate model r*(z|x) of a new point is also available in closed form, at cost
#   O(K D^2) per point; the amortized posterior costs O(4^Q + Q K) per point independent of D.
# * Running without the KD-tree processes every image in every E-step: slower, especially with
#   the PQC E-step and at D = 64. Part B takes long; switch off R1 / R2 to reproduce only Q.
# * Requires main.py / QuantumPosterior.py with Main(m_step=..., e_step=...).


if __name__ == '__main__':

    import os
    import io
    import csv
    import time
    import contextlib
    import cv2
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
    # Dataset folder. KTH-TIPS (10 materials, 810 images).
    # Download it from
    #   https://www.csc.kth.se/cvap/databases/kth-tips/download.html
    # and extract it to  <project>/data/KTH-TIPS/
    # (class folders may be one or two levels deeper; they are found automatically),
    # or set the environment variable QRAVDP_DATA to another folder that contains KTH-TIPS/,
    # or replace ROOT_DIR below by the full path of the dataset folder.
    PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR  = os.environ.get("QRAVDP_DATA", os.path.join(PROJECT_DIR, "data"))
    ROOT_DIR  = os.path.join(DATA_DIR, "KTH-TIPS")
    if not os.path.isdir(ROOT_DIR):
        raise FileNotFoundError(f"Dataset folder not found: {ROOT_DIR}\n"
                                "Download the dataset from https://www.csc.kth.se/cvap/databases/kth-tips/download.html\n"
                                "and extract it there (see README.md).")
    FEATURE_MODEL     = 'dinov2_vits14'   # 'resnet50' | 'dinov2_vits14' | 'dinov2_vitb14'
    FEATURE_IMG_SIZE  = 224               # network input size (multiple of 14 for DINOv2)
    FEATURE_BATCH     = 32                # images per forward pass
    FEATURE_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_cache")
    KD_DEPTH  = 4             # KD-tree depth

    # Which parts to run
    RUN_FACTORIAL = True      # PART A: 2 x 2 x 2 factorial comparison (Tables 1-4)
    RUN_EXP_R1    = True      # PART B, R1: convergence / per-M-step gain / held-out likelihood
    RUN_EXP_R2    = True      # PART B, R2: stability across random split initialisations
    RUN_EXP_Q     = True      # PART B, Q : amortized posteriors on new (test) images

    # ---- PART A settings ----
    PCA_DIMS  = (16, 32, 64)  # PCA dimensions (one table each)
    SEED      = 42            # seed of the single run (N_RUNS = 1)

    # the 2 x 2 x 2 design (remove an entry to skip it)
    KD_SETTINGS = (1, 0)                        # 1 = with KD-tree, 0 = without
    M_STEPS     = ('riemannian', 'closed_form')
    E_STEPS     = ('pqc', 'closed_form')

    # repeated runs (optional)
    N_RUNS         = 5                          # 1 = single run on all images; > 1 = repeated
                                                # runs on stratified subsamples (paired)
    SEEDS          = list(range(N_RUNS)) if N_RUNS > 1 else [SEED]
    SUBSAMPLE_FRAC = 0.8                        # used only if N_RUNS > 1

    OUT_PREFIX     = "results_kth_tips_full"    # file name prefix of PART A

    # ---- PART B settings ----
    CLAIMS_DIMS     = (16, 32, 64)  # D sweep for R1 and R2
    CLAIMS_N_RUNS   = 10            # seeds per D for R1 and R2
    TEST_FRAC       = 0.2           # fraction of each class held out (R1 and Q)
    Q_DIMS          = (16, 32, 64)  # D sweep for Q
    Q_N_RUNS        = 5             # seeds (train/test splits) per D for Q
    Q_E_STEPS       = ('closed_form', 'pqc', 'mlp', 'linear')
    Q_M_STEP        = 'closed_form' # M-step used in Q ('closed_form' or 'riemannian')
    TIME_REPS       = 20            # repetitions for timing the assignment of test points
    CLAIMS_PREFIX   = "results_kth_tips_claims"     # file name prefix of PART B

    # ---- common settings ----
    QUIET_MODEL = True              # hide the per-iteration output of the model
    OUT_DIR     = os.path.dirname(os.path.abspath(__file__))   # where result files go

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

    # Amortized-posterior settings (E-steps 'pqc' / 'mlp' / 'linear')
    QUANTUM_OPTS = {
        'n_qubits':    4,        # Q: qubits = number of input features (first Q PCA components)
        'n_layers':    3,        # BasicEntanglerLayers
        'angle_scale': 3.14159,  # angle = angle_scale * x_tilde, x_tilde in [0, 1]
        'shots':       0,        # 0 = exact expectations; e.g. 100 = shot noise
        'lr':          0.05,     # Adam learning rate
        'max_steps':   300,      # Adam steps per E-step
        'verbose':     False,
    }

    # ================================================================
    # 2. Load KTH-TIPS dataset
    # ================================================================
    print("=" * 70)
    print("LOADING KTH-TIPS DATASET")
    print("=" * 70)

    IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pgm", ".ppm")

    def has_images(d):
        for _, _, files in os.walk(d):
            if any(f.lower().endswith(IMAGE_EXT) for f in files):
                return True
        return False

    def find_class_root(base):
        # The KTH-TIPS archive is sometimes unpacked as KTH_TIPS/KTH_TIPS/<class>/...;
        # descend while the folder has exactly one sub-folder and no images of its own.
        while True:
            subs = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
            own = [f for f in os.listdir(base) if f.lower().endswith(IMAGE_EXT)]
            if len(subs) == 1 and not own:
                base = os.path.join(base, subs[0])
            else:
                return base

    CLASS_ROOT = find_class_root(ROOT_DIR)
    print(f"Class root   : {CLASS_ROOT}")

    path_list, y_list = [], []
    class_names = sorted([
        d for d in os.listdir(CLASS_ROOT)
        if os.path.isdir(os.path.join(CLASS_ROOT, d)) and has_images(os.path.join(CLASS_ROOT, d))
    ])

    for label, class_name in enumerate(class_names):
        class_path = os.path.join(CLASS_ROOT, class_name)
        # walk sub-folders too (some KTH-TIPS copies group images by sample/scale)
        file_paths = sorted(                              # sorted -> reproducible order
            os.path.join(r, f)
            for r, _, files in os.walk(class_path) for f in files
            if f.lower().endswith(IMAGE_EXT)
        )
        for fpath in file_paths:
            path_list.append(fpath)
            y_list.append(label)

    if not path_list:
        raise RuntimeError(f"No images found under {CLASS_ROOT}")

    # ================================================================
    # 2b. Image -> vector: pretrained deep features (the only change
    #     with respect to the raw-pixel version of this script)
    # ================================================================
    def load_feature_network(name):
        if name == 'resnet50':
            import torchvision
            net = torchvision.models.resnet50(
                weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
            net.fc = torch.nn.Identity()           # global-average-pooled 2048-dim output
        elif name.startswith('dinov2_'):
            net = torch.hub.load('facebookresearch/dinov2', name)   # forward() = CLS token
        else:
            raise ValueError(f"unknown FEATURE_MODEL: {name}")
        return net.eval()

    def read_rgb(fpath, size):
        img = cv2.imread(fpath, cv2.IMREAD_COLOR)            # BGR; grayscale -> 3 equal channels
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        return img.astype(np.float32) / 255.0

    def extract_features(paths, name, size, batch):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        net = load_feature_network(name).to(device)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # ImageNet statistics
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        feats, keep = [], []
        with torch.no_grad():
            for b in range(0, len(paths), batch):
                imgs, idx = [], []
                for i in range(b, min(b + batch, len(paths))):
                    im = read_rgb(paths[i], size)
                    if im is not None:
                        imgs.append((im - mean) / std)
                        idx.append(i)
                if not imgs:
                    continue
                x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(device)
                feats.append(net(x).float().cpu().numpy())
                keep.extend(idx)
                print(f"\r  features: {min(b + batch, len(paths))}/{len(paths)} images", end="")
        print()
        return np.concatenate(feats, 0).astype(np.float64), np.array(keep)

    os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(FEATURE_CACHE_DIR,
                              f"kth_tips_{FEATURE_MODEL}_{FEATURE_IMG_SIZE}.npz")
    if os.path.exists(cache_file) and \
            list(np.load(cache_file, allow_pickle=True)['paths']) == path_list:
        print(f"Loading cached features: {cache_file}")
        X = np.load(cache_file, allow_pickle=True)['X']
        keep = np.arange(len(path_list))
    else:
        print(f"Extracting {FEATURE_MODEL} features ({FEATURE_IMG_SIZE}x{FEATURE_IMG_SIZE}) ...")
        t_feat = time.time()
        X, keep = extract_features(path_list, FEATURE_MODEL, FEATURE_IMG_SIZE, FEATURE_BATCH)
        print(f"Feature extraction time : {time.time() - t_feat:.1f} s")
        if len(keep) == len(path_list):
            np.savez(cache_file, X=X, paths=np.array(path_list, dtype=object))

    # from here on everything runs in float64
    torch.set_default_dtype(torch.float64)

    labels_all = np.array(y_list, dtype=np.int64)[keep]
    N_all, D_raw = X.shape
    K_true = len(class_names)
    print(f"Classes      : {K_true}  ({', '.join(class_names)})")
    print(f"Samples (N)  : {N_all}")
    print(f"Raw features : {D_raw}  ({FEATURE_MODEL} features)")
    print("=" * 70)


    # ================================================================================
    # PART A - full factorial comparison
    # ================================================================================
    def run_factorial():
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

        def stratified_subsample(seed, frac):
            rng = np.random.default_rng(seed)
            rows = []
            for c in range(K_true):
                idx = np.where(labels_all == c)[0]
                rows.extend(rng.choice(idx, max(2, int(round(frac * len(idx)))), replace=False))
            return np.sort(np.array(rows))

        def prepare(rows, D, seed):
            Xs = StandardScaler().fit_transform(X[rows])
            pca = PCA(n_components=D, random_state=seed, svd_solver="randomized")
            Xp = pca.fit_transform(Xs)
            return torch.tensor(Xp.T).contiguous(), pca.explained_variance_ratio_.sum() * 100

        def run_model(given_data, y_true, kd, m_step, e_step, seed):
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
            return dict(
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
                rows = np.arange(N_all) if N_RUNS == 1 else stratified_subsample(seed, SUBSAMPLE_FRAC)
                given_data, var = prepare(rows, D, seed)
                var_of.setdefault(D, []).append(var)
                y_true = labels_all[rows]
                for kd, m, e in MODELS:
                    done += 1
                    tag = f"D={D:<3d} seed={seed:<3d} kd={kd} M={m:<11s} E={e:<11s}"
                    try:
                        r = run_model(given_data, y_true, kd, m, e, seed)
                    except Exception as ex:                       # keep going if one run fails
                        print(f"  [{done:>3}/{total}] {tag}  FAILED: {ex}")
                        continue
                    r.update(D=D, seed=seed, kd=kd, m_step=m, e_step=e, N=len(rows), var=var)
                    rows_out.append(r)
                    print(f"  [{done:>3}/{total}] {tag} active={r['active']:<3d} F={r['F']:.1f} "
                          f"ARI={r['ari']:.4f} NMI={r['nmi']:.4f} t={r['time']:.1f}s")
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
        run_txt = (f"single run on all {N_all} images (seed {SEED})" if N_RUNS == 1 else
                   f"mean +- sd over {N_RUNS} runs, stratified {SUBSAMPLE_FRAC:.0%} subsamples")
        tables = {}

        # ================================================================
        # 6. Tables 1-3: all models for one PCA dimension
        # ================================================================
        for t_no, D in enumerate(PCA_DIMS, 1):
            head = ["#", "KD-tree", "M-step", "E-step", "Active K", "E[alpha]", "Free energy",
                    "Gap/pt", "Time (s)", "Acc", "ARI", "NMI", "Purity", "NormDisp"]
            body = []
            for i, (kd, m, e) in enumerate(MODELS, 1):
                rs = sel(D=D, kd=kd, m_step=m, e_step=e)
                if not rs:
                    body.append([i, "yes" if kd else "no", m, e] + ["failed"] + [""] * 9)
                    continue
                g = lambda k, f: msd([r[k] for r in rs], f)
                body.append([i, "yes" if kd else "no",
                             "Riemannian" if m == 'riemannian' else "Euclidean",
                             "PQC" if e == 'pqc' else "closed-form",
                             g('active', "{:.1f}" if N_RUNS > 1 else "{:.0f}"), g('alpha', "{:.3f}"),
                             g('F', "{:.1f}"), g('gap', "{:.3f}") if e == 'pqc' else "-",
                             g('time', "{:.1f}"), g('acc', "{:.4f}"), g('ari', "{:.4f}"),
                             g('nmi', "{:.4f}"), g('pur', "{:.4f}"), g('nd', "{:.4f}")])
            lines = [f"TABLE {t_no} - KTH-TIPS ({FEATURE_MODEL} features), PCA D = {D} "
                     f"(explained variance {np.mean(var_of.get(D, [float('nan')])):.1f} %)",
                     f"  greedy VDPGM, initial_K = 1, {alpha_txt}; {run_txt}; "
                     f"PQC = {QUANTUM_OPTS['n_qubits']} qubits, {QUANTUM_OPTS['n_layers']} layers"]
            lines += fmt_table(head, body, ['>', '<', '<', '<'] + ['>'] * 10)
            lines += ["  Gap/pt = amortization gap (F - F*) per image, PQC only. Free energies are comparable",
                      "  only between rows with the same KD-tree setting (the KD-tree bound is a different bound)."]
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

        lines = [f"TABLE 4 - EFFECTS on KTH-TIPS ({FEATURE_MODEL} features); {run_txt}",
                 "  cells: mean paired difference | pairs better / pairs | Wilcoxon p | [mark];"
                 "  verdict from the pooled column", ""]
        if 'riemannian' in M_STEPS and 'closed_form' in M_STEPS:
            n_pairs = len(KD_SETTINGS) * len(SEEDS)
            specsA = [("Free energy (lower = better optimum)", 'F', 'lower', "{:+.1f}"),
                      ("ARI", 'ari', 'higher', "{:+.4f}"),
                      ("NMI", 'nmi', 'higher', "{:+.4f}"),
                      ("Accuracy", 'acc', 'higher', "{:+.4f}"),
                      ("Purity", 'pur', 'higher', "{:+.4f}")]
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
            extra = [["Amortization gap per image (PQC)"] + gap_cells + ["COST"],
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
                 ("Purity", 'pur', 'higher', "{:+.4f}")], extra)
            lines.append("")
        lines += ["  Marks: [+] clear gain (p < 0.05, or better in all pairs with >= 5 pairs)  [(+)] gain, not",
                  "         significant  [0] no effect  [(-)] loss, not significant  [-] clear loss.",
                  "  With few pairs per D (fewer than 6) a single dimension cannot reach p < 0.05; use the pooled",
                  "  column or a larger N_RUNS."]
        tables["effects"] = lines

        # ================================================================
        # 8. Save every run and the four tables; print the tables
        # ================================================================
        keys = ['D', 'seed', 'kd', 'm_step', 'e_step', 'N', 'var', 'K', 'active', 'alpha', 'F', 'gap',
                'n_params', 'time', 'acc', 'ari', 'nmi', 'pur', 'nd']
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


    # ================================================================================
    # PART B - supporting experiments on held-out images (R1, R2, Q)
    # ================================================================================
    def run_claims():
        PCA_DIMS, N_RUNS = CLAIMS_DIMS, CLAIMS_N_RUNS      # settings of PART B
        torch.manual_seed(0); np.random.seed(0)

        # ================================================================
        # 3. Helpers
        # ================================================================
        def clustering_accuracy(y_true, y_pred):
            y_true = np.asarray(y_true).ravel(); y_pred = np.asarray(y_pred).ravel()
            classes, clusters = np.unique(y_true), np.unique(y_pred)
            cont = np.zeros((len(classes), len(clusters)), dtype=np.int64)
            for i, c in enumerate(classes):
                for j, k in enumerate(clusters):
                    cont[i, j] = np.sum((y_true == c) & (y_pred == k))
            row, col = linear_sum_assignment(-cont)
            return float(cont[row, col].sum() / len(y_true))

        def label_metrics(y_true, y_pred):
            return dict(acc=clustering_accuracy(y_true, y_pred),
                        ari=adjusted_rand_score(y_true, y_pred),
                        nmi=normalized_mutual_info_score(y_true, y_pred))

        def stratified_split(seed, frac):
            rng = np.random.default_rng(seed)
            tr, te = [], []
            for c in range(K_true):
                idx = rng.permutation(np.where(labels_all == c)[0])
                n_te = max(1, int(round(frac * len(idx))))
                te.extend(idx[:n_te]); tr.extend(idx[n_te:])
            return np.sort(np.array(tr)), np.sort(np.array(te))

        def preprocess(tr, te, D, seed):
            """Standardise + PCA fitted on the training rows only; returns (D, n) tensors."""
            sc = StandardScaler().fit(X[tr])
            pca = PCA(n_components=D, random_state=seed, svd_solver="randomized").fit(sc.transform(X[tr]))
            Xtr = torch.tensor(pca.transform(sc.transform(X[tr])).T).contiguous()
            Xte = None
            if te is not None and len(te):
                Xte = torch.tensor(pca.transform(sc.transform(X[te])).T).contiguous()
            return Xtr, Xte, pca.explained_variance_ratio_.sum() * 100

        class Tracker:
            """Counts VB iterations / M-steps and logs F traces and Riemannian M-step gains."""

            def __init__(self, model):
                self.stack, self.main_traces, self.sub_iters = [], [], 0
                self.n_mstep, self.mgain = 0, []
                utils, helper = model.utils, model.helper
                orig_up, orig_disp, orig_post = utils.update_posterior2, helper.disp_status, helper.mk_hp_posterior

                def up(data, hp_post, hp_prior, opts, upkdtree=None, ite=None, do_sort=None):
                    self.stack.append([])
                    try:
                        return orig_up(data, hp_post, hp_prior, opts, upkdtree, ite, do_sort)
                    finally:
                        tr = self.stack.pop()
                        if upkdtree:                      # main refinement after a split
                            self.main_traces.append(tr)
                        else:                             # split-candidate sub-problem
                            self.sub_iters += len(tr)

                def disp(F, hp, opts):
                    if self.stack:
                        self.stack[-1].append(float(F))
                    return orig_disp(F, hp, opts)

                def post(*a, **k):
                    self.n_mstep += 1
                    return orig_post(*a, **k)

                utils.update_posterior2 = up
                helper.disp_status = disp
                helper.mk_hp_posterior = post
                if hasattr(helper, "refiner"):
                    ref = helper.refiner
                    orig_refine = ref.refine

                    def refine(data, hp_posterior, hp_prior, opts):
                        ref.last_info = None
                        out = orig_refine(data, hp_posterior, hp_prior, opts)
                        info = ref.last_info
                        if info is not None:
                            fb, fa = info["F_before"], info["F_after"]
                            # improved = accepted and larger than numerical noise
                            self.mgain.append((fb, min(fa, fb), fb - fa > 1e-9 * max(1.0, abs(fb))))
                        return out
                    ref.refine = refine

            def main_iters(self):
                return sum(len(t) for t in self.main_traces)

        def base_opts(seed, init):
            o = {'algorithm': 'vdp', 'initial_K': 1, 'do_greedy': 1, 'do_sort': 1, 'seed': seed,
                 'use_kd_tree': 1, 'get_q_of_z': 1, 'get_log_likelihood': 0,
                 'threshold': 1e-5, 'ite': float('inf'), 'do_split': 0, 'do_merge': 0,
                 'recursive_expanding_depth': 2, 'recursive_expanding_threshold': 1e-1,
                 'recursive_expanding_frequency': 3, 'max_target_ratio': 0.5,
                 'init_of_split': init, 'collapsed_means': 0, 'weight': 1, 'sis': 0,
                 'learn_alpha': LEARN_ALPHA, 'alpha_prior': ALPHA_PRIOR}
            if not LEARN_ALPHA:
                o['alpha'] = ALPHA
            return o

        def run_model(Xtr, m_step, e_step, seed, init):
            torch.manual_seed(seed); np.random.seed(seed)
            model = Main(m_step=m_step, e_step=e_step)
            model.helper.dtype = torch.float64
            model.kdtree_partition.depth = KD_DEPTH
            trk = Tracker(model)
            opts = base_opts(seed, init)
            if m_step == 'riemannian':
                opts['riemannian'] = dict(RIEMANNIAN_OPTS)
            if e_step != 'closed_form':
                opts['quantum'] = dict(QUANTUM_OPTS)
            t0 = time.time()
            if QUIET_MODEL:
                with contextlib.redirect_stdout(io.StringIO()):
                    res = model.vdpgm(Xtr, opts)
            else:
                res = model.vdpgm(Xtr, opts)
            res['wall'] = time.time() - t0
            return res, trk, model

        def active_of(res, n):
            sizes = res['q_of_z'].sum(0).detach().cpu().numpy()
            return int((sizes > 0.005 * n).sum()), sizes > 0.005 * n

        def median_log10_cond(res, act_mask):
            hp = res['hp_posterior']
            vals = []
            for c in range(len(hp['B'])):
                if c < len(act_mask) and act_mask[c]:
                    ev = torch.linalg.eigvalsh(hp['B'][c] / hp['eta'][c])
                    vals.append(float(torch.log10(ev.max() / ev.min().clamp(min=1e-300))))
            return float(np.median(vals)) if vals else float('nan')

        def opts_no_kd(res):
            o = dict(res['opts']); o['use_kd_tree'] = 0
            return o

        def test_loglik(model, res, Xte):
            """Held-out log predictive likelihood per test point (Student-t mixture)."""
            ll = model.utils.mk_log_likelihood({'given_data': Xte}, res['hp_posterior'],
                                               res['hp_prior'], opts_no_kd(res))
            return float(ll) / Xte.shape[1]

        def closed_form_assign(model, res, Xte):
            ll = model.helper.mk_log_lambda({'given_data': Xte}, res['hp_posterior'],
                                            res['hp_prior'], opts_no_kd(res))
            return torch.softmax(ll, 1)

        def per_point_us(fn, n):
            fn()                                            # warm-up
            t0 = time.perf_counter()
            for _ in range(TIME_REPS):
                fn()
            return (time.perf_counter() - t0) / TIME_REPS / n * 1e6

        rows, traces, mgains = [], [], []
        report = []

        def out(s=""):
            print(s); report.append(s)

        def msd(v, fmt="{:.4f}"):
            v = np.asarray(v, dtype=float)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                return "n/a"
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            return f"{fmt.format(v.mean())} +- {fmt.format(sd)}"

        def paired(a, b, key, better, fmt="{:+.4f}"):
            """a, b: lists of runs with the same seeds; better = 'higher' | 'lower'."""
            da = {r['seed']: r[key] for r in a}; db = {r['seed']: r[key] for r in b}
            s = sorted(set(da) & set(db))
            d = np.array([da[i] - db[i] for i in s], dtype=float)
            if len(d) == 0:
                return "n/a"
            good = d if better == 'higher' else -d
            tol = 1e-9 * max(1.0, float(np.abs([da[i] for i in s]).max()))
            w = int((good > tol).sum()); l = int((good < -tol).sum()); t = len(d) - w - l
            d = np.where(np.abs(d) <= tol, 0.0, d)          # numerical ties -> exact ties
            try:
                p = wilcoxon(d, zero_method='wilcox').pvalue if w + l > 0 else float('nan')
            except ValueError:
                p = float('nan')
            return f"{fmt.format(d.mean())}  (better {w} / tie {t} / worse {l}, p={p:.4f})"

        def row_line(lab, cells, w=24):
            return f"  {lab:<{w}}" + "".join(f"{c:>26}" for c in cells)

        # ================================================================
        # Experiment R1: convergence, per-M-step gain, held-out likelihood
        # ================================================================
        if RUN_EXP_R1:
            print("\n" + "#" * 100 + "\n#  EXPERIMENT R1  (train/test, init 'pc', both M-steps)\n" + "#" * 100)
            for D in PCA_DIMS:
                for seed in range(N_RUNS):
                    tr, te = stratified_split(seed, TEST_FRAC)
                    Xtr, Xte, var = preprocess(tr, te, D, seed)
                    for m in ('riemannian', 'closed_form'):
                        res, trk, model = run_model(Xtr, m, 'closed_form', seed, 'pc')
                        act, mask = active_of(res, len(tr))
                        lab = res['q_of_z'].argmax(1).numpy()
                        phases = [len(t) for t in trk.main_traces if len(t)]
                        g = [fb - fa for fb, fa, _ in trk.mgain]
                        r = dict(exp='R1', D=D, seed=seed, m_step=m, e_step='closed_form', var=var,
                                 n_train=len(tr), F=float(res['free_energy']),
                                 test_ll=test_loglik(model, res, Xte), active=act,
                                 vb_main=trk.main_iters(), vb_total=trk.main_iters() + trk.sub_iters,
                                 vb_per_phase=float(np.mean(phases)) if phases else 0.0,
                                 msteps=trk.n_mstep, time=res['wall'],
                                 cond=median_log10_cond(res, mask),
                                 mstep_gain_total=float(np.sum(g)) if g else 0.0,
                                 mstep_gain_mean=float(np.mean(g)) if g else 0.0,
                                 mstep_improved=float(np.mean([a for _, _, a in trk.mgain])) if g else float('nan'),
                                 **label_metrics(labels_all[tr], lab))
                        rows.append(r)
                        for ph, t in enumerate(trk.main_traces):
                            for it, F in enumerate(t):
                                traces.append(dict(D=D, seed=seed, m_step=m, phase=ph, iter=it, F=F))
                        for j, (fb, fa, acc_) in enumerate(trk.mgain):
                            mgains.append(dict(D=D, seed=seed, mstep=j, F_before=fb, F_after=fa,
                                               improved=int(acc_)))
                        print(f"  R1 D={D:<3d} seed={seed:<3d} {m:11s} F={r['F']:.2f} test_ll={r['test_ll']:.3f} "
                              f"vb_main={r['vb_main']} vb_total={r['vb_total']} active={act} "
                              f"ARI={r['ari']:.4f} t={r['time']:.1f}s")

        # ================================================================
        # Experiment R2: stability across random split initialisations
        # ================================================================
        if RUN_EXP_R2:
            print("\n" + "#" * 100 + "\n#  EXPERIMENT R2  (all images, init 'rnd', both M-steps)\n" + "#" * 100)
            all_rows = np.arange(N_all)
            for D in PCA_DIMS:
                Xall, _, var = preprocess(all_rows, None, D, 0)
                for seed in range(N_RUNS):
                    for m in ('riemannian', 'closed_form'):
                        res, trk, model = run_model(Xall, m, 'closed_form', seed, 'rnd')
                        act, _ = active_of(res, N_all)
                        lab = res['q_of_z'].argmax(1).numpy()
                        r = dict(exp='R2', D=D, seed=seed, m_step=m, e_step='closed_form', var=var,
                                 n_train=N_all, F=float(res['free_energy']), active=act,
                                 vb_main=trk.main_iters(), time=res['wall'],
                                 **label_metrics(labels_all, lab))
                        rows.append(r)
                        print(f"  R2 D={D:<3d} seed={seed:<3d} {m:11s} F={r['F']:.2f} active={act} "
                              f"ARI={r['ari']:.4f} t={r['time']:.1f}s")

        # ================================================================
        # Experiment Q: amortized posterior on new points
        # ================================================================
        if RUN_EXP_Q:
            print("\n" + "#" * 100 + f"\n#  EXPERIMENT Q  (train/test, M-step {Q_M_STEP}, E-steps {Q_E_STEPS})\n" + "#" * 100)
            for D in Q_DIMS:
                for seed in range(Q_N_RUNS):
                    tr, te = stratified_split(seed, TEST_FRAC)
                    Xtr, Xte, var = preprocess(tr, te, D, seed)
                    y_te = labels_all[te]
                    for e in Q_E_STEPS:
                        res, trk, model = run_model(Xtr, Q_M_STEP, e, seed, 'pc')
                        act, _ = active_of(res, len(tr))
                        lab_tr = res['q_of_z'].argmax(1).numpy()
                        r_star = closed_form_assign(model, res, Xte)            # optimal for this model
                        lab_ref = r_star.argmax(1).numpy()
                        t_cf = per_point_us(lambda: closed_form_assign(model, res, Xte), Xte.shape[1])
                        K = res['hp_posterior']['eta'].numel()
                        if e == 'closed_form':
                            lab_te, gap_te, agree, t_am = lab_ref, 0.0, 1.0, t_cf
                            n_par, gap_tr = len(tr) * K, 0.0
                            F_star = float(res['free_energy'])
                        else:
                            q_am = model.estep.predict_points(Xte)
                            lab_te = q_am.argmax(1).numpy()
                            lq = torch.log(q_am.clamp(min=1e-300)); lr_ = torch.log(r_star.clamp(min=1e-300))
                            gap_te = float(torch.where(q_am > 0, q_am * (lq - lr_), torch.zeros_like(q_am)).sum(1).mean())
                            agree = float(np.mean(lab_te == lab_ref))
                            t_am = per_point_us(lambda: model.estep.predict_points(Xte), Xte.shape[1])
                            n_par = res['posterior_params']['n_params']
                            gap_tr = float(res['amortization_gap']) / len(tr)
                            F_star = float(res['free_energy_collapsed'])
                        mt = label_metrics(labels_all[tr], lab_tr)
                        mte = label_metrics(y_te, lab_te)
                        r = dict(exp='Q', D=D, seed=seed, m_step=Q_M_STEP, e_step=e, var=var,
                                 n_train=len(tr), F=float(res['free_energy']), F_star=F_star,
                                 gap_train_pp=gap_tr, gap_test_pp=gap_te, agree_test=agree,
                                 active=act, n_params=n_par, time=res['wall'],
                                 us_assign=t_am, us_closed_form=t_cf,
                                 ari=mt['ari'], nmi=mt['nmi'], acc=mt['acc'],
                                 ari_test=mte['ari'], nmi_test=mte['nmi'], acc_test=mte['acc'])
                        rows.append(r)
                        print(f"  Q  D={D:<3d} seed={seed:<3d} {e:11s} F={r['F']:.2f} gap/pt train={gap_tr:.4f} "
                              f"test={gap_te:.4f} agree={agree:.3f} ARI test={mte['ari']:.4f} "
                              f"params={n_par} t={r['time']:.1f}s")

        # ================================================================
        # 4. Save runs, traces and M-step gains
        # ================================================================
        def save_csv(name, data):
            if not data:
                return None
            path = os.path.join(OUT_DIR, f"{CLAIMS_PREFIX}_{name}.csv")
            keys = []
            for d in data:
                for k in d:
                    if k not in keys:
                        keys.append(k)
            with open(path, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(data)
            return path

        saved = [save_csv('runs', rows), save_csv('traces', traces), save_csv('mgain', mgains)]

        # ================================================================
        # 5. Report
        # ================================================================
        W = 132
        alpha_txt = f"learned alpha, prior Gamma{ALPHA_PRIOR}" if LEARN_ALPHA else f"fixed alpha={ALPHA}"
        out("=" * W)
        out(f"KTH-TIPS ({FEATURE_MODEL} features) - greedy KD-tree VDPGM, initial_K=1, {alpha_txt}")
        out("=" * W)

        def sel(exp, D, **kw):
            return [r for r in rows if r['exp'] == exp and r['D'] == D
                    and all(r[k] == v for k, v in kw.items())]

        if RUN_EXP_R1:
            out("\nEXPERIMENT R1 - convergence, per-M-step gain, held-out likelihood "
                f"({N_RUNS} paired train/test splits, test fraction {TEST_FRAC:.0%}, init 'pc')")
            for D in PCA_DIMS:
                R, C = sel('R1', D, m_step='riemannian'), sel('R1', D, m_step='closed_form')
                if not R:
                    continue
                out(f"\n  D = {D}  (explained variance {np.mean([r['var'] for r in R]):.1f} %)")
                out(row_line("", ["RIEMANNIAN", "CLOSED-FORM"]))
                for key, lab, fmt in [('vb_main', 'VB iters (main)', "{:.1f}"),
                                      ('vb_per_phase', 'VB iters / phase', "{:.2f}"),
                                      ('vb_total', 'VB iters (total)', "{:.1f}"),
                                      ('msteps', 'M-steps', "{:.1f}"),
                                      ('time', 'Time (s)', "{:.2f}"),
                                      ('F', 'Free energy (train)', "{:.1f}"),
                                      ('test_ll', 'Test log-lik / point', "{:.3f}"),
                                      ('active', 'Active K', "{:.2f}"),
                                      ('cond', 'median log10 cond', "{:.2f}"),
                                      ('ari', 'ARI (train)', "{:.4f}"),
                                      ('nmi', 'NMI (train)', "{:.4f}")]:
                    out(row_line(lab, [msd([r[key] for r in R], fmt), msd([r[key] for r in C], fmt)]))
                out("  Paired R - CF:")
                out(f"    Free energy (lower better) : {paired(R, C, 'F', 'lower', '{:+.2f}')}")
                out(f"    Test log-lik (higher)      : {paired(R, C, 'test_ll', 'higher', '{:+.4f}')}")
                out(f"    VB iters main (lower)      : {paired(R, C, 'vb_main', 'lower', '{:+.2f}')}")
                out(f"    VB iters / phase (lower)   : {paired(R, C, 'vb_per_phase', 'lower', '{:+.3f}')}")
                out(f"    Time (lower)               : {paired(R, C, 'time', 'lower', '{:+.2f}')}")
                out(f"    ARI (higher)               : {paired(R, C, 'ari', 'higher', '{:+.4f}')}")
                mg = [g for g in mgains if g['D'] == D]
                if mg:
                    gains = np.array([g['F_before'] - g['F_after'] for g in mg])
                    out(f"  Riemannian M-steps: {len(mg)} refinements, improved in "
                        f"{np.mean([g['improved'] for g in mg]) * 100:.1f} %, gain of F* per M-step "
                        f"{gains.mean():.4f} nats (median {np.median(gains):.4f}, max {gains.max():.4f})")

        if RUN_EXP_R2:
            out("\nEXPERIMENT R2 - stability across initialisations "
                f"(all {N_all} images, init 'rnd', {N_RUNS} seeds, same seed for both M-steps)")
            for D in PCA_DIMS:
                R, C = sel('R2', D, m_step='riemannian'), sel('R2', D, m_step='closed_form')
                if not R:
                    continue
                out(f"\n  D = {D}")
                out(row_line("", ["RIEMANNIAN", "CLOSED-FORM"]))
                for key, lab, fmt in [('F', 'Free energy', "{:.1f}"), ('ari', 'ARI', "{:.4f}"),
                                      ('nmi', 'NMI', "{:.4f}"), ('active', 'Active K', "{:.2f}"),
                                      ('time', 'Time (s)', "{:.2f}")]:
                    out(row_line(lab, [msd([r[key] for r in R], fmt), msd([r[key] for r in C], fmt)]))
                for key, lab in [('F', 'Free energy'), ('ari', 'ARI'), ('active', 'Active K')]:
                    vr = np.array([r[key] for r in R], float); vc = np.array([r[key] for r in C], float)
                    out(f"  spread of {lab:<11}: range R {vr.max() - vr.min():.4g} vs CF {vc.max() - vc.min():.4g}; "
                        f"sd R {vr.std(ddof=1) if len(vr) > 1 else 0:.4g} vs CF {vc.std(ddof=1) if len(vc) > 1 else 0:.4g}")
                out(f"  Paired R - CF: free energy {paired(R, C, 'F', 'lower', '{:+.2f}')}")
                out(f"                 ARI         {paired(R, C, 'ari', 'higher', '{:+.4f}')}")

        if RUN_EXP_Q:
            out(f"\nEXPERIMENT Q - amortized posterior on held-out images ({Q_N_RUNS} splits, "
                f"M-step {Q_M_STEP}, {QUANTUM_OPTS['n_qubits']} qubits / input features, "
                f"{QUANTUM_OPTS['n_layers']} layers, shots={QUANTUM_OPTS['shots']})")
            for D in Q_DIMS:
                per = {e: sel('Q', D, e_step=e) for e in Q_E_STEPS}
                if not any(per.values()):
                    continue
                out(f"\n  D = {D}")
                out(row_line("", [e.upper() for e in Q_E_STEPS], 22))
                for key, lab, fmt in [('F', 'Free energy (train)', "{:.1f}"),
                                      ('gap_train_pp', 'Gap / point (train)', "{:.4f}"),
                                      ('gap_test_pp', 'Gap / point (test)', "{:.4f}"),
                                      ('agree_test', 'Agree with r* (test)', "{:.4f}"),
                                      ('ari', 'ARI (train)', "{:.4f}"),
                                      ('ari_test', 'ARI (test)', "{:.4f}"),
                                      ('nmi_test', 'NMI (test)', "{:.4f}"),
                                      ('acc_test', 'Acc (test)', "{:.4f}"),
                                      ('active', 'Active K', "{:.2f}"),
                                      ('n_params', 'Posterior params', "{:.0f}"),
                                      ('us_assign', 'Assign us / point', "{:.2f}"),
                                      ('time', 'Train time (s)', "{:.2f}")]:
                    out(row_line(lab, [msd([r[key] for r in per[e]], fmt) for e in Q_E_STEPS], 22))
                if 'pqc' in per and per['pqc']:
                    for other in ('mlp', 'linear', 'closed_form'):
                        if other in per and per[other]:
                            out(f"  Paired PQC - {other.upper():<11}: gap/pt test {paired(per['pqc'], per[other], 'gap_test_pp', 'lower')}")
                            out(f"  {'':<25}ARI test    {paired(per['pqc'], per[other], 'ari_test', 'higher')}")
                if per.get('pqc'):
                    out(f"  (closed_form 'params' = N_train x K stored responsibilities; its 'Assign us' = "
                        f"closed-form r*(z|x) of new points, cost O(K D^2) per point)")

        out("\nNotes: free energies are only compared within pairs (same data, same D).")
        out("       'better/tie/worse' counts and p-values: paired over seeds, Wilcoxon signed-rank.")
        out("=" * W)

        # ================================================================
        # 6. FINAL OVERVIEW TABLE: general effect of the Riemannian M-step and of the PQC E-step
        # ================================================================
        def pstats(a, b, key, better):
            """Paired statistics a - b over common seeds -> dict or None."""
            da = {r['seed']: r[key] for r in a}; db = {r['seed']: r[key] for r in b}
            s_ = sorted(set(da) & set(db))
            if not s_:
                return None
            d = np.array([da[i] - db[i] for i in s_], dtype=float)
            good = d if better == 'higher' else -d
            tol = 1e-9 * max(1.0, float(np.abs([da[i] for i in s_]).max()))
            w = int((good > tol).sum()); l = int((good < -tol).sum())
            d = np.where(np.abs(d) <= tol, 0.0, d)          # numerical ties -> exact ties
            try:
                p_ = float(wilcoxon(d, zero_method='wilcox').pvalue) if w + l > 0 else 1.0
            except ValueError:
                p_ = 1.0
            return dict(mean=float(d.mean()), w=w, l=l, n=len(d), p=p_)

        def mark(st):
            """'+' clear gain, '(+)' gain not significant, '0' no effect, '(-)' / '-' loss."""
            if st is None:
                return " "
            n, w, l, p_ = st['n'], st['w'], st['l'], st['p']
            if (p_ < 0.05 or (w == n and n >= 5)) and w > l:
                return "+"
            if (p_ < 0.05 or (l == n and n >= 5)) and l > w:
                return "-"
            if w > l:
                return "(+)"
            if l > w:
                return "(-)"
            return "0"

        def cell(st, fmt):
            if st is None:
                return "-"
            return f"{fmt.format(st['mean'])} {st['w']}/{st['n']} p={st['p']:.3f} [{mark(st)}]"

        def verdict(marks):
            m_ = [x for x in marks if x.strip()]
            if not m_:
                return ""
            sig_g, sig_b = m_.count("+"), m_.count("-")
            dir_g = sum(x in ("+", "(+)") for x in m_)
            dir_b = sum(x in ("-", "(-)") for x in m_)
            if sig_b and not sig_g:
                return "WORSE"
            if sig_g >= 2 and not sig_b:
                return "YES"
            if sig_g >= 1 and not sig_b:
                return "PARTLY"
            if dir_g == len(m_):
                return "TREND"
            if dir_b == len(m_):
                return "WORSE (trend)"
            return "NO EFFECT"

        def ratio_cell(a, b, key):
            da = {r['seed']: r[key] for r in a}; db = {r['seed']: r[key] for r in b}
            s_ = sorted(set(da) & set(db))
            if not s_:
                return "-"
            rr = [da[i] / db[i] for i in s_ if db[i] > 0]
            return f"x {np.mean(rr):.2f}" if rr else "-"

        final = []

        def fout(x=""):
            final.append(x)

        dims_R = [D for D in PCA_DIMS if sel('R1', D) or sel('R2', D)]
        dims_Q = [D for D in Q_DIMS if sel('Q', D)]
        LW, CW, VW = 36, 29, 14

        def frow(lab, cells, v=""):
            fout(f"  {lab:<{LW}}" + "".join(f"{c:>{CW}}" for c in cells) + f"  {v:<{VW}}")

        FW = 2 + LW + CW * max(len(dims_R), len(dims_Q), 1) + 2 + VW
        fout("")
        fout("=" * FW)
        fout("OVERALL EFFECT  -  KTH-TIPS, greedy KD-tree VDPGM (initial_K = 1, K chosen by the algorithm)")
        fout("Cells: mean paired difference | runs better / runs | Wilcoxon p | [mark];  last column = verdict over D")
        fout("=" * FW)

        if dims_R:
            fout("")
            fout(f"A. RIEMANNIAN M-STEP vs CLOSED-FORM M-STEP   (R1: {N_RUNS} train/test splits, init 'pc';"
                 f"  R2: {N_RUNS} random inits, all images)")
            frow("", [f"D = {D}" for D in dims_R], "verdict")
            fout("  " + "-" * (FW - 2))
            specs = [
                ("Better optimum: train F (lower)",      'R1', 'F',            'lower',  "{:+.1f}"),
                ("Generalisation: test log-lik/point",   'R1', 'test_ll',      'higher', "{:+.3f}"),
                ("Fewer VB iterations per phase",        'R1', 'vb_per_phase', 'lower',  "{:+.2f}"),
                ("Clustering quality: ARI (pc init)",    'R1', 'ari',          'higher', "{:+.4f}"),
                ("Robust to random init: F (lower)",     'R2', 'F',            'lower',  "{:+.1f}"),
                ("Robust to random init: ARI",           'R2', 'ari',          'higher', "{:+.4f}"),
            ]
            for lab, exp, key, better, fmt in specs:
                sts = [pstats(sel(exp, D, m_step='riemannian'), sel(exp, D, m_step='closed_form'), key, better)
                       for D in dims_R]
                if all(s_ is None for s_ in sts):
                    continue
                frow(lab, [cell(s_, fmt) for s_ in sts], verdict([mark(s_) for s_ in sts]))
            # stability of K and ARI across random initialisations (spread ratio R / CF)
            if any(sel('R2', D) for D in dims_R):
                for key, lab in [('active', 'Stability of K: sd(R) / sd(CF)'),
                                 ('ari', 'Stability of ARI: sd(R) / sd(CF)')]:
                    cs, ms = [], []
                    for D in dims_R:
                        R_, C_ = sel('R2', D, m_step='riemannian'), sel('R2', D, m_step='closed_form')
                        if len(R_) > 1 and len(C_) > 1:
                            sr = np.std([r[key] for r in R_], ddof=1); sc = np.std([r[key] for r in C_], ddof=1)
                            ratio = sr / sc if sc > 0 else float('nan')
                            cs.append(f"{ratio:.2f}  [{'+' if ratio < 0.8 else ('-' if ratio > 1.25 else '0')}]")
                            ms.append('+' if ratio < 0.8 else ('-' if ratio > 1.25 else '0'))
                        else:
                            cs.append("-"); ms.append(" ")
                    frow(lab, cs, verdict(ms))
            cs = []
            for D in dims_R:
                R_, C_ = sel('R1', D, m_step='riemannian'), sel('R1', D, m_step='closed_form')
                cs.append(ratio_cell(R_, C_, 'time') if R_ else ratio_cell(sel('R2', D, m_step='riemannian'),
                                                                         sel('R2', D, m_step='closed_form'), 'time'))
            frow("Cost: run time R / CF", cs, "COST")

        if dims_Q and 'pqc' in Q_E_STEPS:
            fout("")
            fout(f"B. PQC E-STEP ({QUANTUM_OPTS['n_qubits']} qubits, {QUANTUM_OPTS['n_layers']} layers) on held-out "
                 f"images   (Q: {Q_N_RUNS} train/test splits, M-step {Q_M_STEP})")
            frow("", [f"D = {D}" for D in dims_Q], "verdict")
            fout("  " + "-" * (FW - 2))
            P = {D: sel('Q', D, e_step='pqc') for D in dims_Q}
            for other, olab in [('mlp', 'MLP'), ('linear', 'linear'), ('closed_form', 'closed-form')]:
                if other not in Q_E_STEPS:
                    continue
                O = {D: sel('Q', D, e_step=other) for D in dims_Q}
                sts = [pstats(P[D], O[D], 'ari_test', 'higher') for D in dims_Q]
                frow(f"Test ARI vs {olab}", [cell(s_, "{:+.4f}") for s_ in sts], verdict([mark(s_) for s_ in sts]))
                if other != 'closed_form':
                    sts = [pstats(P[D], O[D], 'gap_test_pp', 'lower') for D in dims_Q]
                    frow(f"Test gap/point vs {olab} (lower)", [cell(s_, "{:+.3f}") for s_ in sts],
                         verdict([mark(s_) for s_ in sts]))
            frow("Agreement with optimal r* (test)",
                 [msd([r['agree_test'] for r in P[D]], "{:.3f}") for D in dims_Q], "INFO")
            frow("Amortization gap/point (test, nats)",
                 [msd([r['gap_test_pp'] for r in P[D]], "{:.2f}") for D in dims_Q], "COST")
            if 'closed_form' in Q_E_STEPS:
                C = {D: sel('Q', D, e_step='closed_form') for D in dims_Q}
                frow("Compactness: params PQC / mean-field",
                     [f"{np.mean([r['n_params'] for r in P[D]]):.0f} / {np.mean([r['n_params'] for r in C[D]]):.0f}"
                      f" (1/{np.mean([r['n_params'] for r in C[D]]) / max(1.0, np.mean([r['n_params'] for r in P[D]])):.0f})"
                      for D in dims_Q], "GAIN")
                frow("Speed of assigning new points",
                     [f"{np.mean([r['us_assign'] for r in P[D]]):.1f} vs {np.mean([r['us_assign'] for r in C[D]]):.1f} us"
                      for D in dims_Q], "PQC vs CF")
                frow("Cost: training time PQC / CF", [ratio_cell(P[D], C[D], 'time') for D in dims_Q], "COST")

        fout("")
        fout("Marks: [+] clear gain (p < 0.05, or better in all runs with >= 5 runs)   [(+)] gain, not significant")
        fout("       [0] no effect   [(-)] loss, not significant   [-] clear loss.   Verdict over D: YES = clear gain")
        fout("       in >= 2 dimensions, PARTLY = in 1, TREND = same direction everywhere but not significant.")
        fout("       Stability rows: ratio < 0.8 = Riemannian less variable [+], > 1.25 = more variable [-].")
        fout("=" * FW)
        for x in final:
            out(x)

        path = os.path.join(OUT_DIR, f"{CLAIMS_PREFIX}_summary.txt")
        with open(path, 'w', encoding='utf-8') as f:
            f.write("\n".join(report) + "\n")
        saved.append(path)
        print("\nSaved:")
        for p in saved:
            if p:
                print(f"  {p}")

    # ================================================================================
    # Run
    # ================================================================================
    if RUN_FACTORIAL:
        run_factorial()
    if RUN_EXP_R1 or RUN_EXP_R2 or RUN_EXP_Q:
        run_claims()
