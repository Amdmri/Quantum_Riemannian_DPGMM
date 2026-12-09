# Experiments supporting the two claims of the thesis on CUReT (curetgrey; pretrained deep features),
# with the GREEDY variational DPGMM: initial_K = 1 and the number of clusters K is always
# determined by the algorithm (greedy splitting + learned alpha), never fixed in advance.
#
# Claim R (Riemannian M-step, Hosseini & Sra 2020):
#   "converges in fewer iterations, reaches better optima, and is more stable across
#    initialisations, especially for ill-conditioned or high-dimensional clusters."
# Claim Q (amortized PQC E-step):
#   "gives a compact posterior that assigns new points directly, with a measured
#    amortization gap, compared fairly against classical posteriors of the same size."
#
# Experiment R1  - convergence, per-M-step gain, held-out likelihood      (both M-steps)
#   For each PCA dimension D and each seed: stratified train/test split (TEST_FRAC per class),
#   standardisation + PCA fitted on the training images only, init_of_split = 'pc'.
#   Both M-steps are run on the same training set (paired). Recorded per run:
#     * VB iterations of the main refinement phases (after every accepted split) and in total
#       (incl. the split-candidate sub-problems), number of M-steps, wall-clock time;
#     * the free-energy trace of every main refinement phase (saved for convergence plots);
#     * Riemannian only: F* before / after the refinement in EVERY M-step (gain in nats,
#       fraction of M-steps improved);
#     * final free energy (paired, same data), held-out log predictive likelihood per test
#       point (Student-t mixture of the variational posterior), active K, ARI/NMI/Acc on the
#       training set, median log10 condition number of the fitted cluster covariances.
#   The D sweep (16 / 32 / 64) is the "high-dimensional / ill-conditioned" axis.
#
# Experiment R2  - stability across initialisations                       (both M-steps)
#   All images, init_of_split = 'rnd' (random split initialisation), one seed per run,
#   both M-steps with the same seed. Recorded: final F, active K, ARI, time.
#   Stability = sd and range of F, ARI and K over the seeds (smaller = more stable).
#
# Experiment Q   - amortized posterior on new points                      (E-steps)
#   For each D in Q_DIMS and seed: the same kind of train/test split. The model is trained
#   on the training images with each E-step in Q_E_STEPS (M-step Q_M_STEP). On the TEST
#   images (never seen in training):
#     * amortized assignment q_phi(z|x) (pqc / mlp / linear) without any inference;
#     * reference: optimal closed-form assignment r*(z|x) for the same trained model;
#     * test amortization gap  mean_n KL(q_phi(.|x_n) || r*_n), agreement of the argmax
#       with r*, ARI / NMI / Acc of the amortized assignment, time per test point;
#     * training free energy F, F*, gap F - F*, number of posterior parameters.
#   pqc vs mlp vs linear use the same head and the same n_qubits input features
#   (pqc: n_layers*n_qubits encoder parameters, mlp: n_qubits^2 + n_qubits, linear: 0).
#
# Reporting: mean +- sd over seeds, paired differences with sign counts and Wilcoxon
# signed-rank p-values; free energies are only compared within a pair (same data, same D).
# Files written next to this script (OUT_PREFIX):
#   *_runs.csv     every run of every experiment
#   *_traces.csv   free-energy traces of the main refinement phases (R1), for plots
#   *_mgain.csv    F* before / after every Riemannian M-step (R1)
#   *_summary.txt  all printed tables, ending with the OVERALL EFFECT table
#
# The script ends with one compact OVERALL EFFECT table in the terminal: one row per question
# (better optimum, generalisation, iterations, robustness, cost; PQC vs MLP / linear /
# closed form, gap, compactness, speed), one column per PCA dimension, and a verdict.
#
# Notes
# * Claim Q, honestly: in this conjugate model the optimal r*(z|x) of a new point is also
#   available in closed form, at cost O(K D^2) per point; the amortized posterior costs
#   O(4^Q + Q K) per point independent of D. The measured advantage is therefore a cost that
#   does not grow with D plus a compact, hardware-compatible posterior, paid for by the gap.
# * Requires main.py / QuantumPosterior.py with Main(m_step=..., e_step=...).


if __name__ == '__main__':

    import os
    import time
    import cv2
    import numpy as np
    import torch
    import io
    import csv
    import contextlib
    from scipy.stats import wilcoxon

    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import (
        adjusted_rand_score,
        normalized_mutual_info_score,
        homogeneity_score,
        completeness_score,
        v_measure_score,
    )
    from scipy.optimize import linear_sum_assignment

    from main import Main

    torch.manual_seed(0)
    np.random.seed(0)

    # ================================================================
    # 1. Configuration
    # ================================================================
    # Dataset folder. CUReT, cropped greyscale version (61 materials, 92 images each).
    # Download it from
    #   https://www.robots.ox.ac.uk/~vgg/research/texclass/data.html
    #   original database: https://www.cs.columbia.edu/CAVE/software/curet/
    # and extract it to  <project>/data/CUReT/
    # (class folders may be one or two levels deeper; they are found automatically),
    # or set the environment variable QRAVDP_DATA to another folder that contains CUReT/,
    # or replace ROOT_DIR below by the full path of the dataset folder.
    PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR  = os.environ.get("QRAVDP_DATA", os.path.join(PROJECT_DIR, "data"))
    ROOT_DIR  = os.path.join(DATA_DIR, "CUReT")
    if not os.path.isdir(ROOT_DIR):
        raise FileNotFoundError(f"Dataset folder not found: {ROOT_DIR}\n"
                                "Download the dataset from https://www.robots.ox.ac.uk/~vgg/research/texclass/data.html\n"
                                "and extract it there (see README.md).")
    FEATURE_MODEL     = 'dinov2_vits14'   # 'resnet50' | 'dinov2_vits14' | 'dinov2_vitb14'
    FEATURE_IMG_SIZE  = 224               # network input size (multiple of 14 for DINOv2)
    FEATURE_BATCH     = 32                # images per forward pass
    FEATURE_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_cache")
    KD_DEPTH  = 4           # KD-tree depth

    # Which experiments to run
    RUN_EXP_R1 = True     # R1: convergence / per-M-step gain / held-out likelihood
    RUN_EXP_R2 = True     # R2: stability across random split initialisations
    RUN_EXP_Q  = True     # Q : amortized posterior on new (test) points

    PCA_DIMS   = (16, 32, 64)       # D sweep for R1 and R2
    N_RUNS     = 10                 # seeds per D for R1 and R2
    TEST_FRAC  = 0.2                # fraction of each class held out (R1 and Q)

    Q_DIMS     = (16, 32, 64)       # D sweep for Q
    Q_N_RUNS   = 5                  # seeds per D for Q
    Q_E_STEPS  = ('closed_form', 'pqc', 'mlp', 'linear')
    Q_M_STEP   = 'closed_form'      # M-step used in experiment Q ('closed_form' or 'riemannian')
    TIME_REPS  = 20                 # repetitions for timing the assignment of test points

    QUIET_MODEL = True              # hide the per-iteration output of the model
    OUT_DIR     = os.path.dirname(os.path.abspath(__file__))   # where result files go
    OUT_PREFIX  = "results_curet_claims"                        # file name prefix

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
    # 2. Load CUReT (curetgrey) dataset
    # ================================================================
    print("=" * 70)
    print("LOADING CUReT (curetgrey) DATASET")
    print("=" * 70)

    IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pgm", ".ppm")

    def has_images(d):
        for _, _, files in os.walk(d):
            if any(f.lower().endswith(IMAGE_EXT) for f in files):
                return True
        return False

    def count_image_subdirs(d):
        try:
            return sum(1 for s in os.listdir(d)
                       if os.path.isdir(os.path.join(d, s)) and has_images(os.path.join(d, s)))
        except OSError:
            return 0

    def find_class_root(base):
        # The folder that directly contains the class folders: base itself, or one
        # or two levels deeper (e.g. "curetgrey/curetgrey/sample01/...").
        # A folder qualifies when at least 3 of its sub-folders contain images.
        if count_image_subdirs(base) >= 3:
            return base
        for entry in sorted(os.listdir(base)):
            level1 = os.path.join(base, entry)
            if os.path.isdir(level1):
                if count_image_subdirs(level1) >= 3:
                    return level1
                for entry2 in sorted(os.listdir(level1)):
                    level2 = os.path.join(level1, entry2)
                    if os.path.isdir(level2) and count_image_subdirs(level2) >= 3:
                        return level2
        return base   # fallback

    CLASS_ROOT = find_class_root(ROOT_DIR)
    print(f"Class root   : {CLASS_ROOT}")

    path_list, y_list = [], []
    class_names = sorted([
        d for d in os.listdir(CLASS_ROOT)
        if os.path.isdir(os.path.join(CLASS_ROOT, d)) and has_images(os.path.join(CLASS_ROOT, d))
    ])

    for label, class_name in enumerate(class_names):
        class_path = os.path.join(CLASS_ROOT, class_name)
        # walk sub-folders too (in case a class folder contains sub-folders)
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
                              f"curetgrey_{FEATURE_MODEL}_{FEATURE_IMG_SIZE}.npz")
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
    shown = ', '.join(class_names) if K_true <= 12 else \
        ', '.join(class_names[:5]) + ', ..., ' + ', '.join(class_names[-3:])
    print(f"Classes      : {K_true}  ({shown})")
    print(f"Samples (N)  : {N_all}")
    print(f"Raw features : {D_raw}  ({FEATURE_MODEL} features)")
    print("=" * 70)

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
        path = os.path.join(OUT_DIR, f"{OUT_PREFIX}_{name}.csv")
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
    out(f"CUReT ({FEATURE_MODEL} features) - greedy KD-tree VDPGM, initial_K=1, {alpha_txt}")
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
    fout("OVERALL EFFECT  -  CUReT, greedy KD-tree VDPGM (initial_K = 1, K chosen by the algorithm)")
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

    path = os.path.join(OUT_DIR, f"{OUT_PREFIX}_summary.txt")
    with open(path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report) + "\n")
    saved.append(path)
    print("\nSaved:")
    for p in saved:
        if p:
            print(f"  {p}")
