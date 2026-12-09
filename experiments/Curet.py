# Full factorial comparison on the CUReT (curetgrey) texture dataset (61 materials, ~5600 images)
# (pretrained deep features):
# KD-tree-accelerated / plain variational DPGMM (Kurihara), greedy splitting, learned alpha,
# initial_K = 1 (the number of clusters is always chosen by the algorithm).
#
# For every PCA dimension D in PCA_DIMS (16, 32, 64) all 2 x 2 x 2 = 8 models are run:
#   KD-tree   : with (use_kd_tree = 1)  /  without (use_kd_tree = 0)
#   M-step    : 'riemannian'  = Kurihara closed-form update + Riemannian (SPD) L-BFGS refinement
#                               (Hosseini & Sra, Math. Programming 2020)
#               'closed_form' = Kurihara's closed-form (Euclidean) update only
#   E-step    : 'closed_form' = mean-field update q(z) = softmax(log_lambda)
#               'pqc'         = amortized posterior q_phi(z|x) from a simulated parameterized
#                               quantum circuit + linear head (QuantumPosterior.py)
#
# Runs
# ----
# N_RUNS = 1: one run per model on all images (seed SEED); the algorithm is
#   deterministic (initial_K = 1, principal-component splits), so one run is the result.
# N_RUNS > 1: run r uses a stratified random subsample (SUBSAMPLE_FRAC of every class, seed
#   SEEDS[r]); standardisation + PCA are re-fitted on it; ALL 8 models of a D use the same
#   subsample in run r (paired design). Tables then show mean +- sd.
#
# Output: four tables, printed at the end and saved separately (next to this script)
#   Table 1-3  <OUT_PREFIX>_table_D16.txt / _D32.txt / _D64.txt
#              one row per model: active K, E[alpha], free energy F, amortization gap F - F*
#              (PQC only), time, Accuracy, ARI, NMI, Purity, normalised dispersion
#   Table 4    <OUT_PREFIX>_table_effects.txt
#              A1. effect of the Riemannian M-step with the closed-form E-step (main result):
#                  Riemannian vs Euclidean, paired with the same D, KD-tree setting and data
#              A2. the same comparison with the PQC E-step (reported separately, because the
#                  variability of the PQC fits would otherwise hide the M-step effect)
#              B. effect of the PQC E-step: PQC vs closed-form, paired with the same D,
#                 KD-tree setting, M-step and data
#              cells: mean paired difference | pairs better / pairs | Wilcoxon p | [mark]
#   plus <OUT_PREFIX>_runs.csv with every single run.
#
# Notes
# * Free energies are only compared within pairs (same D, same data, same KD-tree setting):
#   the KD-tree bound and the plain bound are different objectives, and different PCA
#   dimensions are different data spaces.
# * With a PQC E-step the free energy is F = F* + amortization gap, F* being the value with
#   the closed-form q(z); so "free energy" of PQC vs closed-form includes the gap.
# * The data are flat PCA vectors in R^D; "Riemannian" refers only to how the cluster
#   parameters are optimised (on the SPD manifold).
# * Requires main.py / QuantumPosterior.py with Main(m_step=..., e_step=...).
# * Running without the KD-tree processes every image in every E-step: slower, especially
#   with the PQC E-step and at D = 64.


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
    PCA_DIMS  = (16, 32, 64)  # PCA dimensions (one table each)
    KD_DEPTH  = 4             # KD-tree depth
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

    QUIET_MODEL = True                          # hide the per-iteration output of the model
    OUT_DIR     = os.path.dirname(os.path.abspath(__file__))
    OUT_PREFIX  = "results_curet_comparison"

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
        lines = [f"TABLE {t_no} - CUReT ({FEATURE_MODEL} features), PCA D = {D} "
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

    lines = [f"TABLE 4 - EFFECTS on CUReT ({FEATURE_MODEL} features); {run_txt}",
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
