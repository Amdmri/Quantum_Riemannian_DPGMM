"""
KD-tree-accelerated Variational DPGMM on the Kylberg (6-class) texture dataset, using PRETRAINED
DEEP FEATURES (ResNet-50 or DINOv2) instead of raw pixels, with a choice of M-step (M_STEP):
  'riemannian'  : Kurihara's closed-form update + Riemannian (SPD) refinement of the cluster
                  parameters (Hosseini & Sra, Math. Programming 2020)
  'closed_form' : Kurihara's original closed-form variational update only (Euclidean baseline)

Pipeline
--------
1. Load all images from Kylberg (6-class subset, one sub-folder per class).
2. Map every image to a feature vector with a pretrained network (FEATURE_MODEL):
     'resnet50'      : ImageNet ResNet-50 (torchvision), global-average-pooled, 2048-dim
     'dinov2_vits14' : DINOv2 ViT-S/14 (Meta, torch.hub), CLS token, 384-dim
     'dinov2_vitb14' : DINOv2 ViT-B/14, CLS token, 768-dim
   Images are loaded in colour (grayscale images are repeated over 3 channels),
   resized to 224x224 and normalised with the ImageNet mean/std.
   Features are cached in FEATURE_CACHE_DIR, so the network runs only once per dataset.
3. Standardise (zero mean, unit variance per feature).
4. Reduce to D PCA dimensions, for each D in PCA_DIMS = (64, 32, 16).
5. Run the KD-tree-accelerated variational DPGMM with the chosen M-step:
   M_STEP = 'riemannian' : each M-step = Kurihara's closed-form variational update, followed
       by Riemannian L-BFGS on SPD(D+1) that refines the Normal-Wishart parameters
       (m_c, B_c) of every cluster, using the Hosseini-Sra reformulation
           S_c = [[B_c/eta_c + m_c m_c^T, m_c], [m_c^T, 1]].
   M_STEP = 'closed_form': Kurihara's closed-form variational update only.
   The variational inference (q(z), q(V), q(mu, Lambda)) and the free energy are the same
   in both cases; only the optimiser of (m_c, B_c) differs, so the two runs are directly
   comparable (same features, same options, same metrics).
6. Report the same metric set as the Euclidean baseline:
   ARI, NMI, Clustering Accuracy (Hungarian), Overall Purity,
   Avg Cluster Purity, Avg Class Purity, and Total / Normalized Euclidean
   Dispersion (within-cluster sum of squares, and its ratio to that of the
   ground-truth partition), for every PCA dimension, followed by a summary table.

Concentration parameter alpha
-----------------------------
LEARN_ALPHA = True  : alpha is data-driven. alpha ~ Gamma(s1, s2) (ALPHA_PRIOR, shape/rate)
                      and its variational posterior q(alpha) = Gamma(w1, w2) is learned
                      jointly with q(V) (Blei & Jordan 2006). E[alpha] is reported.
LEARN_ALPHA = False : alpha is fixed to ALPHA (the previous behaviour).
Free energies of the two settings are different objectives and must not be compared;
compare the clustering metrics instead.

What "Riemannian" means here (M_STEP = 'riemannian')
----------------------------------------------------
The data are still pixel/PCA vectors in flat R^D with a Gaussian-Wishart prior,
exactly as in the Euclidean baseline. The Riemannian geometry is used only for
*optimising* the cluster covariance/mean parameters on the SPD manifold.
This is different from a model whose data points themselves are SPD matrices
(e.g. covariance descriptors on SPD(m) with the AIRM metric).

Notes on the image-to-vector mapping
------------------------------------
Only the mapping from image to vector differs from the raw-pixel version of this
script; standardisation, PCA, the model, all options and all metrics are identical.
The deep features are still high-dimensional (384-2048) relative to the number of
images per class, so PCA compression is kept. Kylberg images are 576x576
grayscale; they are resized to 224x224 and repeated over 3 channels for the network. With PCA_DIM = 64 the Riemannian step works
on 65x65 SPD matrices per cluster; set PCA_DIM lower (e.g. 32) to speed it up.
Requirements: pip install torchvision ; the first run downloads the network weights
(ResNet-50 from download.pytorch.org, DINOv2 from github.com / dl.fbaipublicfiles.com).
"""

if __name__ == '__main__':

    import os
    import time
    import cv2
    import numpy as np
    import torch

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

    torch.manual_seed(42)
    np.random.seed(42)

    # ================================================================
    # 1. Configuration
    # ================================================================
    # Dataset folder. Kylberg texture dataset, 6-class subset.
    # Download it from
    #   https://www.cb.uu.se/~gustaf/texture/
    # and extract it to  <project>/data/Kylberg-6class/
    # (class folders may be one or two levels deeper; they are found automatically),
    # or set the environment variable QRAVDP_DATA to another folder that contains Kylberg-6class/,
    # or replace ROOT_DIR below by the full path of the dataset folder.
    PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR  = os.environ.get("QRAVDP_DATA", os.path.join(PROJECT_DIR, "data"))
    ROOT_DIR  = os.path.join(DATA_DIR, "Kylberg-6class")
    if not os.path.isdir(ROOT_DIR):
        raise FileNotFoundError(f"Dataset folder not found: {ROOT_DIR}\n"
                                "Download the dataset from https://www.cb.uu.se/~gustaf/texture/\n"
                                "and extract it there (see README.md).")
    FEATURE_MODEL     = 'dinov2_vits14'   # 'resnet50' | 'dinov2_vits14' | 'dinov2_vitb14'
    FEATURE_IMG_SIZE  = 224               # network input size (multiple of 14 for DINOv2)
    FEATURE_BATCH     = 32                # images per forward pass
    FEATURE_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_cache")
    PCA_DIMS  = (64, 32, 16)  # PCA dimensions to compare
    KD_DEPTH  = 4           # KD-tree depth (same as the Euclidean baseline)
    SEED      = 42

    # Concentration parameter alpha of the Dirichlet process
    LEARN_ALPHA = True          # True: data-driven alpha (Gamma prior, learned q(alpha))
                                # False: fixed alpha = ALPHA
    ALPHA_PRIOR = (1.0, 1.0)    # Gamma(shape s1, rate s2) prior on alpha; mean = s1/s2
    ALPHA       = 1.0           # fixed value if LEARN_ALPHA = False
                                # (if LEARN_ALPHA = True the start value is the prior mean)

    # M-step: 'riemannian'  = closed-form update + Riemannian (SPD) L-BFGS refinement
    #         'closed_form' = Kurihara's closed-form update only (Euclidean baseline)
    
    #********************
    M_STEP = 'riemannian'
    #M_STEP = 'closed_form'
    #********************

    # Riemannian optimisation settings (used only if M_STEP = 'riemannian'; all optional)
    RIEMANNIAN_OPTS = {
        'enabled':  True,
        'solver':   'lbfgs',   # 'lbfgs' (recommended) or 'sgd'
        'max_iter': 20,        # L-BFGS iterations per M-step
        'memory':   10,        # L-BFGS memory
        'tol_grad': 1e-6,      # stop when the Riemannian gradient norm is below this
        'tol_f':    1e-9,      # stop when the relative decrease of F is below this
        'verbose':  False,     # True prints every L-BFGS iteration
    }

    # ================================================================
    # 2. Load Kylberg (6-class) dataset
    # ================================================================
    print("=" * 70)
    print("LOADING KYLBERG (6-CLASS) DATASET")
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
        # or two levels deeper (e.g. "Kylberg/<inner folder>/<class>/...").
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
                              f"kylberg6_{FEATURE_MODEL}_{FEATURE_IMG_SIZE}.npz")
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

    if M_STEP not in ('riemannian', 'closed_form'):
        raise ValueError(f"M_STEP must be 'riemannian' or 'closed_form', got {M_STEP!r}")
    METHOD_TXT = ("RIEMANNIAN (SPD) M-STEP" if M_STEP == 'riemannian'
                  else "CLOSED-FORM (EUCLIDEAN) M-STEP")

    # from here on everything runs in float64, exactly as in the raw-pixel version
    torch.set_default_dtype(torch.float64)

    true_labels = np.array(y_list, dtype=np.int64)[keep]
    N, D_raw    = X.shape
    K_true      = len(class_names)

    shown = ', '.join(class_names) if K_true <= 12 else \
        ', '.join(class_names[:5]) + ', ..., ' + ', '.join(class_names[-3:])
    print(f"Classes      : {K_true}  ({shown})")
    print(f"Samples (N)  : {N}")
    print(f"Raw features : {D_raw}  ({FEATURE_MODEL} features)")
    print("=" * 70)

    # ================================================================
    # 3a. Standardise once (independent of the PCA dimension)
    # ================================================================
    scaler = StandardScaler()
    X_std  = scaler.fit_transform(X)                    # (N, feature dim)

    # ================================================================
    # Evaluation metric helpers (same as the Euclidean baseline)
    # ================================================================

    # -- Hungarian clustering accuracy --
    def clustering_accuracy(y_true, y_pred):
        y_true = np.asarray(y_true).ravel()
        y_pred = np.asarray(y_pred).ravel()
        classes  = np.unique(y_true)
        clusters = np.unique(y_pred)
        contingency = np.zeros((len(classes), len(clusters)), dtype=np.int64)
        for i, c in enumerate(classes):
            for j, k in enumerate(clusters):
                contingency[i, j] = np.sum((y_true == c) & (y_pred == k))
        row, col = linear_sum_assignment(-contingency)
        return float(contingency[row, col].sum() / len(y_true))

    # -- Cluster purity, class purity, overall purity --
    def compute_purity_metrics(y_true, y_pred):
        y_true = np.asarray(y_true).ravel()
        y_pred = np.asarray(y_pred).ravel()
        clusters = np.unique(y_pred)
        classes  = np.unique(y_true)
        cp, lp = [], []
        for k in clusters:
            mask = y_pred == k
            if mask.sum() == 0: continue
            cp.append(np.max(np.bincount(y_true[mask].astype(int))) / mask.sum())
        for c in classes:
            mask = y_true == c
            if mask.sum() == 0: continue
            lp.append(np.max(np.bincount(y_pred[mask].astype(int))) / mask.sum())
        avg_cp = float(np.mean(cp)) if cp else 0.0
        avg_lp = float(np.mean(lp)) if lp else 0.0
        return {
            "overall_purity":     0.5 * (avg_cp + avg_lp),
            "avg_cluster_purity": avg_cp,
            "avg_class_purity":   avg_lp,
        }

    # -- Euclidean dispersion (the data still live in R^D) --
    def total_euclidean_dispersion(X, labels):
        """
        Within-cluster sum of squared Euclidean distances to cluster means.
        X: (D, N) numpy array or torch tensor (same layout as given_data).
        """
        X = X.cpu().numpy() if torch.is_tensor(X) else np.asarray(X)
        X = X.T                                   # -> (N, D)
        labels = np.asarray(labels).ravel()
        total = 0.0
        for k in np.unique(labels):
            mask = labels == k
            if mask.sum() <= 1:
                continue
            Xk = X[mask]
            total += float(((Xk - Xk.mean(axis=0)) ** 2).sum())
        return total

    def normalized_euclidean_dispersion(X, pred_labels, true_labels):
        """Dispersion of the predicted partition / dispersion of the GT partition."""
        d_pred = total_euclidean_dispersion(X, pred_labels)
        d_true = total_euclidean_dispersion(X, true_labels)
        return 1.0 if d_true == 0 else d_pred / d_true


    summary = []

    for PCA_DIM in PCA_DIMS:
        print("\n" + "#" * 80)
        print(f"#  PCA_DIM = {PCA_DIM}")
        print("#" * 80)

        # fresh seeds per run so every PCA dimension starts from the same state
        torch.manual_seed(SEED)
        np.random.seed(SEED)

        # ================================================================
        # 3b. PCA for this dimension
        # ================================================================
        print(f"\nReducing to {PCA_DIM} PCA dimensions ...")
        t_pre = time.time()

        pca = PCA(n_components=PCA_DIM, random_state=SEED, svd_solver="randomized")
        X_pca = pca.fit_transform(X_std)                    # (N, PCA_DIM)

        var_explained = pca.explained_variance_ratio_.sum() * 100
        print(f"Variance explained by {PCA_DIM} PCs : {var_explained:.1f}%")
        print(f"Preprocessing time : {time.time() - t_pre:.1f} s")

        # ================================================================
        # 4. Convert to (D, N) torch tensor  [column = one sample]
        # ================================================================
        given_data = torch.tensor(X_pca.T, dtype=torch.float64).contiguous()
        # shape: (PCA_DIM, N)

        # ================================================================
        # 5. Run KD-tree VDPGM with the chosen M-step
        # ================================================================
        print("\n" + "=" * 70)
        print(f"RUNNING KD-TREE VDPGM WITH {METHOD_TXT}")
        print("=" * 70)

        model = Main(m_step=M_STEP)
        # Ensure Helper uses float64 to match given_data
        model.helper.dtype = torch.float64
        # Main builds its KD-tree with depth 4; apply KD_DEPTH explicitly
        model.kdtree_partition.depth = KD_DEPTH

        opts = {
            # algorithm
            'algorithm':    'vdp',
            'initial_K':    1,
            'do_greedy':    1,
            'do_sort':      1,
            'seed':         SEED,

            # KD-tree
            'use_kd_tree':  1,

            # outputs
            'get_q_of_z':        1,
            'get_log_likelihood': 0,   # expensive for large N; enable if needed

            # convergence
            'threshold':    1e-5,
            'ite':          float('inf'),

            # splitting
            'do_split':     0,
            'do_merge':     0,
            'recursive_expanding_depth':     2,
            'recursive_expanding_threshold': 1e-1,
            'recursive_expanding_frequency': 3,
            'max_target_ratio':              0.5,
            'init_of_split':                 'pc',

            # misc
            'collapsed_means': 0,
            'weight':           1,
            'sis':              0,

            # Dirichlet-process concentration parameter
            'learn_alpha':  LEARN_ALPHA,
            'alpha_prior':  ALPHA_PRIOR,
        }
        if not LEARN_ALPHA:
            opts['alpha'] = ALPHA
        if M_STEP == 'riemannian':
            # Riemannian (Hosseini & Sra 2020) optimisation of (m_c, B_c)
            opts['riemannian'] = RIEMANNIAN_OPTS

        results = model.vdpgm(given_data, opts)

        # ================================================================
        # 6. Extract point-level cluster assignments
        #
        #    vdpgm() already calls mk_non_kdtree_q_of_z internally when
        #    use_kd_tree=1 and get_q_of_z=1, so results['q_of_z'] is already
        #    point-level (N, K). No further expansion is needed here.
        # ================================================================
        q_of_z = results['q_of_z']          # (N, K)

        if not isinstance(q_of_z, torch.Tensor):
            q_of_z = torch.tensor(q_of_z, dtype=torch.float64)

        predicted_labels = q_of_z.argmax(dim=1).cpu().numpy()
        cluster_sizes    = q_of_z.sum(dim=0).detach().cpu().numpy()
        active_K         = int((cluster_sizes > 0.005 * N).sum())   # >0.5% of N

        # ================================================================
        # 7. Evaluation metrics  (same as the Euclidean baseline)
        # ================================================================

        acc    = clustering_accuracy(true_labels, predicted_labels)
        ari    = adjusted_rand_score(true_labels, predicted_labels)
        nmi    = normalized_mutual_info_score(true_labels, predicted_labels)
        hom    = homogeneity_score(true_labels, predicted_labels)
        com    = completeness_score(true_labels, predicted_labels)
        vms    = v_measure_score(true_labels, predicted_labels)
        purity = compute_purity_metrics(true_labels, predicted_labels)

        disp_E = total_euclidean_dispersion(given_data, predicted_labels)
        nd_E   = normalized_euclidean_dispersion(given_data, predicted_labels, true_labels)

        # ================================================================
        # 8. Report
        # ================================================================
        print("\n" + "=" * 80)
        print(f"KD-TREE VDPGM + {METHOD_TXT} - KYLBERG (6-CLASS) DATASET")
        print("=" * 80)
        print(f"  Dataset                          : Kylberg (6-class)")
        print(f"  Image -> vector mapping          : {FEATURE_MODEL} features ({D_raw}-dim), "
              f"input {FEATURE_IMG_SIZE}x{FEATURE_IMG_SIZE} RGB")
        print(f"  PCA dimensions (D)               : {PCA_DIM}  ({var_explained:.1f}% variance)")
        print(f"  Total samples (N)                : {N}")
        print(f"  True clusters (K*)               : {K_true}")
        print(f"  KD-tree used                     : {'yes' if opts['use_kd_tree'] else 'no'}")
        if M_STEP == 'riemannian':
            print(f"  M-step                           : riemannian "
                  f"({RIEMANNIAN_OPTS['solver']}, max_iter={RIEMANNIAN_OPTS['max_iter']})")
        else:
            print(f"  M-step                           : closed_form (Kurihara closed-form update)")
        print()
        if LEARN_ALPHA:
            w1, w2 = results['alpha_posterior']
            print(f"  Alpha                            : data-driven, prior Gamma{ALPHA_PRIOR}")
            print(f"  Learned E[alpha]                 : {results['alpha']:.4f}   "
                  f"(q(alpha) = Gamma({w1:.2f}, {w2:.3f}))")
        else:
            print(f"  Alpha                            : fixed = {results['alpha']}")
        print(f"  Inferred K (VDP columns)         : {results['K']}")
        print(f"  Active clusters (mass > 0.5% N)  : {active_K}")
        print(f"  Final free energy (F)            : {float(results['free_energy']):.4f}")
        print(f"  Elapsed time                     : {results['elapsed_time']:.1f} s")
        print()
        print(f"  Cluster sizes: "
              + "  ".join(f"{v:.0f}" for v in sorted(cluster_sizes, reverse=True)
                          if v > 0.005 * N))
        print("-" * 80)
        print(f"  Clustering Accuracy (Hungarian)  : {acc:.4f}")
        print(f"  Adjusted Rand Index (ARI)        : {ari:.4f}")
        print(f"  Normalized Mutual Info (NMI)     : {nmi:.4f}")
        print(f"  Homogeneity                      : {hom:.4f}")
        print(f"  Completeness                     : {com:.4f}")
        print(f"  V-measure                        : {vms:.4f}")
        print(f"  Overall Purity                   : {purity['overall_purity']:.4f}")
        print(f"  Avg Cluster Purity               : {purity['avg_cluster_purity']:.4f}")
        print(f"  Avg Class Purity                 : {purity['avg_class_purity']:.4f}")
        print(f"  Total Euclidean Dispersion       : {disp_E:.2f}")
        print(f"  Normalized Dispersion (Eucl.)    : {nd_E:.4f}")
        print("=" * 80)

        # ================================================================
        # 9. Per-cluster breakdown (for diagnosis)
        # ================================================================
        print("\nPer-cluster breakdown (active clusters only):")
        print(f"  {'Cluster':>8}  {'Size':>7}  {'Dominant true class':>22}  {'Purity':>7}")
        print("  " + "-" * 55)
        for k in np.unique(predicted_labels):
            mask = predicted_labels == k
            sz   = mask.sum()
            if sz < 0.005 * N:
                continue
            dominant_true = np.bincount(true_labels[mask]).argmax()
            pur_k = np.max(np.bincount(true_labels[mask])) / sz
            print(f"  {k:>8}  {sz:>7}  {class_names[dominant_true]:>22}  {pur_k:>7.3f}")
        print("=" * 80)

        summary.append(dict(
            D=PCA_DIM, var=var_explained, K=results['K'], active=active_K,
            alpha=float(results['alpha']),
            F=float(results['free_energy']), time=results['elapsed_time'],
            acc=acc, ari=ari, nmi=nmi, vms=vms,
            pur=purity['overall_purity'], nd=nd_E,
        ))

    # ================================================================
    # 10. Summary over PCA dimensions
    # ================================================================
    alpha_txt = f"learned alpha, prior Gamma{ALPHA_PRIOR}" if LEARN_ALPHA else f"fixed alpha={ALPHA}"
    print("\n" + "=" * 122)
    print(f"SUMMARY - KYLBERG 6-CLASS ({FEATURE_MODEL} features), {METHOD_TXT}, "
          f"use_kd_tree={opts['use_kd_tree']}, do_greedy={opts['do_greedy']}, {alpha_txt}")
    print("=" * 122)
    print(f"  {'PCA D':>5}  {'Var%':>5}  {'K':>3}  {'Active':>6}  {'alpha':>7}  {'Free energy':>14}  {'Time(s)':>8}  "
          f"{'Acc':>6}  {'ARI':>6}  {'NMI':>6}  {'V-meas':>6}  {'Purity':>6}  {'NormDisp':>8}")
    print("  " + "-" * 118)
    for r in summary:
        print(f"  {r['D']:>5}  {r['var']:>5.1f}  {r['K']:>3}  {r['active']:>6}  {r['alpha']:>7.3f}  {r['F']:>14.2f}  "
              f"{r['time']:>8.1f}  {r['acc']:>6.4f}  {r['ari']:>6.4f}  {r['nmi']:>6.4f}  "
              f"{r['vms']:>6.4f}  {r['pur']:>6.4f}  {r['nd']:>8.4f}")
    print("=" * 122)
    print("Note: free energies are not comparable across PCA dimensions (different data spaces);")
    print("compare the clustering metrics instead.")
