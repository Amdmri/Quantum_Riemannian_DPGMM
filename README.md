# QR-AVDP-GMM

**Quantum-Riemannian Accelerated Variational Dirichlet Process Gaussian Mixture Models for Nonparametric Clustering**

This repository contains the PyTorch implementation and the experiment scripts of QR-AVDP-GMM. The method builds on the greedy, kd-tree accelerated variational Dirichlet process Gaussian mixture of Kurihara et al. It infers the number of clusters from the data (starting from a single cluster) and learns the concentration parameter α. Two optional components can be switched on independently:

| Component | Option | Description |
|---|---|---|
| **Riemannian M-step** | `m_step="riemannian"` | After every closed-form M-step, the Normal–Wishart parameters of all components are refined jointly. The refinement minimizes the collapsed variational free energy on the SPD manifold with Riemannian L-BFGS, using the reparametrization of Hosseini & Sra (2020). It is accepted only if the bound decreases. |
| **PQC E-step** | `e_step="pqc"` | An amortized posterior q_φ(z \| x) given by a simulated 4-qubit parameterized quantum circuit (angle embedding, 3 entangling layers, Pauli-Z readout) and a linear head. It has 12 + 5K parameters and is fitted in every E-step by minimizing its amortization gap. |
| **kd-tree acceleration** | `opts['use_kd_tree'] = 1` | The points of a kd-tree node share one responsibility vector, as in Kurihara et al. |
| **Classical amortized baselines** | `e_step="mlp"` / `e_step="linear"` | The same four input features and the same linear head as the PQC, with a tanh encoder (20 + 5K parameters) or no encoder, i.e. softmax regression (5K parameters). Used for a like-for-like comparison with the PQC. |

> **Note.** All quantum computations are exact classical state-vector simulations in PyTorch. No quantum hardware or quantum SDK is used, and no claim of quantum advantage is made.

> **What to expect.** The amortized PQC posterior is a subfamily of the mean-field family, so it cannot represent dependence between the assignments of different observations. In our experiments the Riemannian M-step lowers the free energy on all four texture datasets and improves ARI/NMI on the datasets with 28–61 classes, at three to nine times the runtime. The PQC posterior needs two to three orders of magnitude fewer parameters than the mean-field posterior but gives a lower ARI; it beats the tanh encoder of similar size on three of four datasets, but never linear softmax regression. Combining both components is harmful, and the kd-tree does not reduce the runtime at the data sizes used (N ≤ 5612). See the paper for the full results and statistical tests.

---

## Project structure

```
project/
├── main.py                  # model class `Main` + experiment runner
├── src/                     # implementation
│   ├── Helper.py            # priors, closed-form updates, free energy
│   ├── VDPGMUtils.py        # greedy search, split/merge, update loop
│   ├── Q_of_Z.py            # closed-form (mean-field) E-step
│   ├── KDTreePartition.py   # kd-tree construction and refinement
│   ├── RiemannianHelper.py  # Riemannian M-step (collapsed bound on the SPD manifold)
│   ├── RiemannianSPD.py     # SPD geometry and Riemannian L-BFGS
│   └── QuantumPosterior.py  # PQC / classical amortized E-step
└── experiments/
    ├── Syntheticdata.py                  # factorial study (kd-tree × M-step × E-step)
    ├── KTH-TIPS.py                       #   one script per dataset
    ├── Kylberg(6class).py
    ├── Kylberg(Fulldataset).py
    ├── SuroTex.py
    ├── Curet.py
    ├── KTH-TIPS_claims.py                # claims experiments R1, R2, Q
    ├── Kylberg(Fulldataset)_claims.py    #   (train/test splits, random inits,
    ├── SuroTex_claims.py                 #    classical amortized baselines)
    └── Curet_claims.py
results/
└── claims/                  # outputs of the *_claims.py runs reported in the paper
    ├── KTH-TIPS/
    ├── Kylberg-full/
    ├── SuroTex/
    └── CUReT/
```

---

## Requirements

- Python ≥ 3.9
- PyTorch, torchvision
- NumPy, SciPy, scikit-learn
- OpenCV (`opencv-python`)

```bash
pip install torch torchvision numpy scipy scikit-learn opencv-python
```

The texture experiments extract DINOv2 features through `torch.hub` (`facebookresearch/dinov2`). An internet connection is needed the first time; the features are then cached (see below). A GPU is used for feature extraction if available. The clustering itself runs on the CPU in double precision.

---

## Running the experiments

Run everything from any folder with `python main.py`. The runner executes the selected script in `experiments/` as if it were started directly.

Run the default experiment (`DEFAULT_EXPERIMENTS` in `main.py`, initially SuroTex):
```bash
python main.py
```

Run one dataset:
```bash
python main.py KTH-TIPS
```

Run the claims experiments of one dataset:
```bash
python main.py KTH-TIPS_claims
```

Run several datasets, one after the other:
```bash
python main.py synthetic curet
```

Run all experiments (factorial and claims scripts; this takes many hours):
```bash
python main.py all
```

List the available experiments:
```bash
python main.py --list
```

Experiment names are matched ignoring case, `.py`, `-`, `_` and brackets, and a unique beginning of a name is enough. For example, `kth-tips`, `KTH_TIPS` and `kthtips` all select `KTH-TIPS.py`; `kylberg6class` selects `Kylberg(6class).py`; `synthetic` selects `Syntheticdata.py`. An exact match is preferred, so `curet` selects `Curet.py` and `curet_claims` selects `Curet_claims.py`. The name `kylberg` alone is ambiguous and is rejected.

### Datasets

The image datasets are **not** included in this repository. Download them from the original
sources below and follow the licence and citation terms stated there:

| Script | Dataset | Download |
|---|---|---|
| `Syntheticdata.py` | Synthetic Gaussian mixture with known ground truth (K = 10, ill-conditioned covariances with condition number 100), D ∈ {16, 32, 64} | generated by the script, no download |
| `KTH-TIPS.py` | KTH-TIPS, 10 materials, 810 images (200 × 200 crops) | [KTH-TIPS download page](https://www.csc.kth.se/cvap/databases/kth-tips/download.html) |
| `Kylberg(6class).py` | Kylberg texture dataset, small 6-class subset | [Kylberg dataset, subset page](https://www.cb.uu.se/~gustaf/texture/) |
| `Kylberg(Fulldataset).py` | Kylberg Texture Dataset v1.0, 28 classes, 4480 images, *without rotated patches* | [Kylberg Texture Dataset v1.0](https://user.it.uu.se/~gusky180/texture/) |
| `SuroTex.py` | SuroTex, 50 classes, 5000 images | [SuroTex on Mendeley Data](https://data.mendeley.com/datasets/t6mdbpy2yk/2) (DOI 10.17632/t6mdbpy2yk.2) |
| `Curet.py` | CUReT, 61 materials, 5612 images (cropped greyscale version, 92 images per class) | [Columbia-Utrecht database (original)](https://www.cs.columbia.edu/CAVE/software/curet/); cropped version: [Oxford VGG texture data](https://www.robots.ox.ac.uk/~vgg/research/texclass/data.html) |

After downloading, extract every dataset into a folder `data/` in the project root, with the
following folder names (the `data/` folder is excluded from git by `.gitignore`):

```
project/
└── data/
    ├── KTH-TIPS/          # KTH-TIPS (class folders inside)
    ├── Kylberg-6class/    # Kylberg 6-class subset
    ├── Kylberg-full/      # Kylberg v1.0 without rotations
    ├── SuroTex/           # SuroTex
    └── CUReT/             # cropped greyscale CUReT
```

The class folders may also be one or two levels deeper (e.g. `data/SuroTex/SuroTex/texture000/`);
they are found automatically. To keep the datasets somewhere else, set the environment variable
`QRAVDP_DATA` to the folder that contains these sub-folders, e.g. in PowerShell
`$env:QRAVDP_DATA = "D:\datasets"` or in bash `export QRAVDP_DATA=/path/to/datasets`. Alternatively,
replace `ROOT_DIR` at the top of the configuration section of a script by the full path.
Please cite the original dataset papers when you use the data (see *References*).

The `*_claims.py` scripts use the same datasets and the same folders as the factorial script of that dataset.

### What a factorial experiment does

Each texture script (`KTH-TIPS.py`, `Kylberg(Fulldataset).py`, `SuroTex.py`, `Curet.py`, ...):
1. extracts DINOv2 ViT-S/14 features (224 × 224 input, ImageNet normalization, 384-d CLS token) and caches them;
2. in every run, standardizes the features and reduces them by PCA to D ∈ {16, 32, 64};
3. runs all 2 × 2 × 2 = 8 models (kd-tree × M-step × E-step) on the same data, so all comparisons are paired;
4. repeats this for `N_RUNS` runs (default 5) on stratified 80 % subsamples;
5. reports ACC (Hungarian matching), ARI, NMI, purity, active clusters, free energy, amortization gap and run time, and tests the effect of each component with the Wilcoxon signed-rank test.

### What a claims experiment does

Each `*_claims.py` script (KTH-TIPS, Kylberg, SuroTex, CUReT) uses the greedy model (`initial_K = 1`, learned α) and runs three experiments for D ∈ {16, 32, 64}:

| Experiment | Design | Recorded |
|---|---|---|
| **R1** – convergence and generalization | `N_RUNS` = 10 stratified train/test splits (20 % of each class held out; standardization and PCA fitted on the training images only), both M-steps on the same split | VB iterations, number of M-steps, run time, free-energy traces, F\* before/after every Riemannian refinement, final free energy, held-out log predictive likelihood per test point, active K, ARI/NMI/ACC, condition numbers of the fitted covariances |
| **R2** – robustness to initialization | all images, 10 random split initializations (`init_of_split = 'rnd'`), both M-steps with the same seed | final free energy, ARI, active K, run time; sd and range over the seeds |
| **Q** – amortized posterior on new points | `Q_N_RUNS` = 5 train/test splits per D, models trained with each E-step in `('closed_form', 'pqc', 'mlp', 'linear')` | on the test images: ARI/NMI/ACC of the amortized assignment, agreement with the optimal closed-form assignment r\*, test amortization gap KL(q_φ ‖ r\*), time per test point; training F, F\*, gap and number of parameters |

All comparisons are paired; differences are reported as mean ± sd with sign counts and Wilcoxon signed-rank p-values. With 5 pairs the smallest attainable p-value is 0.0625, so the results of experiment Q are also pooled over D (15 splits). The comparison of the PQC with the classical amortized posteriors in the paper is computed from the `_runs.csv` files of experiment Q.

Note that in this conjugate model the optimal assignment r\* of a new point is also available in closed form, at a cost O(K D²) per point; the amortized posterior costs O(4^Q + Q K) per point, independent of D, and pays for this with the amortization gap.

### Configuration

The main settings are at the top of each experiment script:

| Setting | Meaning |
|---|---|
| `ROOT_DIR` | dataset folder |
| `FEATURE_MODEL` | `'dinov2_vits14'` (default), `'dinov2_vitb14'` or `'resnet50'` |
| `PCA_DIMS` | PCA dimensions, default `(16, 32, 64)` |
| `KD_SETTINGS`, `M_STEPS`, `E_STEPS` | factors of the design; remove an entry to skip it |
| `N_RUNS`, `SUBSAMPLE_FRAC` | number of paired runs and subsample fraction |
| `LEARN_ALPHA`, `ALPHA_PRIOR` | learned α with a Gamma(1, 1) prior (default) |
| `RIEMANNIAN_OPTS` | L-BFGS settings: `max_iter=20`, `memory=10`, `tol_grad=1e-6`, `tol_f=1e-9` |
| `QUANTUM_OPTS` | PQC settings: `n_qubits=4`, `n_layers=3`, `lr=0.05`, `max_steps=300`, `shots=0` |

The `*_claims.py` scripts have in addition:

| Setting | Meaning |
|---|---|
| `RUN_EXP_R1`, `RUN_EXP_R2`, `RUN_EXP_Q` | switch the three experiments on or off |
| `PCA_DIMS`, `N_RUNS`, `TEST_FRAC` | D sweep, number of seeds per D and held-out fraction for R1/R2 (default `(16, 32, 64)`, 10, 0.2) |
| `Q_DIMS`, `Q_N_RUNS`, `Q_E_STEPS`, `Q_M_STEP` | D sweep, seeds per D, E-steps compared and M-step used in experiment Q |
| `TIME_REPS` | repetitions for timing the assignment of test points |

### Output

Results are written next to the experiment script, i.e. in `experiments/`, with the prefix `OUT_PREFIX`:

- `<prefix>_table_D16.txt`, `_D32.txt`, `_D64.txt`: all eight models per PCA dimension (mean ± sd);
- `<prefix>_table_effects.txt`: paired effects of the Riemannian M-step and of the PQC E-step, with Wilcoxon tests;
- `<prefix>_runs.csv`: every single run;
- `feature_cache/`: cached deep features, reused when the image list is unchanged.

The claims scripts write, with the prefix `OUT_PREFIX` (e.g. `results_curet_claims`):

- `<prefix>_runs.csv`: every run of every experiment (R1, R2, Q);
- `<prefix>_traces.csv`: free-energy traces of the main refinement phases (R1);
- `<prefix>_mgain.csv`: F\* before and after every Riemannian M-step (R1);
- `<prefix>_summary.txt`: all printed tables, ending with an *overall effect* table (one row per question, one column per D).

The outputs of the claims runs reported in the paper are included in `results/claims/<dataset>/`, so the tables of the paper (including the comparison of the PQC with the classical amortized posteriors) can be checked without re-running the experiments. New runs write their files to `experiments/`, which is ignored by git.

---

## Using the model directly

```python
import torch
torch.set_default_dtype(torch.float64)               # the model works in double precision

from main import Main

# three well-separated Gaussian clusters, data matrix of shape (D, N)
X = torch.cat([torch.randn(16, 300) + 5 * i for i in range(3)], dim=1)

model = Main(m_step="riemannian", e_step="closed_form")
res = model.vdpgm(X, {
    'initial_K': 1, 'do_greedy': 1, 'do_sort': 1,
    'use_kd_tree': 0, 'learn_alpha': True, 'get_q_of_z': 1,
})

labels = res['q_of_z'].argmax(1)                     # cluster assignment of every point
print(labels.unique().numel(), float(res['free_energy']), float(res['alpha']))
```

Set `torch.set_default_dtype(torch.float64)` before creating data, as the experiment scripts do; otherwise float32 data raise a dtype error. `res['K']` counts the columns of the variational posterior including the empty buffer component of the truncation, so count the clusters from `q_of_z` as above.

Options of `Main`:

- `m_step`: `"closed_form"` (Kurihara's update) or `"riemannian"` (closed-form update followed by Riemannian refinement).
- `e_step`: `"closed_form"` (mean-field), `"pqc"` (simulated quantum circuit, 12 + 5K parameters), `"mlp"` (classical tanh encoder with the same head, 20 + 5K parameters) or `"linear"` (softmax regression with the same head, 5K parameters). The last two are the classical amortized baselines.

Main entries of the returned dictionary: `K` (columns incl. the buffer), `free_energy`, `alpha` (E[α]), `hp_posterior`, `q_of_z`, `elapsed_time`. For amortized E-steps it also contains `free_energy_collapsed` (F\*), `amortization_gap` (F − F\*), `posterior_params` and `q_of_z_amortized`.

---

## Citation

If you use this code, please cite:

```bibtex
@article{heydari_qravdpgmm,
  title   = {Quantum-Riemannian Accelerated Variational Dirichlet Process Gaussian
             Mixture Models for Nonparametric Clustering},
  author  = {Heydari, A. and Hadipour, A. and Ebrahimpour-Komleh, H. and Dehghani, F.},
  journal = {(under review)},
  year    = {2026}
}
```

## References

- K. Kurihara, M. Welling, N. Vlassis. Accelerated variational Dirichlet process mixtures. *NeurIPS*, 2006.
- D. M. Blei, M. I. Jordan. Variational inference for Dirichlet process mixtures. *Bayesian Analysis*, 1(1), 2006.
- R. Hosseini, S. Sra. An alternative to EM for Gaussian mixture models: batch and stochastic Riemannian optimization. *Mathematical Programming*, 181, 2020.
- M. Oquab et al. DINOv2: Learning robust visual features without supervision. *TMLR*, 2024.

Datasets:
- E. Hayman, B. Caputo, M. Fritz, J.-O. Eklundh. On the significance of real-world conditions for material classification. *ECCV*, 2004. (KTH-TIPS)
- G. Kylberg. The Kylberg Texture Dataset v. 1.0. External report (Blue series) No. 35, Centre for Image Analysis, Uppsala University, 2011.
- M. A. Putra, Wahyono, A. Harjoko. SuroTex: Surrounding texture dataset. *Data in Brief*, 59, 111292, 2025.
- K. J. Dana, B. van Ginneken, S. K. Nayar, J. J. Koenderink. Reflectance and texture of real-world surfaces. *ACM Transactions on Graphics*, 18(1), 1999. (CUReT)
- M. Varma, A. Zisserman. A statistical approach to texture classification from single images. *International Journal of Computer Vision*, 62, 2005. (cropped CUReT version)
