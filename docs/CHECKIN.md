# Project Check-in (draft)

> Fill in every **[FILL]** before submitting. Numbers come from
> `python -m src.eval.make_figures table`. Figures come from `results/figures/`.

## 1. Project Title

**Deconvolving Astronomical Images: Classical Deconvolution vs. Deep Learning for Galaxy Image Restoration**

## 2. Team Information

- **Team Name:** [FILL]
- **Team Members:** Yosef Pilip, Seth [FILL last name], [FILL Zermatox's name]

## 3. Abstract

Images of galaxies taken from the ground are blurred by the atmosphere and the telescope
optics, and corrupted by photon (shot) noise and sensor read noise. This hides the fine
structure astronomers use to study galaxy shape and evolution. Recovering a sharp image
from a blurred, noisy one is called deconvolution. It is a classic ill-posed inverse
problem: undoing the blur also amplifies the noise. We study it on Galaxy10 DECaLS
galaxy images. We synthetically degrade them with a known point spread function (PSF) and
realistic Poisson + Gaussian noise, which gives exact sharp/degraded pairs for training
and evaluation. We compare two classical baselines, Wiener filtering and Richardson–Lucy
deconvolution, with a U-Net trained to map degraded images directly to sharp ones. Our
comparison is deliberately tilted against the U-Net: the classical methods are given the
true PSF, while the U-Net sees only the degraded image. Beyond a standard PSNR/SSIM
comparison, we test robustness as blur and noise increase. We test generalization to
conditions never seen in training: a heavier-tailed Moffat PSF that is closer to real
telescopes, wider blur and stronger noise. We also test what happens when the classical
methods are given the wrong PSF. An ablation study isolates which U-Net design choices
matter (skip connections, residual learning, loss function, augmentation, training-set
size). The project is a small, controlled version of commercial astrophotography tools
such as BlurXTerminator, and it asks when a learned model is worth it over a principled
classical method, and how each one fails.

## 4. Problem Definition

- **Input:** a blurred, noisy 128×128 RGB galaxy image (values in [0, 1])
- **Output:** a restored 128×128 RGB image that estimates the sharp image
- **Task type:** **low-level vision** (image restoration / deconvolution + denoising).
  A supervised image-to-image problem with paired training data.

## 5. Dataset to Use

- **Dataset name:** Galaxy10 DECaLS
- **Source:** https://zenodo.org/records/10845026 (images from the DESI Legacy Imaging Surveys, labels from Galaxy Zoo DECaLS)
- **Size:** 17,736 RGB images, 256×256. We currently use 100 (70 train / 15 val / 15 test)
  and plan to scale to ~2,000 (1,400 / 300 / 300).
- **Modality:** Image
- **Preprocessing plan:**
  1. Center-crop to 128×128 and scale pixels to [0, 1].
  2. Synthetic degradation: Gaussian PSF blur (σ ∈ {0.8, 1.2, 1.8} px), then Poisson noise
     (photon counting, exposure scale 80), then Gaussian read noise (σ = 0.015).
     The PSF and noise settings for every image are saved in `manifest.json`.
  3. Split by source galaxy with a fixed seed, so no galaxy appears in two splits.
  4. Training-time augmentation: random flips and 90° rotations (galaxies have no preferred orientation).
  5. Extra test sets: a blur × noise grid (`test_levels`), and an out-of-distribution set
     with a Moffat PSF, σ = 3.0 and 2× noise (`test_ood`).
- **Own dataset?** No new collection. The degradations are synthetic and fully
  reproducible from a seed. Ethics: public scientific data, no people or personal information.

## 6. Models to Use

| Model | Type | Why it's appropriate |
|---|---|---|
| Identity (degraded input) | Reference floor | Shows how much each method actually improves the image |
| **Wiener filter** | Classical baseline | The optimal *linear* deconvolution for a known PSF and noise level; one hyperparameter (K) trades sharpness against noise |
| **Richardson–Lucy** | Classical baseline | The standard iterative deconvolution in astronomy; derived for Poisson noise, which is the main noise in photon counting; iteration count is the hyperparameter |
| **U-Net** (~2M params, 4 levels, residual output) | Deep model | An encoder-decoder with skip connections, so it combines global context with pixel-precise detail. Residual learning (predict the correction, not the image) is standard for restoration (DnCNN). Learns noise suppression and deblurring together, without being told the PSF |

- **Pretrained backbone?** No. Restoration needs pixel-level detail, and ImageNet features
  don't match astronomical images (mostly dark sky, high dynamic range). A small U-Net
  trains from scratch in minutes to hours.
- **Fine-tuning strategy:** N/A (trained from scratch). We tune learning rate and width
  on the validation set and keep the checkpoint with the best validation loss.

## 7. Target Customers / Users

- **Amateur astrophotographers:** the largest direct market. Tools like BlurXTerminator
  (a paid PixInsight plugin) show people pay for AI deconvolution. They image from
  backyards under blurry skies and can't buy better seeing.
- **Researchers and sky surveys:** ground-based surveys (DESI Legacy Surveys, Rubin/LSST)
  image billions of galaxies at seeing-limited resolution. Sharper images help galaxy
  morphology classification and shape measurement.
- **Education and outreach:** clearer public images from small telescopes.

**Real-world impact:** recovering detail from data that already exists, which is cheaper
than more telescope time or space telescopes. **Market need:** commercial tools already
exist, which shows demand, but they're closed-source. An open, measured comparison helps
users trust what the network adds. **Deployment:** a post-processing step (plugin or batch
script) applied to stacked images, with the PSF either measured from stars in the frame
(classical) or not needed at all (U-Net).

A key risk we measure: a network can *invent* detail. In science that is worse than
leaving the image blurry. Our failure-case and out-of-distribution analysis targets this directly.

## 8. Technical Plan

**Pipeline:**
`Galaxy10 .h5 → PNG → crop + degrade + split (manifest with true PSF) → [Wiener | Richardson–Lucy | U-Net] → outputs → PSNR/SSIM per image → tables and figures`.
Training, evaluation and visualization are separate scripts. Tests check each component.

**Training (U-Net):** L1 loss, Adam (lr 1e-3, cosine decay), batch 16, ~100 epochs,
flip/rot90 augmentation, keep the best-validation checkpoint, log train/val loss every epoch.

**Classical tuning:** sweep Wiener K (10⁻⁴ to 1) and Richardson–Lucy iterations (1 to 100)
on validation, then run once on test.

**Evaluation metrics:** PSNR (dB) and SSIM, reported as mean ± std per method on test.
Also curves of PSNR vs. blur/noise level, PSNR vs. hyperparameter, an ablation table,
and qualitative grids with worst-case examples.

**Hardware:** classical methods and the small-data U-Net run on a laptop CPU. Full-data
U-Net training and ~10 ablation/sensitivity runs use a GPU (Google Colab T4 or [FILL]).
128×128 inputs and a ~2M-parameter model fit easily in GPU memory.

**Timeline:**
| Week | Work |
|---|---|
| Week of Nov 9 | Topic chosen; dataset found; data pipeline built (100 pairs) |
| Week of Nov 16 (now) | Repo and shared evaluation framework; Wiener baseline; U-Net first training run; check-in |
| Week of Nov 23 | Final dataset + extra test sets; Richardson–Lucy; classical sweeps; full U-Net training + sensitivity |
| Week of Nov 30 | Ablations, out-of-distribution + wrong-PSF tests, failure analysis; results freeze |
| Final week | Report writing (≤8 pages), figures, reproducibility check, submission [FILL due date] |

## 9. Progress So Far

- **Dataset downloaded?** Yes, Galaxy10 DECaLS (`Galaxy10_DECals.h5`).
- **Preprocessing done?** Yes, for a 100-image version: 70/15/15 split, degraded with
  Gaussian blur + Poisson + Gaussian noise, with the true PSF for every image recorded
  in the manifest.
- **Baseline implemented?** Evaluation framework done (PSNR/SSIM, per-image CSVs, results
  table, comparison grids). Identity baseline scored. Wiener: [FILL done / in progress].
  U-Net: [FILL status].
- **Initial results:**

  | Method | Split | PSNR (dB) | SSIM |
  |---|---|---|---|
  | Identity (no restoration) | test | [FILL] | [FILL] |
  | Wiener (K = [FILL]) | test | [FILL] | [FILL] |
  | U-Net (first run) | test | [FILL] | [FILL] |

- **Screenshots / curves / example outputs:** [FILL insert `results/figures/grid_test.png`
  and `results/figures/loss_unet_base.png`]
- **Failure cases so far:** [FILL, e.g. Wiener ringing around bright cores, noise
  amplification when K is too small, U-Net oversmoothing faint structure]

## 10. Challenges Encountered

| Challenge | What happened / risk | Plan |
|---|---|---|
| **Missing PSF information** | The first data version didn't save which blur each image got, but classical deconvolution needs the PSF. | Fixed: the pipeline now records it. A backfill script replays the seeded random draws, recovers it for the existing data and verifies every image byte for byte. |
| **Small dataset → overfitting** | 70 training images is too few for a U-Net; 15 test images give noisy averages. | Scale to ~2,000 images; flip/rot90 augmentation; early stopping on validation; a training-set-size ablation that measures the effect directly. |
| **Imperfect ground truth** | DECaLS images are ground-based, so the "sharp" target is already blurred by the atmosphere. | Define the task relative to the DECaLS image and state it as a limitation. The comparison between methods is still fair because all methods share the same target. |
| **Synthetic vs. real degradation (domain shift)** | A model trained on Gaussian blur may fail on real telescope PSFs. | Out-of-distribution test set (Moffat PSF, wider blur, more noise) to measure this explicitly. |
| **Noise amplification (classical instability)** | Wiener with small K and Richardson–Lucy with too many iterations amplify noise. | Tune on validation; report PSNR vs. K and vs. iteration count. |
| **Compute** | No local GPU for every team member. | Small U-Net (~2M params, 128×128 inputs); Colab for the full runs. |
| **Team coordination** | Three people working in parallel on dependent pieces. | A shared file contract (`results/<method>/<split>/`), one scoring script, a test per component, PR reviews. |
