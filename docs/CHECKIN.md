# Project Check-in

## 1. Project Title

**Deconvolving Astronomical Images: Classical Deconvolution vs. Deep Learning for Galaxy Image Restoration**

## 2. Team Information

- **Team Name:** Astronomical Deconvolution
- **Team Members:** Yosef Pilip, Seth Blanchard, Justin Ogden

## 3. Abstract

Ground-based images of galaxies are blurred by the atmosphere and the telescope optics,
and grainy from photon (shot) noise and sensor read noise. This hides the fine structure
astronomers use to study galaxy shape and evolution. Recovering the sharp image is called
deconvolution. It is a classic ill-posed inverse problem: undoing the blur also amplifies
the noise. We study it on galaxy images from the Galaxy10 DECaLS dataset, which we degrade
ourselves with a known blur (point spread function, PSF) and realistic Poisson + Gaussian
noise. This gives exact sharp/degraded pairs for training and evaluation. We compare two
classical baselines, Wiener filtering and Richardson–Lucy deconvolution, with a U-Net
trained to map degraded images directly to sharp ones.

The comparison is deliberately tilted against the network: the classical methods are given
the exact PSF of every image, while the U-Net sees only the degraded image. Beyond a
PSNR/SSIM comparison, we test robustness as blur and noise increase, generalization to a
blur shape never seen in training (a Moffat PSF, closer to real telescopes), and what
happens when the classical methods are given the wrong PSF. An ablation study isolates
which U-Net design choices matter. Early experiments already show a non-obvious result:
at realistic noise levels, noise rather than blur is the dominant problem. More
Richardson–Lucy iterations steadily reduce quality, and Wiener does best when it smooths
more than the true blur calls for. In a first end-to-end run, the U-Net, which handles
denoising and deblurring together, beats the best classical method by 2.7 dB PSNR without
knowing the PSF. Our central question is when a learned model is worth it over a
principled classical method, and how each fails, including whether the network invents
detail that was never there.

## 4. Problem Definition

- **Input:** a blurred, noisy 128×128 RGB galaxy image (pixel values in [0, 1])
- **Output:** a restored 128×128 RGB image that estimates the sharp original
- **Task type:** **Low-level vision** (image restoration: deconvolution + denoising). A
  supervised image-to-image problem with paired training data.

## 5. Dataset to Use

- **Dataset name:** Galaxy10 DECaLS
- **Source:** https://zenodo.org/records/10845026 (images from the DESI Legacy Imaging
  Surveys, labels from Galaxy Zoo DECaLS)
- **Size:** 17,736 RGB images, 256×256 pixels. We currently use 100 (70 train / 15
  validation / 15 test) and will scale to ~2,000 (1,400 / 300 / 300).
- **Modality:** Image
- **Preprocessing plan:**
  1. Center-crop to 128×128 and scale pixels to [0, 1].
  2. Synthetic degradation: blur with a Gaussian PSF (σ randomly chosen from 0.8, 1.2 or
     1.8 pixels), then Poisson noise (photon counting), then Gaussian read noise
     (σ = 0.015). The exact PSF and noise settings of every image are saved, so the
     classical methods can use the true PSF.
  3. Split by source galaxy with a fixed random seed, so no galaxy appears in two splits.
  4. Training augmentation: random flips and 90° rotations. Galaxies have no preferred
     orientation, so these are free extra training data.
  5. Extra test sets (planned): a grid of blur × noise levels for robustness curves, and an
     out-of-distribution set with a Moffat PSF, wider blur and stronger noise.
- **Own dataset?** No new data collection. The degradations are synthetic and reproducible
  from a seed. Ethics: public scientific data, no people or personal information.

## 6. Models to Use

| Model | Role | Why it's appropriate |
|---|---|---|
| Identity (the degraded input) | Reference floor | Shows how much each method actually improves the image |
| **Wiener filter** | Classical baseline | The optimal *linear* deconvolution for a known PSF and noise level. Works in the Fourier domain and undoes the blur where the signal is strong, but holds back where it would amplify noise. One hyperparameter, K (the noise-to-signal ratio). |
| **Richardson–Lucy** | Classical baseline | The standard iterative deconvolution in astronomy. Derived for Poisson noise, the main noise in photon counting. Never produces negative brightness and keeps total flux. Hyperparameter: number of iterations. |
| **U-Net** (7.8M parameters, 4 levels) | Deep model | An encoder-decoder with skip connections. The encoder captures global context, the decoder rebuilds full resolution, and the skip connections carry fine detail across. **Residual learning** (it predicts the correction, not the whole image) is standard for restoration (DnCNN). It learns denoising and deblurring together without being told the PSF. Built with flags (skip connections, residual output, width, depth) so the ablation study is a single setting change. |

- **Pretrained backbone?** No. Restoration needs pixel-precise detail, and features
  pretrained on everyday photos (ImageNet) don't match astronomical images, which are mostly
  dark sky with a very high dynamic range. The model is small enough to train from scratch.
- **Fine-tuning strategy:** Not applicable (trained from scratch). We choose the learning
  rate and width on the validation set and keep the checkpoint with the best validation
  loss.

## 7. Target Customers / Users

- **Amateur astrophotographers:** the largest direct market. Commercial tools such as
  BlurXTerminator (a paid PixInsight plugin) show people pay for AI deconvolution. They
  image from backyards under turbulent skies and can't buy better seeing.
- **Researchers and sky surveys:** ground-based surveys (DESI Legacy Surveys, Rubin/LSST)
  image billions of galaxies at seeing-limited resolution. Sharper images help galaxy
  morphology classification and shape measurement.
- **Education and outreach:** clearer images from small telescopes.

**Real-world impact:** more detail from data that already exists, which is far cheaper
than more telescope time or a space telescope.
**Market need:** commercial tools exist (which proves demand) but are closed boxes. An
open, measured comparison helps users trust what a network adds.
**Deployment scenario:** a post-processing step (a plugin or a batch script) applied to
stacked images. The PSF is either measured from stars in the frame (classical) or not
needed at all (U-Net).
**Key risk we measure:** a network can *invent* detail. In science that is worse than
leaving the image blurry, so our failure-case and out-of-distribution tests target it
directly.

## 8. Technical Plan

**Pipeline:** Galaxy10 file → crop + degrade + split (true PSF recorded per image) →
{Wiener, Richardson–Lucy, U-Net} → restored images → PSNR/SSIM per image → tables and
figures. Training, evaluation and visualization are separate scripts. 15 automated tests
check every component.

**Training pipeline (U-Net):** L1 loss; Adam optimizer (learning rate 1e-3, cosine decay);
batch size 16; flip/rotation augmentation; train/validation loss logged every epoch; the
checkpoint with the best validation loss is kept.

**Classical tuning:** sweep Wiener K (10⁻⁴ to 1) and Richardson–Lucy iterations (1 to 100)
on the validation set, then run once on test. Settings are never picked on test.

**Evaluation metrics:**
- **PSNR** (peak signal-to-noise ratio, dB): pixel-level closeness to the sharp target.
- **SSIM** (structural similarity, 0–1): whether structure and texture match.

Both are reported as mean ± standard deviation on the test set. Also reported: PSNR vs.
blur/noise level, PSNR vs. each hyperparameter, an ablation table, and example images
including worst cases.

**Hardware:** classical methods run in about a minute on a laptop CPU. The 100-image U-Net
trains on a laptop CPU in about 4 minutes. Full-data training and the ~10
ablation/sensitivity runs will use a free Google Colab GPU. 128×128 inputs and a
7.8M-parameter model fit easily in GPU memory.

**Timeline:**

| Week | Work |
|---|---|
| Nov 9 | Topic chosen; dataset found; data pipeline built (100 paired images) |
| Nov 16 (this week) | Shared code framework and tests; Wiener and Richardson–Lucy done; U-Net and training done; first end-to-end results; check-in |
| Nov 23 | Real-galaxy runs; scale to ~2,000 images; robustness and out-of-distribution test sets; U-Net learning-rate/width sensitivity |
| Nov 30 | Ablation study; wrong-PSF and out-of-distribution tests; failure-case analysis; results freeze |
| Final week | Write the report (≤8 pages), final figures, reproducibility check, submit |

## 9. Progress So Far

- **Dataset downloaded?** Yes. Galaxy10 DECaLS, converted to images.
- **Preprocessing done?** Yes. 100 paired sharp/degraded images with a 70/15/15 split. We
  also fixed an early bug: the first version didn't save which blur each image received, so
  the true PSF is now recorded for every image.
- **Baseline implemented?** Yes, all of it:
  - Wiener and Richardson–Lucy (written from scratch and checked against scikit-image)
  - a 7.8M-parameter U-Net with training
  - evaluation (PSNR/SSIM)
  - figure generation
  - 15 automated tests, all passing
- **Initial results:** a full end-to-end run on our synthetic star-field set: 100
  procedurally generated images of stars and an elliptical galaxy, with the *same* blur,
  noise and split as the real pipeline. We use it to verify the whole system before the
  real-galaxy runs, which use exactly the same commands. Test set (15 images):

  | Method | PSNR (dB) ↑ | SSIM ↑ |
  |---|---|---|
  | Identity (no restoration) | 28.95 ± 0.49 | 0.619 ± 0.027 |
  | Richardson–Lucy (1 iteration) | 28.47 ± 0.57 | 0.595 ± 0.031 |
  | Wiener (K = 0.1, true PSF) | 29.83 ± 1.97 | 0.704 ± 0.108 |
  | **U-Net (40 epochs, no PSF given)** | **32.57 ± 0.72** | **0.870 ± 0.017** |

  The U-Net beats the best classical method by **+2.7 dB PSNR** and **+0.17 SSIM**,
  even though only the classical methods were given the true PSF. It is also far more
  consistent from image to image (± 0.72 dB vs. ± 1.97 dB for Wiener).

  Classical settings were tuned on the validation set: Wiener K = 0.1, Richardson–Lucy = 1 iteration.

- **Training curve:** Training and validation loss fall together from 0.140 / 0.066 to 0.012 / 0.012 over 40 epochs (best validation checkpoint: epoch 39, 33.1 dB validation PSNR). The two curves stay on top of each other, so there is **no overfitting yet**, and they are still slowly falling, so longer training should help. (Figure 2)
- **Example outputs:** Figure 1 shows the degraded input, Wiener, Richardson–Lucy, U-Net
  and the sharp target side by side.
- **Failure cases so far:**
  1. **Richardson–Lucy amplifies noise.** PSNR is highest after a single iteration (28.8 dB
     on validation) and falls with every further one, down to 20.3 dB after 100 (Figure 3).
     Each iteration sharpens the noise into speckles faster than it sharpens the galaxy.
  2. **Wiener prefers the "wrong" PSF.** Told the blur is 1.5× wider than it really is,
     Wiener scores *higher* (32.7 dB vs. 30.1 dB). A wider assumed blur makes the filter
     smooth more. At our noise level, removing noise matters more than undoing blur, so
     the "correct" PSF is not the best choice.
  3. **Wiener has a narrow sweet spot.** Too small a K amplifies noise, and too large a K
     leaves the image blurry (PSNR 30.1 dB at K = 0.1 but 23.3 dB at K = 1; Figure 4).

  4. **One Wiener setting cannot fit every image.** The single best K helps the heavily
     blurred images (σ = 1.8) but makes lightly blurred ones (σ = 0.8) *worse than doing
     nothing* (e.g. 26.9 dB vs. 28.1 dB for the input; Figure 1, bottom row). This explains
     Wiener's large spread (± 1.97 dB).
  5. **Every method loses the smallest point sources.** Tiny bright cores (e.g. the compact
     core in the green galaxy, Figure 1, top row) are erased by all three methods, and the
     U-Net output is still slightly grainy. For astronomy this is the most important
     failure to fix, because point sources are stars and galactic nuclei.

  Together these show the main difficulty: **at realistic noise levels, deconvolution
  alone cannot win, because noise dominates.** The U-Net, which learns noise
  suppression and deblurring together, is the only method that clearly beats doing nothing.

**Figures** (in `docs/checkin/`):
- Figure 1: `grid_test.png`, example outputs
- Figure 2: `loss_unet_base.png`, U-Net training/validation loss
- Figure 3: `sweep_rl_iterations.png`, Richardson–Lucy PSNR vs. iterations
- Figure 4: `sweep_wiener_k.png`, Wiener PSNR vs. K

## 10. Challenges Encountered

| Challenge | What happened / risk | How we address it |
|---|---|---|
| **Missing PSF information** | The first data version didn't save which blur each image got, but classical deconvolution needs the PSF. | Fixed. The pipeline now records it, and a backfill script recovers it for the existing data by replaying the seeded random draws, verified byte for byte. |
| **Noise dominates (model instability for classical methods)** | Richardson–Lucy degrades after one iteration and Wiener over-smooths to cope (see Progress). | Tune on validation and report the full curves. Add noise-level test sets to show exactly where each method breaks. This also motivates the learned model. |
| **Small dataset → overfitting** | 70 training images is few for a 7.8M-parameter network, and 15 test images give noisy averages. | Scale to ~2,000 images; flip/rotation augmentation; keep the best-validation checkpoint; a training-set-size ablation (100 / 500 / 1,400 images) to measure the effect directly. |
| **Imperfect ground truth** | DECaLS images are ground-based, so the "sharp" target is already slightly blurred by the atmosphere. | Define the task relative to the DECaLS image and state it as a limitation. The comparison stays fair because every method has the same target. |
| **Synthetic vs. real blur (domain shift)** | A model trained on Gaussian blur might fail on real telescope PSFs. | An out-of-distribution test set (Moffat PSF, wider blur, more noise) measures this explicitly. |
| **GPU / compute** | Not every team member has a GPU. | A small model on 128×128 inputs trains on a laptop CPU; full runs on free Colab GPUs. |
| **Team coordination** | Three people building dependent parts at the same time. | A shared file contract (each method writes to its own results folder), one scoring script, a test per component, and pull-request reviews. |
