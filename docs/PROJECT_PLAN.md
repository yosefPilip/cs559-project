# Project Plan: Deconvolving Astronomical Images

**Goal:** take sharp galaxy images, blur them and add noise, then try to recover the sharp
image. Compare classical methods (**Wiener**, **Richardson–Lucy**) against a learned
**U-Net**, and show where each works and where it fails.

## The questions our results answer

1. **Accuracy:** which method gets the highest PSNR/SSIM on the test set?
2. **Robustness:** how does each method hold up as blur and noise get stronger?
3. **Failure cases:** what breaks on blur the U-Net never trained on, or when the classical methods get the wrong blur kernel?
4. **Ablation:** which parts of the U-Net actually matter?

## What the project guide asks for → how we cover it

| Guide asks for | We do |
|---|---|
| Classical baseline + deep model | Wiener + Richardson–Lucy vs. U-Net |
| Train / val / test split | 70 / 15 / 15, split by galaxy |
| Loss curves | U-Net train/val loss per epoch |
| Performance vs. hyperparameters | PSNR vs. Wiener K, RL iterations, U-Net learning rate/width |
| Comparison table | PSNR/SSIM for every method at its best settings |
| Example images | Grid: blurry input / each method / sharp target |
| Ablation table | U-Net with parts removed (skip connections, residual, augmentation, less data) |
| Failure cases + why | Worst images per method, unseen blur, wrong blur kernel |
| Clean code + README | This repo |
| ≤8-page LaTeX report, ≥5 citations | `report/` |

## Goals per person

### Yosef: Classical methods
- [ ] Wiener deconvolution: `src/classical/wiener.py`
- [ ] Richardson–Lucy deconvolution: `src/classical/richardson_lucy.py`
- [ ] Parameter sweeps (Wiener K, RL iterations, wrong-PSF test): `src/classical/sweep_classical.py`
- [ ] Report: abstract, intro, classical method, results table, conclusion

### Seth: U-Net (lead)
- [ ] U-Net model: `src/deep/unet.py`
- [ ] Training script that logs the loss curve: `src/deep/train.py`
- [ ] Learning-rate and width runs, and the ablation table
- [ ] Report: U-Net method, training curves, ablation

### Zermatox: Data + U-Net support
- [ ] U-Net data loader with flips/rotations: `src/deep/dataset.py`
- [ ] Save U-Net outputs for scoring: `src/deep/predict.py`
- [ ] Bigger dataset + extra test sets (stronger blur/noise, unseen blur type): `src/data/`
- [ ] Failure-case figures: `src/eval/make_figures.py`
- [ ] Report: dataset, metrics, failure analysis

Each file has step-by-step TODOs inside. Each goal has a test in `tests/` that
passes when it's done.

## References to start from (double-check before citing)

1. Wiener, *Extrapolation, Interpolation, and Smoothing of Stationary Time Series*, 1949.
2. Richardson, "Bayesian-based iterative method of image restoration," JOSA, 1972.
3. Lucy, "An iterative technique for the rectification of observed distributions," AJ, 1974.
4. Starck, Pantin, Murtagh, "Deconvolution in astronomy: a review," PASP, 2002.
5. Ronneberger et al., "U-Net," MICCAI, 2015.
6. Zhang et al., "Beyond a Gaussian denoiser" (DnCNN), IEEE TIP, 2017.
7. Schawinski et al., "Generative adversarial networks recover features in astrophysical images of galaxies beyond the deconvolution limit," MNRAS Letters, 2017.
8. Sureau, Lechat, Starck, "Deep learning for a space-variant deconvolution in galaxy surveys," A&A, 2020.
9. Walmsley et al., "Galaxy Zoo DECaLS," MNRAS, 2022.
10. Wang et al., "Image quality assessment: From error visibility to structural similarity" (SSIM), IEEE TIP, 2004.
