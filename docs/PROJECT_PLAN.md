# CS559 Project Plan: Deconvolving Astronomical Images

**One line:** Recover sharp galaxy images from blurred, noisy observations. Compare classical
deconvolution (Wiener, Richardson–Lucy) with a learned U-Net, and measure where each one
works, where it breaks and why.

**How it fits the project guide:** low-level vision / image restoration. **Supervised**
(paired degraded → sharp images), the output is a **restored image**, and the metrics are
**PSNR and SSIM**. This is the guide's "classical vs. deep denoising" topic applied to
astronomy (a small-scale take on BlurXTerminator).

---

## 1. Research questions

The guide calls comparing methods "the most important part of the project." Every
experiment, figure and report section answers one of these:

| # | Question | Gives us (rubric item) |
|---|---|---|
| RQ1 | **Accuracy.** On held-out test images, how do Wiener, Richardson–Lucy and the U-Net compare? Classical methods get the *true* PSF (their best case); the U-Net sees only the degraded image. | Quantitative comparison table |
| RQ2 | **Robustness.** How does each method's PSNR change as blur and noise get stronger? | Sensitivity curves |
| RQ3 | **Generalization.** What happens on test conditions never seen in training (Moffat PSF, wider blur, more noise), or when classical methods get the *wrong* PSF? | Failure-case analysis |
| RQ4 | **Ablation.** Which U-Net design choices actually help? | Ablation table |

---

## 2. Rubric coverage

| Guide requirement | How we meet it | Owner |
|---|---|---|
| Pre-processing / normalization | [0,1] scaling, 128px center crop, flip/rot90 augmentation | Zermatox |
| ≥1 classical baseline | Wiener + Richardson–Lucy, implemented ourselves | Yosef |
| ≥1 deep model | Small U-Net in PyTorch, implemented ourselves | Seth (+ Zermatox) |
| Train/val/test split | Split by source galaxy, fixed seed, tune on val only | Zermatox |
| Loss curves (deep) | Train/val loss per epoch → `results/logs/` | Seth |
| Performance vs. hyperparameter (classical) | PSNR vs. Wiener K, PSNR vs. RL iteration | Yosef |
| Hyperparameter sensitivity | Above, plus U-Net learning rate and width | Yosef / Seth |
| Comparison table at best settings | `results/metrics_summary.csv` → `make_figures table` | Yosef (assembles) |
| Qualitative visuals | `make_figures grid` (input / methods / target) | Zermatox |
| Ablation table | Section 5, Seth | Seth |
| Failure cases + hypotheses | Worst-N gallery, `test_ood`, wrong-PSF runs | Zermatox + all |
| Self-contained code, README, separate train/eval/vis scripts | Done: repo layout + README; clean-clone test before submitting | All |
| Report ≤8 pp, LaTeX, abstract 150–300 words, ≥5 citations | Section 7 | All |
| Future work | Real telescope PSFs, blind deconvolution, space-variant PSF | Yosef |

---

## 3. What's already done

- **Data v1** (Zermatox): Galaxy10 DECaLS → 100 sharp/degraded pairs, 70/15/15 split, seeded.
- **Repo setup + shared infrastructure** (Yosef):
  - folder layout
  - blur kernels in `src/data/psf.py`
  - the data pipeline now records each image's true PSF
  - `backfill_manifest.py` adds the PSF to the existing zip (no regeneration needed)
  - shared I/O helpers, PSNR/SSIM, `evaluate.py`, and `make_figures.py` (table, grid, loss and sweep plots)
  - checkpoint format; stub files with TODOs for every remaining piece
  - one "done-when" test per piece

**Report caveat:** the DECaLS "sharp" images come from a ground-based telescope and are
already blurred by the atmosphere. We restore toward the *DECaLS image*, not the true sky,
and the degradation is synthetic. We say this in the limitations.

---

## 4. Shared contract (why nobody waits on anyone)

```
data/processed/manifest.json                 per image: file, source, psf_type, psf_sigma, exposure, read_noise
data/processed/<split>/{sharp,degraded}/NNNNN.png
results/<method>/<split>/NNNNN.png           each method's outputs (not committed)
results/metrics/<method>__<split>.csv        per-image PSNR/SSIM, from evaluate.py (committed)
results/metrics_summary.csv                  mean ± std per method and split (committed)
results/logs/<run>.csv                       epoch, train_loss, val_loss, val_psnr (committed)
results/sweeps/<name>.csv                    <param>, psnr, ssim (committed)
checkpoints/<run>.pt                         U-Net weights + constructor args (not committed)
```

- Every in-memory image is float32 `H x W x 3` in [0, 1].
- Load data only through `src/common/io.py`, score only through `src/eval/metrics.py`.
- `identity` (the degraded input itself) is always in the table: the floor to beat.
- Each piece has a test in `tests/`. It's *skipped* until the piece exists and should
  *pass* when you're done. Run `python -m pytest`.

**Ways to work without waiting:**
- Seth can build and test the U-Net on random tensors before any data loader exists.
- Zermatox's data loader and Yosef's Wiener only need the 100-image zip.
- Anyone without the data can use `--demo` data.

---

## 5. Who does what

Rough remaining hours in brackets. Zermatox has also already put ~8–10 h into the data pipeline.

### Seth: U-Net lead (~14 h)
| Task | File | Check-in? |
|---|---|---|
| Build the U-Net with `skip_connections` / `residual` / `base_width` / `depth` flags | `src/deep/unet.py` | ✅ |
| Training loop: Adam + cosine LR, L1/L2 loss, per-epoch CSV log, save the best checkpoint | `src/deep/train.py` | ✅ (first loss curve) |
| Sensitivity runs: lr ∈ {3e-4, 1e-3, 3e-3}, width ∈ {16, 32, 64} | runs | |
| Ablation table: no skip / no residual / L2 loss / no augmentation / train size 100·500·1400 | runs + CSV | |
| Report: Deep Method, Training curves, Ablation, deep-learning related work (U-Net, DnCNN) | report | |

### Zermatox: Data + U-Net support (~12 h)
| Task | File | Check-in? |
|---|---|---|
| Training data loader with flip/rot90 augmentation and `limit` for the data-size ablation | `src/deep/dataset.py` | ✅ |
| Prediction script: checkpoint → `results/<name>/<split>/` | `src/deep/predict.py` | |
| Final dataset size (proposal: 2,000 → 1,400/300/300) + `test_levels` + `test_ood` splits | `src/data/` | data size decided |
| Failure gallery (worst-N per method) + per-blur-level curves | `src/eval/make_figures.py` | |
| Report: Dataset & degradation model, Metrics, Failure analysis, astronomy related work (Galaxy10, GalaxyGAN, Sureau et al.) | report | |

### Yosef: Classical + lead (~10 h + coordination)
| Task | File | Check-in? |
|---|---|---|
| Wiener deconvolution | `src/classical/wiener.py` | ✅ (first numbers) |
| Richardson–Lucy deconvolution | `src/classical/richardson_lucy.py` | if time |
| Sweeps: Wiener K, RL iterations, PSF mismatch (on val) | `src/classical/sweep_classical.py` | |
| Check-in write-up, GitHub issues, PR reviews, check-ins every 2 days | `docs/CHECKIN.md` | ✅ |
| Report: Abstract, Intro, Classical Method, Results table, Conclusion & Future Work, classical related work; final edit + page limit | report | |

---

## 6. Timeline

Final due date: **____** (fill in). Results freeze 2 days before it.

| When | Milestone |
|---|---|
| **This week (check-in)** | Repo merged. Everyone backfills the manifest. First numbers: identity + Wiener on val/test. U-Net trains on the 100-image set (first loss curve). Example output grid. Data size decided. Check-in submitted. |
| Next week, first half | Final dataset + `test_levels`/`test_ood`. Classical sweeps. U-Net on the full data, plus sensitivity runs. |
| Next week, second half | Ablations, OOD and wrong-PSF runs. **Results freeze. No new experiments after this.** |
| Final days | Figures and tables, each person writes their sections, assemble to ≤8 pages, proofread, clean-clone test (fresh folder → README → same numbers). Submit. |

---

## 7. Starter references (check each before citing)

1. N. Wiener, *Extrapolation, Interpolation, and Smoothing of Stationary Time Series*, 1949.
2. W. H. Richardson, "Bayesian-based iterative method of image restoration," JOSA, 1972.
3. L. B. Lucy, "An iterative technique for the rectification of observed distributions," AJ, 1974.
4. J.-L. Starck, E. Pantin, F. Murtagh, "Deconvolution in astronomy: a review," PASP, 2002.
5. O. Ronneberger et al., "U-Net: Convolutional networks for biomedical image segmentation," MICCAI, 2015.
6. K. Zhang et al., "Beyond a Gaussian denoiser: Residual learning of deep CNN for image denoising" (DnCNN), IEEE TIP, 2017.
7. K. Schawinski et al., "Generative adversarial networks recover features in astrophysical images of galaxies beyond the deconvolution limit," MNRAS Letters, 2017.
8. F. Sureau, A. Lechat, J.-L. Starck, "Deep learning for a space-variant deconvolution in galaxy surveys," A&A, 2020.
9. M. Walmsley et al., "Galaxy Zoo DECaLS," MNRAS, 2022.
10. Z. Wang et al., "Image quality assessment: From error visibility to structural similarity" (SSIM), IEEE TIP, 2004.
11. RC Astro, *BlurXTerminator Technical Manual* (inspiration; web reference).
