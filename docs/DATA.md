# Data Pipeline

This pipeline prepares paired examples for astronomical image restoration.
Each example has a relatively sharp source image in `sharp/` and a matching
blurred/noisy input in `degraded/`.

## Dataset

The first dataset is Galaxy10 DECaLS, a public collection of 17,736 256x256
RGB galaxy images. Download the HDF5 file from the official Zenodo record:

https://zenodo.org/records/10845026

Do not commit the large HDF5 file or generated images. Keep them in the local
paths ignored by `.gitignore`.

## Setup

```bash
python -m pip install -r requirements.txt
```

Convert a small sample from the downloaded HDF5 file:

```bash
python -m src.data.convert_galaxy10 --h5 Galaxy10_DECals.h5 \
  --output-dir data/raw --count 100 --seed 559
```

Create the paired dataset:

```bash
python -m src.data.prepare_data --input-dir data/raw \
  --output-dir data/processed --patch-size 128 --max-images 100 --seed 559
```

The output uses a 70/15/15 train/validation/test split by source image. The
degraded image uses Gaussian blur plus Poisson and Gaussian noise. This is a
controlled synthetic experiment, not a claim that the degradation exactly
models every telescope.

## What `manifest.json` records

Every image entry stores what was done to it, so the classical methods can use the true PSF:

```json
{"source": "data/raw/galaxy10_00012.png", "file": "00003.png",
 "psf_type": "gaussian", "psf_sigma": 1.2, "exposure": 80.0, "read_noise": 0.015}
```

The first shared zip (`cs559-processed-100.zip`) predates these fields. Add them with
`python -m src.data.backfill_manifest --data-dir data/processed`. It replays the seeded
random draws and verifies every degraded image byte for byte, so it can't silently get one wrong.
Regenerating with the same seed and the same raw images also gives identical images.

The blur kernels live in `src/data/psf.py`. `gaussian_psf(sigma)` is exactly the kernel
`scipy.ndimage.gaussian_filter` uses (tested), so deconvolution uses the same blur that
made the data.

## Still to do (Zermatox)

- [ ] Agree on the final size with the team (proposal: 2,000 sources → 1,400 / 300 / 300) and share the new zip.
- [ ] `test_levels` split: same sharp test images with blur sigma in {0.8, 1.2, 1.8, 2.5} × noise {low, mid, high}.
- [ ] `test_ood` split: Moffat PSF (`make_psf("moffat", sigma, beta=2.5)`), sigma 3.0, and 2× noise. The U-Net never sees these in training.
- [ ] Both new splits go into `manifest.json` with the same per-image fields, so every script works on them unchanged.
