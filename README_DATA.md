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
pip install -r requirements-data.txt
pip install h5py
```

Convert a small sample from the downloaded HDF5 file:

```bash
python src/convert_galaxy10.py --h5 Galaxy10_DECals.h5 \
  --output-dir data/raw --count 100 --seed 559
```

Create the paired dataset:

```bash
python src/prepare_data.py --input-dir data/raw \
  --output-dir data/processed --patch-size 128 --max-images 100 --seed 559
```

The output uses a 70/15/15 train/validation/test split by source image. The
degraded image uses Gaussian blur plus Poisson and Gaussian noise. This is a
controlled synthetic experiment, not a claim that the degradation exactly
models every telescope.
