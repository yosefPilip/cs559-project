# Deconvolving Astronomical Images: Classical vs. Deep Learning

CS 559 (Visual Perception and Learning) final project.

We take sharp galaxy images, blur them and add telescope-style noise, then try to recover
the sharp image. We compare classical deconvolution (**Wiener**, **Richardson–Lucy**) with
a learned **U-Net**, and measure where each works, where it breaks and why.

**Full plan, research questions and task split:** [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md)
· **Data details:** [docs/DATA.md](docs/DATA.md) · **Check-in draft:** [docs/CHECKIN.md](docs/CHECKIN.md)

## The pipeline (the big picture)

```
 1. DATA                 2. METHODS                    3. SCORE              4. FIGURES          5. REPORT
 src/data/               src/classical/  (Yosef)       src/eval/evaluate.py  src/eval/           report/
 blurry + sharp pairs -> src/deep/       (Seth + Z) -> PSNR / SSIM per    -> make_figures.py  -> 8 pages
 data/processed/         each saves images to          image, one CSV per    tables, grids,
                         results/<method>/<split>/     method                curves
```

**The one rule:** every method reads `data/processed/` and writes
`results/<method>/<split>/NNNNN.png` (same filenames as the data). Follow it and your
method shows up in the scoring, the results table and the comparison figures automatically.

## Team and ownership

| Who | Owns | Main files |
|---|---|---|
| Yosef ([@yosefPilip](https://github.com/yosefPilip)) | Lead. Classical baselines, check-in, report assembly | `src/classical/` |
| Seth | U-Net model, training, loss curves, ablations | `src/deep/unet.py`, `src/deep/train.py` |
| Zermatox | Data, U-Net data loader + prediction, failure figures | `src/data/`, `src/deep/dataset.py`, `src/deep/predict.py`, `src/eval/make_figures.py` |

Every file you own starts with `OWNER:` and has `TODO` steps inside.

## Setup

```bash
git clone git@github.com:yosefPilip/cs559-project.git
cd cs559-project
python -m pip install -r requirements.txt
python -m pytest            # shared code passes; unfinished parts show as "skipped"
```

**Data:** unzip the shared `cs559-processed-100.zip` so that `data/processed/manifest.json`
exists. Then, once, add the blur parameters the first data version didn't save (this checks
every image byte for byte):

```bash
python -m src.data.backfill_manifest --data-dir data/processed
```

To regenerate from the raw Galaxy10 file instead, see [docs/DATA.md](docs/DATA.md).
No data yet? `python -m src.data.prepare_data --demo --output-dir data/processed_demo`
makes a synthetic star-field set for testing, and every script accepts `--data-dir`.

## Common commands

All commands run from the repo root with `python -m ...`.

```bash
# Score the "do nothing" baseline (the floor every method must beat)
python -m src.eval.evaluate --method identity --split test

# Classical (Yosef)
python -m src.classical.run_classical --method wiener --k 0.01 --split val
python -m src.classical.sweep_classical wiener-k
python -m src.eval.evaluate --method wiener --split val

# Deep (Seth / Zermatox)
python -m src.deep.train --run-name unet_base --epochs 100
python -m src.deep.predict --checkpoint checkpoints/unet_base.pt --split test --name unet
python -m src.eval.evaluate --method unet --split test

# Figures and tables -> results/figures/
python -m src.eval.make_figures table
python -m src.eval.make_figures grid --split test
python -m src.eval.make_figures loss --log results/logs/unet_base.csv
python -m src.eval.make_figures sweep --csv results/sweeps/wiener_k.csv --x k --logx
```

## Repo layout

```
src/data/       convert_galaxy10.py, prepare_data.py, psf.py (blur kernels), backfill_manifest.py
src/common/     io.py (load/save images, manifest, results paths: the shared contract)
src/classical/  wiener.py, richardson_lucy.py, run_classical.py, sweep_classical.py
src/deep/       unet.py, dataset.py, train.py, predict.py, checkpoint.py
src/eval/       metrics.py (PSNR/SSIM), evaluate.py, make_figures.py
tests/          one "done-when" test per piece; skipped until that piece exists
results/        metrics/ logs/ sweeps/ figures/ are committed; method output images are not
report/         LaTeX report
docs/           plan, data notes, check-in draft
```

Training, evaluation and visualization are separate scripts, as the project guide requires.

## Workflow

1. `git pull` on `main`, then branch: `git checkout -b your-name/what-youre-doing`
2. Work on your own files. Run `python -m pytest` before pushing; your test should go
   from *skipped* to *passed*.
3. Commit the small results (CSVs in `results/metrics|logs|sweeps`, PNGs in `results/figures`).
   Never commit data, images in `results/<method>/` or checkpoints.
4. Push, open a PR and tag one teammate to review. Merge after one approval.
5. Post a 3-line update in Discord every 2 days: **done / doing next / blocked on**.
