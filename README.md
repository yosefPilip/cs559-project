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

**Data and trained model:** the processed dataset zip and the final U-Net checkpoint
(`final_2000.pt`) are in the team's
[Google Drive folder](https://drive.google.com/drive/folders/1cOZ9KdVOMb_UJ7nAB3vzex2iU1W8yTZN?usp=sharing).

**Data:** unzip the shared `cs559-processed-1000-with-tests.zip` into the repo root so that
`data/processed/manifest.json` exists (1,000 galaxies: train 700 / val 150 / test 150, plus
`test_levels` 300 and `test_ood` 150). To rebuild it from the raw Galaxy10 DECaLS file
([Zenodo](https://zenodo.org/records/10845026), `Galaxy10_DECals.h5`, 2.7 GB):

```bash
python -m src.data.convert_galaxy10 --h5 Galaxy10_DECals.h5 --count 1000 --seed 559
python -m src.data.prepare_data --max-images 1000 --seed 559
python -m src.data.make_extra_tests --seed 559
```

More detail in [docs/DATA.md](docs/DATA.md).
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

## Reproduce every number in the report

Run from the repo root after the data step above. The classical part takes about 3 minutes on a laptop CPU.

```bash
# 1. Floor: score the degraded input itself
for s in val test test_levels test_ood; do python -m src.eval.evaluate --method identity --split $s; done

# 2. Classical: tune on val, then run once on every test set
python -m src.classical.sweep_classical wiener-k
python -m src.classical.sweep_classical rl-iterations --max-iter 100
python -m src.classical.sweep_classical psf-mismatch          # uses the best K / iterations found above
for s in test test_levels test_ood; do
  python -m src.classical.run_classical --method wiener --k 0.1 --split $s
  python -m src.classical.run_classical --method rl --iterations 1 --split $s
  python -m src.eval.evaluate --method wiener --split $s
  python -m src.eval.evaluate --method rl --split $s
done

# 3. U-Net: train, predict, score
python -m src.deep.train --run-name unet_final            # see src/deep/train.py --help for the settings
for s in test test_levels test_ood; do
  python -m src.deep.predict --checkpoint checkpoints/unet_final.pt --split $s --name unet
  python -m src.eval.evaluate --method unet --split $s
done

# 4. Tables and figures (report/figures/ holds copies of results/figures/)
python -m src.eval.make_figures table                     # Table 1   <- results/metrics_summary.csv
python -m src.eval.error_budget                           # Table 2   <- results/sweeps/error_budget.csv
python -m src.classical.plot_classical                    # Figure 1  (classical sensitivity)
python -m src.eval.make_figures grid --split test -n 4 --methods wiener rl unet
python -m src.eval.make_figures loss --log results/logs/unet_final.csv
```

Build the PDF: `cd report && latexmk -pdf main.tex` (see [report/README.md](report/README.md)).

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

## Rules so nothing gets overwritten or broken

1. **Never push to `main`.** Make a branch (`git checkout -b your-name/thing`), push it and
   open a pull request.
2. **Only edit your own files** (the table above, or `OWNER:` at the top of each file).
   The shared files in `src/common/`, `src/data/psf.py` and `src/eval/metrics.py` are used
   by everyone, so ask before changing them.
3. **Run `python -m pytest` before opening a PR.** Nothing should *fail* (*skipped* is fine).
   GitHub runs the same tests on every PR automatically.
4. **Don't commit data, model checkpoints or output images.** `.gitignore` already blocks
   them. Results CSVs and report figures are fine to commit.
5. **Pull before you start:** `git checkout main && git pull`, then
   `git checkout your-branch && git merge main`.
