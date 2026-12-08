# Statement of Contributions

Team Astronomical Deconvolution, CS 559 Visual Perception and Learning.

## Yosef Pilip: project lead, classical methods, report
- Chose the project direction, split the work, and coordinated the team.
- Set up the repository: shared file layout, common data and evaluation code
  (`src/common/io.py`, `src/eval/evaluate.py`, `src/eval/metrics.py`, `src/data/psf.py`),
  automated tests, and continuous integration.
- Implemented the classical methods from scratch: Wiener filter (`src/classical/wiener.py`)
  and Richardson–Lucy (`src/classical/richardson_lucy.py`).
- Ran the classical experiments: Wiener K, RL iteration and PSF-mismatch sweeps; results on
  all test sets.
- Designed the error-budget analysis (`src/eval/error_budget.py`) showing the task is
  noise-limited.
- Wrote the check-in. Assembled the report and wrote the abstract, introduction, task
  description, classical method, challenges, main results and conclusion.
- Prepared the presentation.

## Seth Blanchard: U-Net lead
- Designed and implemented the configurable U-Net (`src/deep/unet.py`): depth, width, skip connections and residual output.
- Wrote the training pipeline (`src/deep/train.py`) with loss logging, checkpointing, ablation flags, and controllable hyperparameters.
- Ran the sensitivity study and trained the final model.
- Ran the ablation study.
- Wrote the U-Net method, training, sensitivity and ablation sections of the report.

## Justin Ogden: data and U-Net support
- Built the data pipeline: Galaxy10 DECaLS conversion (`src/data/convert_galaxy10.py`),
  degradation with Gaussian PSF and Poisson + Gaussian noise (`src/data/prepare_data.py`),
  and the 700/150/150 train/val/test split.
- Scaled the dataset to 1,000 images and created the stress-test sets: stronger blur and
  noise, and the unseen Moffat PSF (`src/data/make_extra_tests.py`).
- Implemented the U-Net data loader with augmentation (`src/deep/dataset.py`) and the
  prediction script (`src/deep/predict.py`).
- Produced the success/failure-case analysis on the stress-test sets.
- Shared the processed dataset (Google Drive link in the README).
- Wrote the dataset, metrics, data-challenge and failure-case sections of the report.
