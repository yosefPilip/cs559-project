# Report

**IEEE conference format** (`IEEEtran`, 12pt, two columns, single spacing), max 8 pages. Currently 7 pages including references, so about 1.5 pages are left for the U-Net and failure-case material.
The course's required sections, in order: Title, Abstract (100–300 words), Introduction, Task Description, Major Challenges and Solutions, Experiments (dataset description, evaluation metrics, major results and analysis), Conclusion.

**Each section is its own file, and each file has one owner.** Edit only your own files, so nobody overwrites anyone.
The orange `[Name]` boxes (`\teammate{...}`) and orange `??` (`\tbd`) mark what is still missing. Delete every box and `??` before submitting.

| Section | File in `sections/` | Owner | Status |
|---|---|---|---|
| Abstract | `abstract.tex` | Yosef | written; U-Net numbers are `??` |
| I. Introduction + related work | `introduction.tex`, `related_work.tex` | Yosef | done |
| II. Task Description | `task.tex` | Yosef | done |
| III. Methods: classical | `method_classical.tex` | Yosef | done |
| III. Methods: U-Net | `method_unet.tex` | Seth | draft from the code; check it against the final run |
| IV. Major Challenges and Solutions | `challenges.tex` | Yosef | done; Seth and Justin each add one challenge (boxes) |
| V-A. Dataset description | `exp_dataset.tex` | Justin | draft from the code; edit it, then delete the box |
| V-B. Evaluation metrics | `exp_setup.tex` | Justin | draft; Seth adds the hardware and training time |
| V-C. Main comparison + error budget | `exp_main.tex` | Yosef | classical done; U-Net row is `??` |
| V-C. Classical sensitivity | `exp_classical.tex` | Yosef | done |
| V-C. U-Net training, sensitivity, ablation | `exp_unet.tex` | Seth | to write |
| V-D. Success and failure cases | `exp_failures.tex` | Justin | to write; the grid is in place |
| VI. Conclusion | `conclusion.tex` | Yosef | done; U-Net sentences pending |

## Build

```
cd report
latexmk -pdf main.tex        # or: pdflatex main; bibtex main; pdflatex main; pdflatex main
```
No LaTeX installed? Zip this `report/` folder and upload it to Overleaf (New Project → Upload Project).

- Figures: generate them into `results/figures/`, copy the PNG into `report/figures/`, then use `\includegraphics{name}`.
- Citations go in `references.bib`.
- Table numbers come from `results/metrics_summary.csv` and `results/sweeps/error_budget.csv`.
  Running `python -m src.eval.error_budget` fills the U-Net column once `results/metrics/unet__*.csv` exist.
