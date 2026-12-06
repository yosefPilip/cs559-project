# Report

LaTeX report, at most 8 pages excluding references. Currently 6 pages, so about 2 pages are left for the U-Net and failure-case material.

**Each section is its own file, and each file has one owner.** Edit only your own files, so nobody overwrites anyone.
Look for the orange `[Name]` boxes (`\teammate{...}`) and orange `??` (`\tbd`). Both mark what is still missing. Delete every box and `??` before submitting.

| File in `sections/` | Owner | Status |
|---|---|---|
| `abstract.tex`, `introduction.tex`, `related_work.tex` | Yosef | written; U-Net numbers are `??` |
| `method.tex` (problem formulation), `method_classical.tex` | Yosef | done |
| `method_data.tex` | Justin | draft from the code. Edit it, then delete the box |
| `method_unet.tex` | Seth | draft from the code. Check it against the final 2,000-epoch run |
| `exp_setup.tex` | Justin | draft. Seth adds the hardware and training time |
| `exp_main.tex` (comparison table + error budget) | Yosef | classical done; U-Net row is `??` |
| `exp_classical.tex` (classical sensitivity) | Yosef | done |
| `exp_unet.tex` (loss curves, LR/width sensitivity, ablation table) | Seth | to write |
| `exp_failures.tex` (qualitative grid + failure cases) | Justin | to write; the grid is in place |
| `conclusion.tex` (limitations + future work) | Yosef | done; U-Net sentences pending |

## Build

```
cd report
latexmk -pdf main.tex        # or: pdflatex main; bibtex main; pdflatex main; pdflatex main
```
No LaTeX installed? Zip this `report/` folder and upload it to Overleaf (New Project → Upload Project).

- Figures: generate them into `results/figures/`, then copy the PNG into `report/figures/` and use `\includegraphics{name}`.
- Citations go in `references.bib`.
- Numbers in the tables come from `results/metrics_summary.csv` and `results/sweeps/error_budget.csv`
  (`python -m src.eval.error_budget` fills the U-Net column once `results/metrics/unet__*.csv` exist).
