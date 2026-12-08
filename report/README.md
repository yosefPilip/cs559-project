# Report

**IEEE conference format** (`IEEEtran` V1.8b, the same class as the course's `format.zip`; 12pt, two columns, single spacing). Final length: 8 pages including references (the maximum).
Sections, in the course's required order: Title, Abstract (100–300 words; ours is 272), Introduction, Task Description, Major Challenges and Solutions, Experiments (dataset description, evaluation metrics, major results and analysis), Conclusion.

Each section is its own file:

| Section | File in `sections/` | Written by |
|---|---|---|
| Abstract | `abstract.tex` | Yosef |
| I. Introduction + related work | `introduction.tex`, `related_work.tex` | Yosef |
| II. Task Description | `task.tex` | Yosef |
| III. Methods: classical | `method_classical.tex` | Yosef |
| III. Methods: U-Net | `method_unet.tex` | Seth |
| IV. Major Challenges and Solutions | `challenges.tex` | Yosef, Seth, Justin |
| V-A. Dataset description | `exp_dataset.tex` | Justin |
| V-B. Evaluation metrics | `exp_setup.tex` | Justin, Seth |
| V-C. Main comparison + error budget | `exp_main.tex` | Yosef |
| V-C. Classical sensitivity | `exp_classical.tex` | Yosef |
| V-C. U-Net training, sensitivity, ablation | `exp_unet.tex` | Seth |
| V-D. Success and failure cases | `exp_failures.tex` | Justin |
| VI. Conclusion | `conclusion.tex` | Yosef |

## Build

```
cd report
pdflatex main; bibtex main; pdflatex main; pdflatex main    # (latexmk also works if Perl is installed)
```
No LaTeX installed? Zip this `report/` folder and upload it to Overleaf (New Project → Upload Project).

- Figures: generate them into `results/figures/`, copy the PNG into `report/figures/`, then use `\includegraphics{name}`.
- Citations go in `references.bib`.
- Table numbers come from `results/metrics_summary.csv` and `results/sweeps/error_budget.csv`.
  Running `python -m src.eval.error_budget` fills the U-Net column once `results/metrics/unet__*.csv` exist.
