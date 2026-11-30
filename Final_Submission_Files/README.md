# AdaDEER: Adaptive Evidence-Based Early Exit for Efficient Reasoning

CMPE 258 Final Project, San José State University
Jaswanthi Mandalapu, Sai Chetan Muppalla, Vishnu Sree Peram

Reasoning models such as DeepSeek-R1 often keep thinking after they already know the answer. DEER (Yang et al., ICLR 2026) stops the reasoning when the model's confidence in a trial answer is above a fixed threshold. AdaDEER changes only that stop test: it adds up the evidence for an answer while the answer keeps repeating, and starts over when the answer changes. On all 500 MATH-500 problems, with DeepSeek-R1-Distill-Qwen-1.5B, AdaDEER reaches 79.6% accuracy with 1,488 tokens per problem, compared with 76.6% and 1,623 tokens for DEER (McNemar p = 0.003).

## Contents

| Path | What it is |
|---|---|
| `submission.ipynb` | The main deliverable: a step-by-step tutorial notebook with all the code and every result, table and plot from the report. Outputs are saved in the file. |
| `report/adadeer_report.pdf` | The IEEE-style project report (LaTeX source `adadeer_report.tex`, class and style files, and figures). |
| `report/figures/make_figures.py` | Script that draws the two report figures from the logged trajectories. |
| `slides/AdaDEER_slides.pptx` | 10-slide presentation with speaker notes (opens in Keynote or PowerPoint). |
| `adadeer/` | The same code as a Python package, for command-line use (see below). |
| `results/traj/` | Logged never-exit trajectories of the model (one JSON line per problem). Every result is computed from these. |
| `results/{random,kfold,math500_full_random,math500_full_kfold}/` | Saved reports of the held-out experiments. The notebook reruns them and checks that they match. |

## Running the notebook

Requirements: Python 3.10+, `pandas`, `matplotlib`, `jupyter`. Optional: `math-verify` for symbolic answer grading.

```bash
cd submission
jupyter notebook submission.ipynb     # or: jupyter nbconvert --to notebook --execute submission.ipynb
```

The notebook is self-contained: all code is defined in its cells, and it reads only `results/traj/`. A full run takes about one minute on a laptop and writes its figures and reports to `submission_outputs/`. Step 7 (regenerating the trajectories with the model) is turned off by default; it needs Apple silicon, `mlx` / `mlx-lm`, the DeepSeek-R1-Distill-Qwen-1.5B weights and several hours.

## Using the package from the command line

```bash
cd submission
# held-out experiments (writes results.md, results.json and tradeoff.png)
python -m adadeer.experiments --data results/traj/full_math500.jsonl --out out/math500_random --protocol random
python -m adadeer.experiments --data results/traj/eval_gsm8k.jsonl results/traj/eval_math500.jsonl --out out/kfold --protocol kfold
# report figures
python report/figures/make_figures.py .
# regenerate trajectories (Apple silicon + MLX only)
python -m adadeer.gen_trajectories --data data/math500.jsonl --start 0 --end 100 \
       --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --out results/traj/eval_math500.jsonl
```

## Building the report

```bash
cd submission/report
pdflatex adadeer_report.tex && pdflatex adadeer_report.tex
```

## Data files

- `full_math500.jsonl`: all 500 MATH-500 problems (the concatenation of `eval_math500.jsonl` and the four `math500_*_*.jsonl` parts).
- `eval_gsm8k.jsonl`, `eval_math500.jsonl`: the first 100 GSM8K and MATH-500 problems.
- `quick_gsm8k.jsonl`, `quick_math500.jsonl`: the development problems (GSM8K #100–147, MATH-500 #100–131), used only to choose AdaDEER's settings (θ = 4.6, ρ = 1).
