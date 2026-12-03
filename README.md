# Gradient Descent and Block Coordinate Descent for Multiclass Logistic Regression

**Program:** MSc in Data Science, University of Padova (UniPD)  
**Course:** Optimization for Data Science  
**Authors:** [Gioele D'Osvaldi](https://github.com/Gioele2502), Riccardo Pilan, [Federico Russo](https://github.com/federicorussoo)

**[Download the Full Report – PDF](opt_project.pdf)**

---

## Overview

This project implements and compares three first-order optimization algorithms for multiclass logistic regression: **Gradient Descent (GD)**, **Randomized Block Coordinate Gradient Descent (Randomized BCGD)**, and **Gauss-Southwell Block Coordinate Gradient Descent (Gauss-Southwell BCGD)**.

The algorithms are written from scratch in Python using vectorized NumPy operations and SciPy's `logsumexp` for numerical stability. We first verify correctness on a synthetic 1000×1000 dataset (50 classes), then evaluate all methods on the **Human Activity Recognition (HAR) Using Smartphones** dataset ($m = 10{,}299$ instances, $d = 561$ features, $k = 6$ classes) in terms of iterations, CPU time, and test accuracy.

---

## Implemented Methods

We minimize the negative log-likelihood over $X \in \mathbb{R}^{d \times k}$, using the score matrix $Z = AX$ and full gradient $\nabla f(X) = A^\top (P - I)$:

- **Gradient Descent (GD):** full-gradient updates, tested with a fixed scaled stepsize ($\alpha = h / L$, with $L = \lVert A \rVert_2^2$) and an Armijo backtracking line search.
- **Randomized BCGD:** updates one uniformly sampled row $j$ of $X$ per iteration using partial Lipschitz constants $L_j = \lVert A_{:,j} \rVert_2^2$, stepsize $\alpha_j = h / L_j$, incremental rank-1 updates of $Z$, and periodic full-gradient checks.
- **Gauss-Southwell BCGD:** picks the row with the largest gradient norm ($j = \arg\max_i \lVert \nabla_i f(X^{(t)}) \rVert_2$) at each step, updating $X$ with $\alpha_j = h / L_j$ and $Z$ via a rank-1 update.

All methods stop when the Frobenius norm of the full gradient drops below a tolerance ($\lVert \nabla f(X^{(t)}) \rVert_F \lt \epsilon$), or when the maximum number of iterations is reached.

---

## Key Results (HAR Dataset)

In a preliminary run at $\epsilon = 500$, GD with a fixed stepsize ($\alpha = 50/L$) reached almost the same accuracy as Armijo backtracking while running much faster (94.06% in 0.20 s vs 94.3% in 3.84 s), so Armijo was excluded from the main comparison.

Main results with tuned stepsize multipliers ($h = 50$ for GD, $h = 9$ for Gauss-Southwell BCGD, $h = 5$ for Randomized BCGD):

| Stopping Tolerance ($\epsilon$) | Metric | Gradient Descent | Gauss-Southwell BCGD | Randomized BCGD |
| :--- | :--- | :---: | :---: | :---: |
| **500** | Iterations | 90 | 274 | 1,500 |
| | CPU Time | 0.20 s | 0.41 s | 0.57 s |
| | Test Accuracy | 94.06% | 92.67% | 93.89% |
| **100** | Iterations | 515 | 2,537 | 11,500 |
| | CPU Time | 1.25 s | 3.33 s | 4.36 s |
| | Test Accuracy | 94.47% | 94.37% | 94.84% |

- Gauss-Southwell BCGD climbs fastest in the first milliseconds and needs about 5× fewer iterations than Randomized BCGD, but standard GD overtakes both in total CPU time after ~0.05 s. With a dense matrix of moderate width ($d = 561$) and a coupled softmax, full-gradient updates remain cheaper overall.
- Lowering $\epsilon$ from 500 to 100 barely changes GD accuracy, while both block methods improve further and Randomized BCGD reaches the highest test accuracy (94.84%).
- A 2D PCA projection shows that misclassified points fall into two distinct clusters where classes overlap: dynamic activities (*Walking*, *Walking Upstairs*, *Walking Downstairs*) and static postures (*Sitting*, *Standing*).

---

## Setup and Usage

### 1. Dependencies
```bash
pip install -r requirements.txt
```

### 2. Dataset
The HAR dataset is **not included** in this repository. Download `train.csv` and `test.csv` from Kaggle and place them in the repository root directory:

> Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra, and Jorge L. Reyes-Ortiz. *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository, 2012. Available on Kaggle: [Human Activity Recognition with Smartphones](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones).

`generated_data.py` runs without external files; the other three scripts require `train.csv` and `test.csv`.

### 3. Running the Scripts
Each script is self-contained and can be executed independently:
```bash
python generated_data.py    # Validation on synthetic 1000x1000 data (50 classes)
python smartphone_data.py   # Training and evaluation on the HAR dataset
python plot_time.py         # CPU time comparison plots (GD fixed vs Armijo, GD vs BCGD)
python plot_no_time.py      # Iteration, tolerance, feature frequency, and PCA error plots
```

---

## Repository Structure

- `generated_data.py` – Synthetic data experiments for correctness checks (Report, Section 5.1; requires no dataset).
- `smartphone_data.py` – Evaluation of GD, Randomized BCGD, and Gauss-Southwell BCGD on the HAR dataset (Report, Table 1).
- `plot_time.py` – CPU time comparison plots (Report, Figures 1–2).
- `plot_no_time.py` – Iteration, tolerance sensitivity, feature update frequency, and 2D PCA error plots (Report, Figures 3–11).
- `opt_project.pdf` – Complete project report (16 pages).
- `requirements.txt` – Python dependencies.

---

## Notes

- The random seed is fixed to `42` across all scripts, so iteration counts and accuracies match the report; CPU times depend on hardware.
- Armijo backtracking is disabled by default (`use_armijo = False`) in `generated_data.py` and `smartphone_data.py`, and can be turned on in the test loop. `plot_time.py` runs both fixed-stepsize GD and Armijo to generate Figure 1.
- Timing differs slightly across scripts: `smartphone_data.py` measures the whole function call (including computing $L$ for GD), while `plot_time.py` starts timing inside the optimization loop and places the $\epsilon = 500$ reference markers on Figure 1 manually from the `smartphone_data.py` runs.
