# Soft Computing: Metaheuristic Optimization of Ridge Regression

## Team Members

| Name | Section |
| --- | --- |
| Ahmed Osama | 1 |
| Mohamed Tamer Atwaa | 3 |
| Mohamed Ehab Abu Warda | 3 |
| Mohamed Aymen | 3 |
| Mohamed Gamal | 3 |
| Mohamed Sami | 4 |

## Project Overview

This project investigates the use of recent metaheuristic optimization algorithms to tune a machine learning model for a real-world regression task.

The experiments use the **California Housing** dataset and **Ridge Regression** as the predictive model. Five optimizers implemented in the **MEALPY** framework search for an effective value of Ridge's regularization parameter, `alpha`.

All five algorithms solve the same optimization problem, use the same data split, and are evaluated with the same validation objective to support a consistent comparison.

## Objectives

- Apply five metaheuristic optimizers to one regression problem.
- Optimize the regularization parameter of Ridge Regression.
- Compare the optimizers over multiple independent runs.
- Study convergence behavior and computational search performance.
- Evaluate the selected models on a held-out test set.
- Use statistical testing to compare optimizer results.

## Dataset

**California Housing** is a regression dataset available through `scikit-learn`.

- **Task:** Predict California district median house values.
- **Problem type:** Regression.
- **Features:** 8 input features.
- **Target:** Median house value.

The dataset is loaded using:

```python
from sklearn.datasets import fetch_california_housing

dataset = fetch_california_housing(as_frame=True)
X = dataset.data
y = dataset.target
```

The experiment uses a fixed split:

| Subset | Percentage | Purpose |
| --- | ---: | --- |
| Training | 70% | Fit the scaler and estimate model parameters |
| Validation | 15% | Calculate fitness and select hyperparameters |
| Testing | 15% | Final evaluation only |

The test set is not used during optimization or hyperparameter selection.

## Machine Learning Model

### Ridge Regression

Ridge Regression is a linear regression model that applies **L2 regularization** to reduce the magnitude of model coefficients.

Its objective function is:

\[
\min_{\mathbf{w}}
\left(
\|\mathbf{y}-X\mathbf{w}\|_2^2
+\alpha\|\mathbf{w}\|_2^2
\right)
\]

Where:

- \(X\) represents the input feature matrix.
- \(\mathbf{y}\) represents the target values.
- \(\mathbf{w}\) represents the model coefficients.
- \(\alpha\) controls the regularization strength.

The optimizers search for the value of `alpha` that minimizes validation RMSE.

## Metaheuristic Optimization Algorithms

The implementation compares these five MEALPY optimizers:

| Abbreviation | Algorithm |
| --- | --- |
| CDO | Chernobyl Disaster Optimizer |
| EVO | Energy Valley Optimizer |
| FLA | Flamingo Search Algorithm |
| RIME | RIME Optimization Algorithm |
| ESO | Egret Swarm Optimization Algorithm |

Each optimizer uses the same search space and fitness function.

> **Publication-year note:** Confirm the original publication year and the exact MEALPY implementation/version for each selected algorithm before submitting the final academic report. The code identifies the five implementations used in the experiment; it does not independently establish their publication dates.

## Optimization Setup

The search variable is:

\[
x=\log_{10}(\alpha)
\]

Therefore:

\[
\alpha=10^x
\]

| Setting | Value |
| --- | ---: |
| Search variable | \(\log_{10}(\alpha)\) |
| Lower bound | -4 |
| Upper bound | 3 |
| Alpha range | \(10^{-4}\) to \(10^3\) |
| Population size | 30 |
| Epochs | 100 |
| Independent runs per optimizer | 30 |
| Total optimizer runs | 150 |
| Fitness function | Validation RMSE |
| Optimization direction | Minimization |

Searching in logarithmic space allows the optimizer to explore regularization strengths across several orders of magnitude.

## Experimental Methodology

1. Load the California Housing dataset.
2. Split the data into training, validation, and test subsets.
3. Fit feature scaling using the training subset only.
4. Define Ridge validation RMSE as the optimization objective.
5. Run each of the five optimizers 30 times using the configured seeds.
6. Record the best solution and convergence history from every run.
7. Calculate descriptive statistics for validation RMSE.
8. Perform pairwise Wilcoxon signed-rank tests with Holm correction.
9. Select the best validation run for each optimizer.
10. Refit each selected Ridge model using training plus validation data.
11. Evaluate the selected models once on the held-out test set.
12. Compare the tuned models with a baseline Ridge model using `alpha=1.0`.

## Evaluation Metrics

The final regression models are evaluated using:

| Metric | Description | Preferred value |
| --- | --- | --- |
| RMSE | Root Mean Squared Error | Lower |
| MAE | Mean Absolute Error | Lower |
| R² | Coefficient of Determination | Higher |

The optimization runs are also summarized using:

- Best validation RMSE
- Mean validation RMSE
- Worst validation RMSE
- Standard deviation of validation RMSE
- Mean convergence curve

## Statistical Analysis

The experiment uses the **paired Wilcoxon signed-rank test** to compare optimizer validation results across matching random seeds.

Since five optimizers produce ten pairwise comparisons, the **Holm correction** is applied to the p-values to control the family-wise error rate.

The significance level is:

\[
\alpha_{\text{significance}}=0.05
\]

A pair is considered statistically significant after correction when its Holm-adjusted p-value is below 0.05.

## Repository Structure

```text
SoftComputing/
│
├── main.py
├── README.md
├── requirements.txt
│
└── results/
    ├── all_runs.csv
    ├── convergence_all_runs.csv
    ├── summary_statistics.csv
    ├── wilcoxon_pairwise.csv
    ├── final_test_metrics.csv
    ├── experiment_config.json
    └── mean_convergence.png
```

The `results/` files are generated after running the experiment.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/CodeWithAtwaa/SoftComputing.git
cd SoftComputing
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the experiment

```bash
python main.py
```

The California Housing dataset may be downloaded by `scikit-learn` the first time it is requested.

## Output Files

| File | Description |
| --- | --- |
| `all_runs.csv` | Best validation result and selected alpha for every run |
| `convergence_all_runs.csv` | Per-epoch best-so-far fitness for every run |
| `summary_statistics.csv` | Descriptive statistics for each optimizer |
| `wilcoxon_pairwise.csv` | Pairwise Wilcoxon tests and Holm-adjusted p-values |
| `final_test_metrics.csv` | Final test metrics for baseline and tuned models |
| `experiment_config.json` | Experiment settings and random seeds |
| `mean_convergence.png` | Mean convergence comparison plot |

---

<p align="center">
  <b>Soft Computing Course Project</b><br />
  Faculty of Computers and Informatics<br />
  Zagazig University
</p>
