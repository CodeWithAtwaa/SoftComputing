"""
California Housing + Ridge Regression + five MEALPY optimizers.

Optimizers:
    CDO  - Chernobyl Disaster Optimizer
    EVO  - Energy Valley Optimizer
    FLA  - Flamingo Search Algorithm
    RIME - RIME Optimization Algorithm
    ESO  - Egret Swarm Optimization Algorithm

The optimizer searches for log10(alpha), where alpha is Ridge's L2
regularization strength. The validation RMSE is minimized.

Run:
    pip install -r requirements.txt
    python main.py

For a smoke test, temporarily use:
    POP_SIZE = 10
    EPOCHS = 5
    N_RUNS = 2

Restore the final settings before collecting report results.
"""

from __future__ import annotations

import json
import warnings
from itertools import combinations
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")  # Allows saving figures on machines without a display.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mealpy import CDO, EVO, FLA, RIME, ESO, FloatVar
from scipy.stats import wilcoxon
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

RANDOM_STATE = 42

POP_SIZE = 10
EPOCHS = 5
N_RUNS = 2
SEEDS = list(range(1, N_RUNS + 1))

# Optimize log10(alpha), rather than alpha directly, to search across scales.
LOG_ALPHA_MIN = -4.0
LOG_ALPHA_MAX = 3.0

TEST_SIZE = 0.15
VALIDATION_SIZE_FROM_REMAINDER = 0.17647058823529413

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Exactly five optimizers are used in the experiment.
ALGORITHMS = {
    "CDO": CDO.OriginalCDO,
    "EVO": EVO.OriginalEVO,
    "FLA": FLA.OriginalFLA,
    "RIME": RIME.OriginalRIME,
    "ESO": ESO.OriginalESO,
}


# ---------------------------------------------------------------------------
# Dataset loading and splitting
# ---------------------------------------------------------------------------

def load_and_split_data():
    """
    Load California Housing and create one fixed 70/15/15 split.

    The test set is held out until the final evaluation. It is not used by
    the optimization objective or hyperparameter selection.
    """
    dataset = fetch_california_housing(as_frame=True)
    X = dataset.data
    y = dataset.target

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VALIDATION_SIZE_FROM_REMAINDER,
        random_state=RANDOM_STATE,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# Fitness function: validation RMSE for Ridge Regression
# ---------------------------------------------------------------------------

def make_fitness_function(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
) -> Callable:
    """
    Build a fast Ridge validation objective.

    StandardScaler is fitted only on the training subset. The Ridge solution
    is computed from the centered normal equations:

        (X.T @ X + alpha * I) @ coefficients = X.T @ y

    This is equivalent to Ridge regression with an intercept. Computing the
    small linear system directly avoids repeatedly fitting a full sklearn
    Pipeline during the metaheuristic search.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    y_train_array = np.asarray(y_train, dtype=float)
    y_val_array = np.asarray(y_val, dtype=float)

    x_mean = X_train_scaled.mean(axis=0)
    y_mean = float(y_train_array.mean())

    X_train_centered = X_train_scaled - x_mean
    X_val_centered = X_val_scaled - x_mean
    y_train_centered = y_train_array - y_mean

    gram_matrix = X_train_centered.T @ X_train_centered
    right_hand_side = X_train_centered.T @ y_train_centered
    identity_matrix = np.eye(X_train_centered.shape[1])

    def objective(solution) -> float:
        candidate = np.asarray(solution, dtype=float).reshape(-1)
        log_alpha = float(candidate[0])

        # Clip defensively in case an optimizer returns a boundary violation.
        log_alpha = float(np.clip(log_alpha, LOG_ALPHA_MIN, LOG_ALPHA_MAX))
        alpha = 10.0 ** log_alpha

        try:
            coefficients = np.linalg.solve(
                gram_matrix + alpha * identity_matrix,
                right_hand_side,
            )
        except np.linalg.LinAlgError:
            return 1e12

        predictions = X_val_centered @ coefficients + y_mean
        rmse = float(np.sqrt(mean_squared_error(y_val_array, predictions)))

        if not np.isfinite(rmse):
            return 1e12

        return rmse

    return objective


# ---------------------------------------------------------------------------
# MEALPY problem definition
# ---------------------------------------------------------------------------

def build_problem(objective: Callable) -> dict:
    """Create the one-dimensional minimization problem for MEALPY."""
    return {
        "obj_func": objective,
        "bounds": FloatVar(
            lb=(LOG_ALPHA_MIN,),
            ub=(LOG_ALPHA_MAX,),
            name="log10_alpha",
        ),
        "minmax": "min",
        "name": "California_Housing_Ridge_Alpha",
        "log_to": "console",
    }


# ---------------------------------------------------------------------------
# Convergence history helpers
# ---------------------------------------------------------------------------

def normalize_convergence_curve(curve, expected_epochs: int, final_fitness: float):
    """
    Return a curve with exactly expected_epochs values.

    Some optimizers may expose a history with a different length. If it is
    shorter, the last known best value is carried forward.
    """
    values = np.asarray(curve, dtype=float).reshape(-1)

    if values.size == 0:
        return np.full(expected_epochs, final_fitness, dtype=float)

    # Keep the latest expected_epochs values if the history includes an
    # additional initial population value.
    if values.size > expected_epochs:
        values = values[-expected_epochs:]

    if values.size < expected_epochs:
        values = np.pad(
            values,
            (0, expected_epochs - values.size),
            mode="edge",
        )

    return values


# ---------------------------------------------------------------------------
# Run all optimizers
# ---------------------------------------------------------------------------

def run_experiments(data):
    X_train, X_val, X_test, y_train, y_val, y_test = data

    run_records = []
    convergence_records = []

    total_runs = len(ALGORITHMS) * len(SEEDS)
    completed_runs = 0

    for algorithm_name, algorithm_class in ALGORITHMS.items():
        print(f"\n{'=' * 72}")
        print(f"Starting optimizer: {algorithm_name}")
        print(f"{'=' * 72}")

        for seed in SEEDS:
            completed_runs += 1
            print(
                f"\n[{completed_runs}/{total_runs}] "
                f"{algorithm_name} | seed={seed}"
            )

            objective = make_fitness_function(
                X_train,
                X_val,
                y_train,
                y_val,
            )
            problem = build_problem(objective)

            optimizer = algorithm_class(
                epoch=EPOCHS,
                pop_size=POP_SIZE,
            )

            best_agent = optimizer.solve(problem, seed=seed)

            best_log_alpha = float(best_agent.solution[0])
            best_log_alpha = float(
                np.clip(best_log_alpha, LOG_ALPHA_MIN, LOG_ALPHA_MAX)
            )
            best_alpha = float(10.0 ** best_log_alpha)
            best_validation_rmse = float(best_agent.target.fitness)

            run_records.append(
                {
                    "algorithm": algorithm_name,
                    "seed": seed,
                    "best_log10_alpha": best_log_alpha,
                    "best_alpha": best_alpha,
                    "validation_rmse": best_validation_rmse,
                }
            )

            raw_curve = getattr(
                optimizer.history,
                "list_global_best_fit",
                [],
            )
            curve = normalize_convergence_curve(
                raw_curve,
                expected_epochs=EPOCHS,
                final_fitness=best_validation_rmse,
            )

            for epoch_number, fitness in enumerate(curve, start=1):
                convergence_records.append(
                    {
                        "algorithm": algorithm_name,
                        "seed": seed,
                        "epoch": epoch_number,
                        "best_validation_rmse": float(fitness),
                    }
                )

    runs_df = pd.DataFrame(run_records)
    convergence_df = pd.DataFrame(convergence_records)

    runs_df.to_csv(OUTPUT_DIR / "all_runs.csv", index=False)
    convergence_df.to_csv(
        OUTPUT_DIR / "convergence_all_runs.csv",
        index=False,
    )

    return runs_df, convergence_df


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def create_summary_table(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize validation RMSE over the independent runs."""
    summary = (
        runs_df.groupby("algorithm")["validation_rmse"]
        .agg(
            Best="min",
            Mean="mean",
            Worst="max",
            Std="std",
        )
        .sort_values("Mean")
        .reset_index()
    )

    summary.to_csv(OUTPUT_DIR / "summary_statistics.csv", index=False)

    print("\nValidation RMSE summary:")
    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    return summary


# ---------------------------------------------------------------------------
# Statistical comparison: paired Wilcoxon + Holm correction
# ---------------------------------------------------------------------------

def run_wilcoxon_tests(runs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare every pair of optimizers using paired Wilcoxon signed-rank tests.

    Runs with the same seed are paired. Holm's procedure adjusts the family
    of pairwise p-values to control the family-wise error rate.
    """
    pivot = runs_df.pivot(
        index="seed",
        columns="algorithm",
        values="validation_rmse",
    )

    raw_results = []

    for algorithm_a, algorithm_b in combinations(ALGORITHMS.keys(), 2):
        values_a = pivot[algorithm_a].to_numpy(dtype=float)
        values_b = pivot[algorithm_b].to_numpy(dtype=float)

        try:
            statistic, p_value = wilcoxon(
                values_a,
                values_b,
                alternative="two-sided",
                zero_method="wilcox",
            )
        except ValueError:
            # This can occur when all paired differences are exactly zero.
            statistic, p_value = 0.0, 1.0

        raw_results.append(
            {
                "algorithm_A": algorithm_a,
                "algorithm_B": algorithm_b,
                "wilcoxon_statistic": float(statistic),
                "p_value": float(p_value),
            }
        )

    adjusted_reject, adjusted_p_values, _, _ = multipletests(
        [row["p_value"] for row in raw_results],
        alpha=0.05,
        method="holm",
    )

    for index, row in enumerate(raw_results):
        row["holm_adjusted_p"] = float(adjusted_p_values[index])
        row["significant_after_holm"] = bool(adjusted_reject[index])

    results_df = pd.DataFrame(raw_results)
    results_df.to_csv(
        OUTPUT_DIR / "wilcoxon_pairwise.csv",
        index=False,
    )

    print("\nPairwise Wilcoxon tests (Holm-adjusted):")
    print(results_df.to_string(index=False))

    return results_df


# ---------------------------------------------------------------------------
# Convergence visualization
# ---------------------------------------------------------------------------

def plot_convergence(convergence_df: pd.DataFrame) -> None:
    """Plot the mean best-so-far validation RMSE for each optimizer."""
    plt.figure(figsize=(11, 7))

    for algorithm_name in ALGORITHMS:
        subset = convergence_df[
            convergence_df["algorithm"] == algorithm_name
        ]

        mean_curve = (
            subset.groupby("epoch")["best_validation_rmse"]
            .mean()
            .sort_index()
        )

        plt.plot(
            mean_curve.index,
            mean_curve.values,
            label=algorithm_name,
            linewidth=2,
        )

    plt.xlabel("Epoch")
    plt.ylabel("Mean best validation RMSE")
    plt.title(
        "Convergence Comparison: Ridge Regression on California Housing"
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "mean_convergence.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


# ---------------------------------------------------------------------------
# Final evaluation on the untouched test set
# ---------------------------------------------------------------------------

def calculate_regression_metrics(
    y_true,
    predictions,
) -> dict:
    """Calculate the regression metrics used in the project."""
    mse = mean_squared_error(y_true, predictions)

    return {
        "test_RMSE": float(np.sqrt(mse)),
        "test_MAE": float(mean_absolute_error(y_true, predictions)),
        "test_R2": float(r2_score(y_true, predictions)),
    }


def evaluate_best_models(
    runs_df: pd.DataFrame,
    data,
) -> pd.DataFrame:
    """
    Select each optimizer's best run using validation RMSE.

    Refit each selected Ridge model on train + validation, then evaluate it
    once on the held-out test set. Also evaluate an untuned Ridge baseline
    (alpha=1.0) for context.
    """
    X_train, X_val, X_test, y_train, y_val, y_test = data

    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)

    metric_records = []

    # Baseline model: standard Ridge alpha, without metaheuristic tuning.
    baseline_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]
    )
    baseline_model.fit(X_train_val, y_train_val)
    baseline_predictions = baseline_model.predict(X_test)

    metric_records.append(
        {
            "algorithm": "Baseline_Ridge",
            "selected_seed": None,
            "selected_alpha": 1.0,
            **calculate_regression_metrics(y_test, baseline_predictions),
        }
    )

    # One final model per optimizer, selected only by validation RMSE.
    for algorithm_name in ALGORITHMS:
        algorithm_runs = runs_df[
            runs_df["algorithm"] == algorithm_name
        ]

        best_row = algorithm_runs.loc[
            algorithm_runs["validation_rmse"].idxmin()
        ]

        selected_alpha = float(best_row["best_alpha"])

        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=selected_alpha)),
            ]
        )

        model.fit(X_train_val, y_train_val)
        predictions = model.predict(X_test)

        metric_records.append(
            {
                "algorithm": algorithm_name,
                "selected_seed": int(best_row["seed"]),
                "selected_alpha": selected_alpha,
                **calculate_regression_metrics(y_test, predictions),
            }
        )

    metrics_df = (
        pd.DataFrame(metric_records)
        .sort_values("test_RMSE")
        .reset_index(drop=True)
    )

    metrics_df.to_csv(
        OUTPUT_DIR / "final_test_metrics.csv",
        index=False,
    )

    print("\nFinal held-out test metrics:")
    print(
        metrics_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    return metrics_df


# ---------------------------------------------------------------------------
# Save experiment configuration
# ---------------------------------------------------------------------------

def save_experiment_config() -> None:
    """Save the settings needed to document and reproduce the experiment."""
    metadata = {
        "dataset": "California Housing",
        "model": "Ridge Regression",
        "algorithms": list(ALGORITHMS.keys()),
        "population_size": POP_SIZE,
        "epochs": EPOCHS,
        "runs_per_algorithm": N_RUNS,
        "seeds": SEEDS,
        "search_space": {
            "variable": "log10(alpha)",
            "lower_bound": LOG_ALPHA_MIN,
            "upper_bound": LOG_ALPHA_MAX,
            "alpha_lower_bound": 10.0 ** LOG_ALPHA_MIN,
            "alpha_upper_bound": 10.0 ** LOG_ALPHA_MAX,
        },
        "split": "70% train / 15% validation / 15% test",
        "fitness": "Validation RMSE (minimize)",
        "random_state_for_split": RANDOM_STATE,
        "statistical_test": "Paired Wilcoxon signed-rank",
        "multiple_comparison_correction": "Holm",
    }

    with (OUTPUT_DIR / "experiment_config.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)

    print("Loading California Housing dataset...")
    data = load_and_split_data()

    X_train, X_val, X_test, _, _, _ = data
    print(
        f"Dataset split | Train: {len(X_train)} | "
        f"Validation: {len(X_val)} | Test: {len(X_test)}"
    )

    print("\nExperiment configuration:")
    print(f"Algorithms: {', '.join(ALGORITHMS.keys())}")
    print(f"Population size: {POP_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Runs per algorithm: {N_RUNS}")
    print(f"Total optimizer runs: {len(ALGORITHMS) * N_RUNS}")

    runs_df, convergence_df = run_experiments(data)

    create_summary_table(runs_df)
    run_wilcoxon_tests(runs_df)
    plot_convergence(convergence_df)
    final_metrics = evaluate_best_models(runs_df, data)
    save_experiment_config()

    best_algorithm = final_metrics.iloc[1]["algorithm"] if (
        final_metrics.iloc[0]["algorithm"] == "Baseline_Ridge"
    ) else final_metrics.iloc[0]["algorithm"]

    print("\nExperiment completed successfully.")
    print(f"Results directory: {OUTPUT_DIR.resolve()}")
    print(f"Best overall test RMSE row: {final_metrics.iloc[0]['algorithm']}")
    print(f"Best optimizer by test RMSE: {best_algorithm}")


if __name__ == "__main__":
    main()