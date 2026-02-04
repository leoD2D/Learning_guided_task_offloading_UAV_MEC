import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import multiprocessing as mp
from typing import List, Tuple

from generators import generate_simulation_data
from main import HYPERMODES_S2, HYPERPARAMETERS, run_simulation, DEBUGMODES

try:
    from tqdm import tqdm  # type: ignore
    HAS_TQDM = True
except Exception:
    tqdm = None  # type: ignore
    HAS_TQDM = False


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)
    return path


def avg_over_first_steps(series, steps=5000):
    if series is None or len(series) == 0:
        return 0.0
    end = min(len(series), steps)
    return float(np.mean(series[:end]))


def _worker_one_step_run(args: Tuple[int, float, List[float], dict, dict, str, float, float, int]) -> Tuple[int, List[float]]:
    """Runs a single run for a given step_size over all discount_betas.

    Returns (run_idx, [avg_util for each beta in order])
    """
    (
        run_idx,
        step_size,
        discount_betas,
        base_modes,
        base_params,
        selection_mode,
        learning_param_value,
        utility_initial_value,
        base_seed,
    ) = args

    import random  # local import for isolation in subprocess

    # Prepare modes/params for this step_size
    modes = base_modes.copy()
    params = base_params.copy()
    if float(step_size) == 0.0:
        modes["gd_movement_mode"] = "static"
    params["gd_step_size"] = float(step_size)

    # Seed deterministically per run for reproducibility
    seed = int(base_seed + run_idx)
    np.random.seed(seed)
    random.seed(seed)

    # Generate one dataset per run; reused across betas
    simulation_data = generate_simulation_data(modes, params)

    results_for_run: List[float] = []
    for beta in discount_betas:
        run_params = params.copy()
        run_params["discount_beta"] = float(beta)

        metrics = run_simulation(
            modes,
            run_params,
            selection_mode,
            learning_param_value,
            utility_initial_value,
            *simulation_data,
            DEBUGMODES,
        )
        avg_util = avg_over_first_steps(metrics['avg_gd_utility'], steps=3000)
        results_for_run.append(float(avg_util))

    return run_idx, results_for_run


def run_discount_vs_mobility(
    discount_betas: list[float],
    step_sizes: list[int | float],
    out_dir: str,
    num_runs: int = 100,
    processes: int = 12,
):
    ensure_dir(out_dir)

    # Base configuration (scenario S2 by default)
    base_modes = HYPERMODES_S2.copy()
    base_params = HYPERPARAMETERS.copy()
    base_params["time_steps"] = 5000

    # Selection mode and fixed learning/utility values for UCB
    selection_mode = "ucb_discounted"
    learning_param_value = 0.25  # UCB exploration constant (c)
    utility_initial_value = 0.0

    # Collect per-step_size aggregates for combined plotting
    results_by_step: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    # Pre-allocate results per step-size
    for step_size in step_sizes:
        # Clone modes/params so we can tweak per step-size
        modes = base_modes.copy()
        params = base_params.copy()

        # If step-size is 0, enforce static movement; otherwise keep scenario mode
        if float(step_size) == 0.0:
            modes["gd_movement_mode"] = "static"
        params["gd_step_size"] = float(step_size)

        # For averaging: run multiple independent datasets per step-size,
        # but within each run reuse the same dataset across betas for fairness.
        results_matrix = np.zeros((num_runs, len(discount_betas)), dtype=float)

        # Build work items for this step size
        base_seed = 98765
        args_iter = [
            (
                run_idx,
                float(step_size),
                list(discount_betas),
                modes,
                params,
                selection_mode,
                learning_param_value,
                utility_initial_value,
                base_seed,
            )
            for run_idx in range(num_runs)
        ]

        # Parallelize across runs; each worker evaluates all betas on one dataset
        pbar = tqdm(total=num_runs, desc=f"step={step_size} runs", unit="run") if HAS_TQDM else None
        with mp.Pool(processes=processes) as pool:
            for run_idx, beta_values in pool.imap_unordered(_worker_one_step_run, args_iter):
                results_matrix[run_idx, :] = np.asarray(beta_values, dtype=float)
                if pbar is not None:
                    pbar.update(1)
        if pbar is not None:
            pbar.close()

        # Aggregate across runs
        results_mean = results_matrix.mean(axis=0)
        results_std = results_matrix.std(axis=0)

        # Save CSV for this step-size
        csv_path = os.path.join(out_dir, f"discount_vs_mobility_step_{step_size}.csv")
        with open(csv_path, mode='w', newline='') as f:
            w = csv.writer(f)
            w.writerow(["discount_beta", "avg_gd_utility_first_3000_mean", "avg_gd_utility_first_3000_std", "num_runs"])
            for b, y_mean, y_std in zip(discount_betas, results_mean, results_std):
                w.writerow([float(b), float(y_mean), float(y_std), int(num_runs)])

        # Keep for combined figure
        results_by_step[float(step_size)] = (results_mean, results_std)

    # Create a single PDF with 2x2 subplots for the selected 4 step sizes
    if len(step_sizes) == 4:
        fig, axs = plt.subplots(2, 2, figsize=(5.787, 4.5), sharex=True, sharey=True)
        axs = axs.flatten()
        for i, step_size in enumerate(step_sizes):
            mean_arr, _std_arr = results_by_step[float(step_size)]
            ax = axs[i]
            ax.plot(discount_betas, mean_arr, marker='o')
            ax.set_title(f"step={step_size} m")
            ax.grid(True)
            if i % 2 == 0:
                ax.set_ylabel('Avg GD Utility (first 3000)')
            if i >= 2:
                ax.set_xlabel('Discount Factor')
        fig.suptitle(f'Discount vs GD Mobility (runs={num_runs})')
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        pdf_path = os.path.join(out_dir, "discount_vs_mobility_comparison.pdf")
        plt.savefig(pdf_path)
        plt.close(fig)
    else:
        # Fallback: single combined plot with legends if not exactly 4 step sizes
        fig, ax = plt.subplots(figsize=(8, 5))
        for step_size in step_sizes:
            mean_arr, _std_arr = results_by_step[float(step_size)]
            ax.plot(discount_betas, mean_arr, marker='o', label=f"step={step_size} m")
        ax.set_xlabel('Discount Factor')
        ax.set_ylabel('Avg GD Utility (first 3000 steps)')
        ax.set_title(f'Discount Factor vs GD Mobility ')
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        pdf_path = os.path.join(out_dir, "discount_vs_mobility_comparison.pdf")
        plt.savefig(pdf_path)
        plt.close(fig)


def main():
    discount_betas = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25]
    step_sizes = [0, 1, 2, 5]
    out_dir = ensure_dir(os.path.join('simulation_results', 'discount_vs_mobility'))
    run_discount_vs_mobility(discount_betas, step_sizes, out_dir, num_runs=20, processes=12)
    print(f"Saved averaged CSVs and a 2x2 PDF figure to: {out_dir}")


if __name__ == '__main__':
    mp.freeze_support()
    main()
