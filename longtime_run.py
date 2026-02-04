import os
import csv
import argparse
import multiprocessing as mp
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

from generators import generate_simulation_data
from main import (
    HYPERMODES_S3,
    HYPERPARAMETERS,
    STRATEGIES,
    run_simulation,
    DEBUGMODES,
)
from plot_results import _color_for, _marker_for, _smooth_series  # reuse styling

try:
    from tqdm import tqdm  # type: ignore
    HAS_TQDM = True
except Exception:
    tqdm = None  # type: ignore
    HAS_TQDM = False


def ensure_dir(path: str) -> str:
    if not os.path.exists(path):
        os.makedirs(path)
    return path


StrategyKey = str


def _worker_one_run(args: Tuple[int, List[StrategyKey], dict, dict, int]) -> Tuple[int, Dict[StrategyKey, List[float]]]:
    """Run all requested strategies on a single generated dataset.

    Returns (run_index, {strategy_key: avg_gd_utility_time_series}).
    """
    (
        run_i,
        strategy_keys,
        base_modes,
        base_params,
        base_seed,
    ) = args

    import random  # local to subprocess

    # Stable seeding per-run for reproducibility
    seed = int(base_seed + run_i)
    np.random.seed(seed)
    random.seed(seed)

    # One dataset per run, reused for all strategies for fairness
    simulation_data = generate_simulation_data(base_modes, base_params)

    per_strategy: Dict[StrategyKey, List[float]] = {}
    for sk in strategy_keys:
        strat = STRATEGIES[sk]
        selection_mode = strat["selection_mode"]
        learning_param = float(strat["learning_param"])
        utilities_initial = float(strat["utilities_initial"])

        metrics = run_simulation(
            base_modes,
            base_params,
            selection_mode,
            learning_param,
            utilities_initial,
            *simulation_data,
            DEBUGMODES,
        )
        # Keep only the needed time series to reduce IPC payload
        per_strategy[sk] = list(map(float, metrics["avg_gd_utility"]))

    return run_i, per_strategy


def average_time_series(ts_list: List[List[float]]) -> List[float]:
    if not ts_list:
        return []
    stacked = np.stack([np.asarray(ts, dtype=float) for ts in ts_list], axis=0)
    return stacked.mean(axis=0).tolist()


def run_longtime(
    runs: int = 100,
    time_steps: int = 100_000,
    processes: int = 12,
) -> str:
    # Strategies requested
    strategy_keys: List[StrategyKey] = [
        "ucb",            # UCB
        "ucb_new_arm",    # D-UCB-NA
        "context_ucb_tile"  # CON-UCB-TC
    ]

    # Base scenario and params
    modes = HYPERMODES_S3.copy()
    params = HYPERPARAMETERS.copy()
    params["time_steps"] = int(time_steps)

    # Prepare output directory
    out_dir = ensure_dir(os.path.join("simulation_results", "longtime_comparison"))

    # Collect results per strategy
    results_runs: Dict[StrategyKey, List[List[float]]] = {sk: [] for sk in strategy_keys}

    base_seed = 123456
    args_iter = [
        (
            run_i,
            strategy_keys,
            modes,
            params,
            base_seed,
        )
        for run_i in range(runs)
    ]

    # Parallel execution of runs
    pbar = tqdm(total=runs, desc="Long-time runs", unit="run") if HAS_TQDM else None
    with mp.Pool(processes=processes) as pool:
        for _run_i, per_strategy in pool.imap_unordered(_worker_one_run, args_iter):
            for sk, series in per_strategy.items():
                results_runs[sk].append(series)
            if pbar is not None:
                pbar.update(1)
    if pbar is not None:
        pbar.close()

    # Average across runs
    averaged: Dict[StrategyKey, List[float]] = {
        sk: average_time_series(series_list) for sk, series_list in results_runs.items()
    }

    # Save CSV time series
    csv_path = os.path.join(out_dir, f"longtime_avg_gd_utility_{time_steps}steps_{runs}runs.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        headers = ["time_step", "UCB", "D-UCB-NA", "CON-UCB-TC"]
        w.writerow(headers)

        T = min(
            len(averaged["ucb"]),
            len(averaged["ucb_new_arm"]),
            len(averaged["context_ucb_tile"]),
        )
        for t in range(T):
            w.writerow([
                t,
                averaged["ucb"][t],
                averaged["ucb_new_arm"][t],
                averaged["context_ucb_tile"][t],
            ])

    # Also write a small summary CSV with overall means
    summary_path = os.path.join(out_dir, f"longtime_summary_{time_steps}steps_{runs}runs.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "avg_all_steps"])
        w.writerow(["UCB", float(np.mean(averaged["ucb"]))])
        w.writerow(["D-UCB-NA", float(np.mean(averaged["ucb_new_arm"]))])
        w.writerow(["CON-UCB-TC", float(np.mean(averaged["context_ucb_tile"]))])

    # Plot averaged avg_gd_utility over time with consistent colors/markers
    plt.figure(figsize=(5.787, 3.436))
    for sk in ["ucb", "ucb_new_arm", "context_ucb_tile"]:
        label = STRATEGIES[sk]["label"]
        y = averaged[sk]
        ys = _smooth_series(y, window=300)
        marker = _marker_for(label)
        plt.plot(
            ys,
            label=label,
            color=_color_for(label),
            marker=marker if marker else None,
            markevery=max(1, len(ys)//25) if marker else None,
            linewidth=1.8,
            alpha=0.95,
        )
    plt.title("Avg. GD Utility over Time (Long-time)")
    plt.xlabel("Time Steps")
    plt.ylabel("Utility")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    pdf_out = os.path.join(out_dir, f"longtime_avg_gd_utility_{time_steps}steps_{runs}runs.pdf")
    plt.savefig(pdf_out, bbox_inches="tight")
    plt.close()

    return out_dir


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Long-time strategy comparison with multiprocessing")
    p.add_argument("--runs", type=int, default=100, help="Number of independent runs")
    p.add_argument("--time-steps", type=int, default=100_000, help="Time steps per run")
    p.add_argument("--procs", type=int, default=12, help="Number of worker processes")
    return p


def main():
    args = build_argparser().parse_args()
    out_dir = run_longtime(runs=args.runs, time_steps=args.time_steps, processes=args.procs)
    print(f"Saved long-time comparison CSVs in: {out_dir}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
