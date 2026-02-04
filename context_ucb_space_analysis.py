import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import multiprocessing as mp
from typing import Dict, List, Tuple

from generators import generate_simulation_data
from main import HYPERMODES_S3, HYPERPARAMETERS, run_simulation, DEBUGMODES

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


def smooth_series(y, window=200):
    y = np.asarray(y)
    if y.size < window or window <= 1:
        return y
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode='valid')


def run_context_ucb_once(modes, params, simulation_data):
    # Use context UCB selection; learning_param acts as UCB c in GroundDevice
    selection_mode = "context_ucb"
    learning_param_value = 0.25
    utility_initial_value = 0.0

    metrics = run_simulation(
        modes,
        params,
        selection_mode,
        learning_param_value,
        utility_initial_value,
        *simulation_data,
        DEBUGMODES,
    )
    return metrics


def average_runs(results_list):
    assert len(results_list) > 0
    keys = list(results_list[0].keys())
    averaged = {k: None for k in keys}
    for k in keys:
        stacked = np.stack([np.asarray(r[k]) for r in results_list], axis=0)
        averaged[k] = stacked.mean(axis=0).tolist()
    return averaged


def _worker_one_run(args) -> Tuple[int, Dict[str, dict]]:
    """Worker that runs all context configs for a single run index.

    Returns (run_index, {label: metrics_dict})
    """
    (
        run_i,
        cfg_items,
        base_modes,
        base_params,
        base_seed,
    ) = args

    try:
        import random  # local import to avoid polluting parent
        seed = int(base_seed + run_i)
        np.random.seed(seed)
        random.seed(seed)

        # Generate one dataset per run; reused across all context settings
        simulation_data = generate_simulation_data(base_modes, base_params)

        results_for_run: Dict[str, dict] = {}
        for label, (d_steps, f_steps, p_steps) in cfg_items:
            modes = base_modes.copy()
            params = base_params.copy()
            params["context_distance_steps"] = int(d_steps)
            params["context_frequency_steps"] = int(f_steps)
            params["context_position_steps"] = int(p_steps)

            metrics = run_context_ucb_once(modes, params, simulation_data)
            results_for_run[label] = metrics

        return run_i, results_for_run
    except Exception as e:
        # Surface exceptions to parent for visibility
        raise e


def main(processes: int = 12):
    # Context configurations: (distance_steps, frequency_steps, position_steps)
    cfgs = {
        'ctx_small':  (6, 6, 3),
        'ctx_medium': (9, 9, 4),
        'ctx_large':  (12, 12, 6),
    }

    num_runs = 100
    time_steps = 5000

    # Base scenario and params
    base_modes = HYPERMODES_S3.copy()
    base_params = HYPERPARAMETERS.copy()
    base_params["time_steps"] = time_steps

    # Accumulate per-run metrics for each configuration
    results_runs: Dict[str, List[dict]] = {label: [] for label in cfgs.keys()}

    cfg_items = list(cfgs.items())
    base_seed = 12345

    args_iter = [
        (
            run_i,
            cfg_items,
            base_modes,
            base_params,
            base_seed,
        )
        for run_i in range(num_runs)
    ]

    # Parallel execution across runs; each worker processes all cfgs for that run
    overall = tqdm(total=num_runs * len(cfgs), desc="Overall", unit="sim") if HAS_TQDM else None
    with mp.Pool(processes=processes) as pool:
        for _, result_dict in pool.imap_unordered(_worker_one_run, args_iter):
            for label, metrics in result_dict.items():
                results_runs[label].append(metrics)
            if overall is not None:
                overall.update(len(cfgs))

    if overall is not None:
        overall.close()

    # Average across runs
    averaged = {label: average_runs(run_list) for label, run_list in results_runs.items()}

    out_dir = ensure_dir(os.path.join('simulation_results', 'context_ucb_space'))

    # Save CSV for avg_gd_utility time series
    path = os.path.join(out_dir, 'context_ucb_avg_gd_utility.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        headers = ["Time Step"] + list(cfgs.keys())
        w.writerow(headers)
        T = min(len(averaged[label]['avg_gd_utility']) for label in cfgs.keys())
        for t in range(T):
            row = [t] + [averaged[label]['avg_gd_utility'][t] for label in cfgs.keys()]
            w.writerow(row)

    # Plot avg_gd_utility (smoothed)
    plt.figure(figsize=(5.787, 3.436))
    colors = {
        'ctx_small':  '#1f77b4',
        'ctx_medium': '#2ca02c',
        'ctx_large':  '#d62728',
    }
    for label in cfgs.keys():
        y = averaged[label]['avg_gd_utility']
        ys = smooth_series(y, window=300)
        plt.plot(ys, label=label, color=colors.get(label))
    plt.title('Context-UCB: Avg. GD Utility over Time')
    plt.xlabel('Time Steps')
    plt.ylabel('Utility')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'context_ucb_avg_gd_utility.png'), dpi=150)
    plt.close()

    # Print quick summary: average over entire horizon and first 5000 steps
    for label in cfgs.keys():
        y = np.asarray(averaged[label]['avg_gd_utility'])
        avg_first5k = float(y[:5000].mean()) if y.size >= 5000 else float(y.mean())
        avg_all = float(y.mean())
        print(f"{label}: avg_first5k={avg_first5k:.4f}, avg_all={avg_all:.4f}")


if __name__ == '__main__':
    # Ensure Windows compatibility
    mp.freeze_support()
    # Default to 12 processes as requested
    main(processes=12)
