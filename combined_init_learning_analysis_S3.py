import os
import csv
import sys
import time
import shutil
import tempfile
import argparse
import multiprocessing as mp
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D plotting)

try:
    from tqdm import tqdm  # type: ignore
    HAS_TQDM = True
except Exception:
    tqdm = None  # type: ignore
    HAS_TQDM = False

from generators import generate_simulation_data
from main import HYPERMODES_S3, HYPERPARAMETERS, run_simulation, DEBUGMODES


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)


def avg_over_first_steps(series, steps=5000):
    if series is None or len(series) == 0:
        return 0.0
    end = min(len(series), steps)
    return float(np.mean(series[:end]))


def _save_simulation_to_npy(simulation_data, base_tmp_dir):
    """Persist a simulation_data tuple to a temporary directory as .npy files.
    Returns a dict bundle with file paths to be mmap-loaded by workers.
    """
    tmp_dir = tempfile.mkdtemp(prefix="s3_sweep_", dir=base_tmp_dir)
    (uav_positions, gd_positions, uav_states, uav_task_sizes, uav_compute_cycles,
     gd_task_sizes, gd_compute_cycles, uav_bandwidth) = simulation_data

    def _save(path, arr):
        np.save(path, arr)

    bundle = {
        "tmp_dir": tmp_dir,
        "type": "npy_bundle",
        "files": {
            "uav_positions": os.path.join(tmp_dir, "uav_positions.npy"),
            "gd_positions": os.path.join(tmp_dir, "gd_positions.npy"),
            "uav_states": os.path.join(tmp_dir, "uav_states.npy"),
            "uav_task_sizes": os.path.join(tmp_dir, "uav_task_sizes.npy"),
            "uav_compute_cycles": os.path.join(tmp_dir, "uav_compute_cycles.npy"),
            "gd_task_sizes": os.path.join(tmp_dir, "gd_task_sizes.npy"),
            "gd_compute_cycles": os.path.join(tmp_dir, "gd_compute_cycles.npy"),
            "uav_bandwidth": os.path.join(tmp_dir, "uav_bandwidth.npy"),
        },
    }
    _save(bundle["files"]["uav_positions"], uav_positions)
    _save(bundle["files"]["gd_positions"], gd_positions)
    _save(bundle["files"]["uav_states"], uav_states)
    _save(bundle["files"]["uav_task_sizes"], uav_task_sizes)
    _save(bundle["files"]["uav_compute_cycles"], uav_compute_cycles)
    _save(bundle["files"]["gd_task_sizes"], gd_task_sizes)
    _save(bundle["files"]["gd_compute_cycles"], gd_compute_cycles)
    _save(bundle["files"]["uav_bandwidth"], uav_bandwidth)
    return bundle


def _load_simulation_from_bundle(bundle):
    if not isinstance(bundle, dict) or bundle.get("type") != "npy_bundle":
        return bundle
    f = bundle["files"]
    uav_positions = np.load(f["uav_positions"], mmap_mode='r')
    gd_positions = np.load(f["gd_positions"], mmap_mode='r')
    uav_states = np.load(f["uav_states"], mmap_mode='r')
    uav_task_sizes = np.load(f["uav_task_sizes"], mmap_mode='r')
    uav_compute_cycles = np.load(f["uav_compute_cycles"], mmap_mode='r')
    gd_task_sizes = np.load(f["gd_task_sizes"], mmap_mode='r')
    gd_compute_cycles = np.load(f["gd_compute_cycles"], mmap_mode='r')
    uav_bandwidth = np.load(f["uav_bandwidth"], mmap_mode='r')
    return (
        uav_positions,
        gd_positions,
        uav_states,
        uav_task_sizes,
        uav_compute_cycles,
        gd_task_sizes,
        gd_compute_cycles,
        uav_bandwidth,
    )


def _grid_worker(task):
    strategy, param_name, i, j, init_val, param_val, base_modes, base_params, bundle = task
    sim_data = _load_simulation_from_bundle(bundle)
    params = base_params.copy()
    metrics = run_simulation(
        base_modes,
        params,
        strategy,
        param_val,
        init_val,
        *sim_data,
        DEBUGMODES,
    )
    steps = min(5000, params.get("time_steps", 5000))
    z = avg_over_first_steps(metrics['avg_gd_utility'], steps=steps)
    return (i, j, z)


def run_grid_for_strategy(strategy: str,
                          init_grid: list[float],
                          param_grid: list[float],
                          param_name: str,
                          simulation_data,
                          base_modes,
                          base_params,
                          n_procs: int = 1,
                          outer_tqdm=None):
    """Run a 2D grid sweep for one strategy using provided simulation_data.

    Parallelizes across (init, param) pairs using multiprocessing when n_procs>1.
    Returns a (len(init_grid), len(param_grid)) array of averaged utilities for this run.
    """
    Z = np.zeros((len(init_grid), len(param_grid)), dtype=float)
    total_iters = len(init_grid) * len(param_grid)
    desc = f"{strategy} | {param_name}"

    # Prepare shared simulation data for workers
    base_tmp_dir = os.path.join('simulation_results', 'tmp_sweep')
    ensure_dir(base_tmp_dir)
    bundle = _save_simulation_to_npy(simulation_data, base_tmp_dir)

    try:
        if n_procs and n_procs > 1:
            tasks = []
            for i, init_val in enumerate(init_grid):
                for j, pval in enumerate(param_grid):
                    tasks.append((strategy, param_name, i, j, float(init_val), float(pval), base_modes, base_params, bundle))

            if HAS_TQDM:
                with tqdm(total=total_iters, desc=desc, leave=True) as pbar:
                    with mp.get_context("spawn").Pool(processes=n_procs) as pool:
                        for i, j, z in pool.imap_unordered(_grid_worker, tasks):
                            Z[i, j] = z
                            pbar.update(1)
                            if outer_tqdm is not None:
                                outer_tqdm.update(1)
            else:
                start = time.time()
                done = 0
                last_print = 0.0
                with mp.get_context("spawn").Pool(processes=n_procs) as pool:
                    for i, j, z in pool.imap_unordered(_grid_worker, tasks):
                        Z[i, j] = z
                        done += 1
                        if outer_tqdm is not None:
                            outer_tqdm.update(1)
                        now = time.time()
                        if done and (now - last_print > 0.5 or done == total_iters):
                            elapsed = now - start
                            rate = done / elapsed if elapsed > 0 else 0
                            remaining = (total_iters - done) / rate if rate > 0 else float('inf')
                            pct = (done / total_iters) * 100.0
                            bar_len = 30
                            filled = int(bar_len * done // total_iters)
                            bar = '#' * filled + '-' * (bar_len - filled)
                            msg = f"\r[{bar}] {pct:6.2f}% | {desc} | ETA: {int(remaining)}s"
                            sys.stdout.write(msg)
                            sys.stdout.flush()
                            last_print = now
                if not HAS_TQDM:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
        else:
            # Sequential fallback
            if HAS_TQDM:
                with tqdm(total=total_iters, desc=desc, leave=True) as pbar:
                    for i, init_val in enumerate(init_grid):
                        for j, pval in enumerate(param_grid):
                            sim = _load_simulation_from_bundle(bundle)
                            params = base_params.copy()
                            metrics = run_simulation(
                                base_modes,
                                params,
                                strategy,
                                float(pval),
                                float(init_val),
                                *sim,
                                DEBUGMODES,
                            )
                            Z[i, j] = avg_over_first_steps(metrics['avg_gd_utility'], steps=min(5000, params.get('time_steps', 5000)))
                            pbar.update(1)
                            if outer_tqdm is not None:
                                outer_tqdm.update(1)
            else:
                start = time.time()
                done = 0
                last_print = 0.0
                for i, init_val in enumerate(init_grid):
                    for j, pval in enumerate(param_grid):
                        sim = _load_simulation_from_bundle(bundle)
                        params = base_params.copy()
                        metrics = run_simulation(
                            base_modes,
                            params,
                            strategy,
                            float(pval),
                            float(init_val),
                            *sim,
                            DEBUGMODES,
                        )
                        Z[i, j] = avg_over_first_steps(metrics['avg_gd_utility'], steps=min(5000, params.get('time_steps', 5000)))
                        done += 1
                        if outer_tqdm is not None:
                            outer_tqdm.update(1)
                        now = time.time()
                        if done and (now - last_print > 0.5 or done == total_iters):
                            elapsed = now - start
                            rate = done / elapsed if elapsed > 0 else 0
                            remaining = (total_iters - done) / rate if rate > 0 else float('inf')
                            pct = (done / total_iters) * 100.0
                            bar_len = 30
                            filled = int(bar_len * done // total_iters)
                            bar = '#' * filled + '-' * (bar_len - filled)
                            msg = f"\r[{bar}] {pct:6.2f}% | {desc} | ETA: {int(remaining)}s"
                            sys.stdout.write(msg)
                            sys.stdout.flush()
                            last_print = now
                if not HAS_TQDM:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
    finally:
        # Clean up temp directory for this grid
        try:
            shutil.rmtree(bundle.get("tmp_dir"))
        except Exception:
            pass

    return Z


def save_surface_csv(strategy: str,
                     x_vals: list[float],
                     y_vals: list[float],
                     Z: np.ndarray,
                     results_dir: str,
                     x_label: str,
                     y_label: str):
    ensure_dir(results_dir)
    path = os.path.join(results_dir, f"{strategy}_surface.csv")
    with open(path, mode='w', newline='') as f:
        w = csv.writer(f)
        w.writerow([f"{x_label}\\{y_label}"] + list(y_vals))
        for xi, row in zip(x_vals, Z):
            w.writerow([xi] + list(map(float, row)))


def save_surface_plot(strategy: str,
                      x_vals: list[float],
                      y_vals: list[float],
                      Z: np.ndarray,
                      results_dir: str,
                      x_label: str,
                      y_label: str):
    ensure_dir(results_dir)
    X, Y = np.meshgrid(x_vals, y_vals, indexing='ij')
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none', alpha=0.9)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_zlabel('Avg GD Utility (first 5000 steps)')
    ax.set_title(f'{strategy} initialization vs learning parameter')
    fig.tight_layout()
    out_path = os.path.join(results_dir, f"{strategy}_surface.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="S3 init vs learning param sweep (parallel)")
    p.add_argument("--runs", type=int, default=1, help="Independent datasets to average")
    p.add_argument("--procs", type=int, default=None, help="Worker processes (default: all CPUs)")
    p.add_argument("--steps", type=int, default=3000, help="Time steps per run")
    return p.parse_args()


def main():
    args = parse_args()
    # Axes grids
    init_grid = np.linspace(0.0, 1.0, 6) 
    epsilon_grid = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    ucb_c_grid = [0.10, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50]
    ts_beta_grid = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]

    out_dir = os.path.join('simulation_results', 'combined_init_learning_analysis')
    ensure_dir(out_dir)

    # Shared base modes/params with fixed 5000 steps
    base_modes = HYPERMODES_S3.copy()
    base_params = HYPERPARAMETERS.copy()
    base_params["time_steps"] = int(args.steps)

    # Accumulators for N-run averages per strategy
    num_runs = int(args.runs)
    n_procs = args.procs or os.cpu_count() or 1
    sums_eps = np.zeros((len(init_grid), len(epsilon_grid)), dtype=float)
    sums_ucb = np.zeros((len(init_grid), len(ucb_c_grid)), dtype=float)
    sums_ts = np.zeros((len(init_grid), len(ts_beta_grid)), dtype=float)

    # Compute total iterations across all strategies for overall ETA
    total_iters_all = num_runs * (
        len(init_grid) * len(epsilon_grid) +
        len(init_grid) * len(ucb_c_grid) +
        len(init_grid) * len(ts_beta_grid)
    )

    if HAS_TQDM:
        overall = tqdm(total=total_iters_all, desc="Overall", leave=True)
    else:
        overall = None

    try:
        for _ in range(num_runs):
            # Generate one dataset, reuse across all strategies and both axes within this run
            simulation_data = generate_simulation_data(base_modes, base_params)

            # epsilon-greedy surface (utilities_initial x epsilon)
            Z_eps = run_grid_for_strategy(
                strategy='epsilon_greedy_new_arm',
                init_grid=init_grid,
                param_grid=epsilon_grid,
                param_name='epsilon',
                simulation_data=simulation_data,
                base_modes=base_modes,
                base_params=base_params,
                n_procs=n_procs,
                outer_tqdm=overall,
            )
            sums_eps += Z_eps

            # UCB surface (utilities_initial x ucb_c)
            Z_ucb = run_grid_for_strategy(
                strategy='ucb_new_arm',
                init_grid=init_grid,
                param_grid=ucb_c_grid,
                param_name='ucb_c',
                simulation_data=simulation_data,
                base_modes=base_modes,
                base_params=base_params,
                n_procs=n_procs,
                outer_tqdm=overall,
            )
            sums_ucb += Z_ucb

            # Thompson surface (utilities_initial x ts_beta)
            Z_ts = run_grid_for_strategy(
                strategy='thompson_new_arm',
                init_grid=init_grid,
                param_grid=ts_beta_grid,
                param_name='ts_beta',
                simulation_data=simulation_data,
                base_modes=base_modes,
                base_params=base_params,
                n_procs=n_procs,
                outer_tqdm=overall,
            )
            sums_ts += Z_ts
    finally:
        if HAS_TQDM and overall is not None:
            overall.close()

    # Average across runs
    avg_eps = sums_eps / float(num_runs)
    avg_ucb = sums_ucb / float(num_runs)
    avg_ts = sums_ts / float(num_runs)

    # Save CSVs and plots (short labels EG, UCB, TS)
    save_surface_csv('D-EG-NA', init_grid, epsilon_grid, avg_eps, out_dir, 'utilities_initial', 'epsilon')
    save_surface_plot('D-EG-NA', init_grid, epsilon_grid, avg_eps, out_dir, 'utilities_initial', 'epsilon')

    save_surface_csv('D-UCB-NA', init_grid, ucb_c_grid, avg_ucb, out_dir, 'utilities_initial', 'ucb_c')
    save_surface_plot('D-UCB-NA', init_grid, ucb_c_grid, avg_ucb, out_dir, 'utilities_initial', 'ucb_c')

    save_surface_csv('D-TS-NA', init_grid, ts_beta_grid, avg_ts, out_dir, 'utilities_initial', 'ts_beta')
    save_surface_plot('D-TS-NA', init_grid, ts_beta_grid, avg_ts, out_dir, 'utilities_initial', 'ts_beta')


if __name__ == '__main__':
    mp.set_start_method("spawn", force=True)
    main()
