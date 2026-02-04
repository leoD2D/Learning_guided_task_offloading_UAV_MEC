import os
import csv
import numpy as np
import matplotlib.pyplot as plt

from generators import generate_simulation_data
from main import HYPERMODES, HYPERPARAMETERS, run_simulation, DEBUGMODES


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)


def avg_over_first_steps(series, steps=5000):
    if series is None or len(series) == 0:
        return 0.0
    end = min(len(series), steps)
    return float(np.mean(series[:end]))


def run_param_sweep(strategy: str, param_name: str, grid: list[float], simulation_data, base_modes, base_params):
    """Run a single sweep for one strategy using provided simulation_data.
    Returns x_vals and y_vals (avg utility over first 5000 steps) for this run.
    """
    x_vals = []
    y_vals = []

    for val in grid:
        params = base_params.copy()
        # Keep time steps fixed to 5000 during the sweep
        params["time_steps"] = base_params["time_steps"]
        # Set the learning parameter
        params[param_name] = val

        metrics = run_simulation(
            base_modes,
            params,
            strategy,
            *simulation_data,
            DEBUGMODES,
        )
        avg_utility = avg_over_first_steps(metrics['avg_gd_utility'], steps=5000)
        x_vals.append(val)
        y_vals.append(avg_utility)

    return x_vals, y_vals


def save_param_results(strategy: str, param_name: str, x_vals, y_vals, results_dir: str):
    ensure_dir(results_dir)
    # Save CSV
    csv_path = os.path.join(results_dir, f"{strategy}_param_sweep.csv")
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["param_value", "avg_utility"])
        for xv, yv in zip(x_vals, y_vals):
            writer.writerow([xv, yv])

    # Plot
    plt.figure(figsize=(7, 5))
    plt.plot(x_vals, y_vals, marker='o')
    plt.xlabel(param_name)
    plt.ylabel('Average GD Utility (first 5000 steps)')
    plt.title(f'{strategy} parameter sweep')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(results_dir, f"{strategy}_param_sweep.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()


def main():
    # Grids per request
    epsilon_grid = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
    ucb_c_grid = [0.10, 0.25, 0.50, 1.00, 2.00]
    ts_beta_grid = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]

    out_dir = os.path.join('simulation_results', 'learning_param_analysis')
    ensure_dir(out_dir)

    # Shared base modes/params with fixed 5000 steps
    base_modes = HYPERMODES.copy()
    base_params = HYPERPARAMETERS.copy()
    base_params["time_steps"] = 5000

    # Prepare accumulators for 20-run averages per strategy
    num_runs = 1
    sums = {
        'epsilon_greedy': {val: 0.0 for val in epsilon_grid},
        'ucb': {val: 0.0 for val in ucb_c_grid},
        'thompson': {val: 0.0 for val in ts_beta_grid},
    }

    for _ in range(num_runs):
        # Generate one dataset, reuse across all strategies and parameter values in this run
        simulation_data = generate_simulation_data(base_modes, base_params)

        # epsilon-greedy (epsilon)
        x_eps, y_eps = run_param_sweep('epsilon_greedy', 'epsilon', epsilon_grid, simulation_data, base_modes, base_params)
        for xv, yv in zip(x_eps, y_eps):
            sums['epsilon_greedy'][xv] += yv

        # UCB (ucb_c)
        x_ucb, y_ucb = run_param_sweep('ucb', 'ucb_c', ucb_c_grid, simulation_data, base_modes, base_params)
        for xv, yv in zip(x_ucb, y_ucb):
            sums['ucb'][xv] += yv

        # Thompson Sampling (ts_beta)
        x_ts, y_ts = run_param_sweep('thompson', 'ts_beta', ts_beta_grid, simulation_data, base_modes, base_params)
        for xv, yv in zip(x_ts, y_ts):
            sums['thompson'][xv] += yv

    # Compute averages and save per strategy
    avg_eps = [sums['epsilon_greedy'][v] / float(num_runs) for v in epsilon_grid]
    save_param_results('epsilon_greedy', 'epsilon', epsilon_grid, avg_eps, out_dir)

    avg_ucb = [sums['ucb'][v] / float(num_runs) for v in ucb_c_grid]
    save_param_results('ucb', 'ucb_c', ucb_c_grid, avg_ucb, out_dir)

    avg_ts = [sums['thompson'][v] / float(num_runs) for v in ts_beta_grid]
    save_param_results('thompson', 'ts_beta', ts_beta_grid, avg_ts, out_dir)


if __name__ == '__main__':
    main()
