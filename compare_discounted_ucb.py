"""
Compare UCB strategy with and without discounted utility updates.

Runs two simulations using identical generated data:
- UCB with discounted updates (use_discounted=True)
- UCB with regular incremental averaging (use_discounted=False)

Outputs smoothed plots (100-step moving average) and CSVs for all metrics.
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt

from environment import Environment
from generators import generate_simulation_data
from main import HYPERPARAMETERS


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
    return path


def smooth_series(y, window=100):
    y = np.asarray(y)
    if y.size < window or window <= 1:
        return y
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode='valid')


def run_once(params, strategy, use_discounted, discount_beta, simulation_data):
    (
        uav_positions,
        gd_positions,
        uav_states,
        uav_task_sizes,
        uav_compute_cycles,
        gd_task_sizes,
        gd_compute_cycles,
        uav_bandwidth,
    ) = simulation_data

    env = Environment(
        num_gds=params["num_gds"],
        num_uavs=params["num_uavs"],
        gd_positions=gd_positions,
        uav_positions=uav_positions,
        uav_states=uav_states,
        uav_bandwidth=uav_bandwidth,
        uav_cpu_freq=params["uav_cpu_freq"],
        gd_cpu_freq=params["gd_cpu_freq"],
        uav_tau=params["uav_tau"],
        gd_static_power=params["gd_static_power"],
        gd_kappa=params["gd_kappa"],
        uav_task_sizes=uav_task_sizes,
        uav_compute_cycles=uav_compute_cycles,
        gd_task_sizes=gd_task_sizes,
        gd_compute_cycles=gd_compute_cycles,
        noise_power=params["noise_power"],
        transmit_power=params["transmit_power"],
        path_loss_exponent=params["path_loss_exponent"],
        fc=params["fc"],
        c=params["c"],
        l_los=params["l_los"],
        l_nlos=params["l_nlos"],
        constants=params["constants"],
        gd_selection_mode=strategy,
        ucb_c=params["ucb_c"],
        use_discounted=use_discounted,
        discount_beta=discount_beta,
        resource_allocation_mode=params["resource_allocation_mode"],
    )

    metrics_over_time = {}
    # Initialize keys after first step to use env.get_metrics() structure
    for t in range(params["time_steps"]):
        env.next_step()
        metrics = env.get_metrics()
        if t == 0:
            for k in metrics:
                metrics_over_time[k] = []
        for k, v in metrics.items():
            metrics_over_time[k].append(v)

    return metrics_over_time


def average_runs(run_results_list):
    """Average a list of metrics_over_time dicts (same keys and lengths)."""
    assert len(run_results_list) > 0
    keys = list(run_results_list[0].keys())
    averaged = {k: None for k in keys}
    for k in keys:
        stacked = np.stack([np.asarray(r[k]) for r in run_results_list], axis=0)
        averaged[k] = stacked.mean(axis=0).tolist()
    return averaged


def save_metrics_csv(results_by_label, out_dir):
    ensure_dir(out_dir)
    # Determine union of metric keys
    all_metrics = set()
    for label, metrics in results_by_label.items():
        all_metrics.update(metrics.keys())

    for metric in sorted(all_metrics):
        path = os.path.join(out_dir, f"ucb_{metric}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            labels = list(results_by_label.keys())
            w.writerow(["Time Step"] + labels)
            T = min(len(results_by_label[l][metric]) for l in labels)
            for t in range(T):
                row = [t] + [results_by_label[l][metric][t] for l in labels]
                w.writerow(row)


def plot_comparison(results_by_label, out_dir):
    ensure_dir(out_dir)
    labels = list(results_by_label.keys())
    color_map = {
        'ucb_no_discount': "#1f77b4",
        'ucb_beta_0.10': "#2ca02c",
        'ucb_beta_0.50': "#ff7f0e",
        'ucb_beta_0.80': "#d62728",
        'random': "#9467bd",
    }

    # Select a concise set of metrics to plot
    selected = [
        'avg_gd_utility', 'sum_gd_utility', 'avg_uav_utility', 
        'sum_uav_utility', 'accepted_proposals', 'rejected_proposals', 'total_proposals',
        'acceptance_rate', 'proposal_rate', 'rejection_rate',
        'avg_gd_energy_execution', 'avg_gd_time_execution',
        'active_uavs'
    ]

    n = len(selected)
    rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(14, 4 * rows))
    axes = axes.flatten()

    for idx, metric in enumerate(selected):
        ax = axes[idx]
        for label in labels:
            series = results_by_label[label][metric]
            y = smooth_series(series, window=100)
            ax.plot(y, label=label, color=color_map.get(label))
        ax.set_title(metric.replace('_', ' ').title())
        ax.set_xlabel('Time Steps')
        ax.grid(True)
        ax.legend()

    # Hide any unused subplots
    for j in range(idx + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'ucb_discounted_comparison.pdf'), bbox_inches='tight')
    plt.close()


def main():
    params = HYPERPARAMETERS.copy()

    num_runs = 40
    labels_and_configs = [
        ('ucb_no_discount',  'ucb',    False, None),
        ('ucb_beta_0.10',    'ucb',    True,  0.10),
        ('ucb_beta_0.50',    'ucb',    True,  0.50),
        ('ucb_beta_0.80',    'ucb',    True,  0.80),
        ('random',           'random', False, None),
    ]

    # Collect per-run results
    results_runs = {label: [] for (label, *_rest) in labels_and_configs}

    for run_i in range(num_runs):
        # Fresh simulation data each run; reused across all variants within the run
        simulation_data = generate_simulation_data(params)
        for label, strategy, use_disc, beta in labels_and_configs:
            beta_val = beta if beta is not None else params.get('discount_beta', 0.10)
            res = run_once(params, strategy=strategy, use_discounted=use_disc, discount_beta=beta_val, simulation_data=simulation_data)
            results_runs[label].append(res)

    # Average across runs
    averaged_results = {label: average_runs(run_list) for label, run_list in results_runs.items()}

    out_dir = ensure_dir(os.path.join('simulation_results', 'ucb_discounted'))

    # Save CSVs and plots for averaged results
    save_metrics_csv(averaged_results, out_dir)
    plot_comparison(averaged_results, out_dir)

    print(f"Saved averaged comparison outputs to {out_dir}")


if __name__ == '__main__':
    main()
