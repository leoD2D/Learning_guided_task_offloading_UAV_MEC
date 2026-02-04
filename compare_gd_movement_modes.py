"""
Compare GD movement modes (static, random, grouping)
for strategies: ucb and random, under fair simulation conditions.

For fairness within each movement mode, one set of simulation data is
generated and reused across both strategies (ucb, random). Results are
averaged across multiple runs, saved to CSV, and plotted (smoothed).

Color pairing: UCB vs Random within the same movement mode share similar
colors to make modes easy to distinguish. UCB uses solid lines; Random
uses dashed lines.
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


def run_once(params, strategy, simulation_data):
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
        use_discounted=params.get("use_discounted", True),
        discount_beta=params.get("discount_beta", 0.10),
        resource_allocation_mode=params.get("resource_allocation_mode", "equal"),
    )

    metrics_over_time = {}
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
    assert len(run_results_list) > 0
    keys = list(run_results_list[0].keys())
    averaged = {k: None for k in keys}
    for k in keys:
        stacked = np.stack([np.asarray(r[k]) for r in run_results_list], axis=0)
        averaged[k] = stacked.mean(axis=0).tolist()
    return averaged


def save_metrics_csv(results_by_label, out_dir):
    ensure_dir(out_dir)
    all_metrics = set()
    for label, metrics in results_by_label.items():
        all_metrics.update(metrics.keys())

    for metric in sorted(all_metrics):
        path = os.path.join(out_dir, f"gdmodes_{metric}.csv")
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
    # Pair colors by movement mode; UCB solid, Random dashed
    color_map = {
        'static_ucb':    "#1f77b4",
        'static_random': "#6baed6",
        'random_ucb':    "#2ca02c",
        'random_random': "#74c476",
        'grouping_ucb':  "#ff7f0e",
        'grouping_random': "#fdae6b",
    }
    style_map = {label: ('-' if 'ucb' in label else '--') for label in labels}

    selected = [
        'avg_gd_utility', 'sum_gd_utility', 'avg_uav_utility', 'sum_uav_utility',
        'accepted_proposals', 'rejected_proposals', 'total_proposals',
        'acceptance_rate', 'proposal_rate', 'rejection_rate',
        'avg_gd_energy_execution', 'avg_gd_time_execution', 'active_uavs'
    ]

    n = len(selected)
    rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(14, 4 * rows))
    axes = axes.flatten()

    # Consistent order in legend
    labels_order = [
        'static_ucb', 'static_random',
        'random_ucb', 'random_random',
        'grouping_ucb', 'grouping_random',
    ]
    labels_order = [l for l in labels_order if l in labels]

    for idx, metric in enumerate(selected):
        ax = axes[idx]
        for label in labels_order:
            series = results_by_label[label][metric]
            y = smooth_series(series, window=100)
            ax.plot(y, label=label, color=color_map.get(label), linestyle=style_map.get(label, '-'))
        ax.set_title(metric.replace('_', ' ').title())
        ax.set_xlabel('Time Steps')
        ax.grid(True)
        ax.legend()

    for j in range(idx + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'gd_movement_modes_comparison.pdf'), bbox_inches='tight')
    plt.close()


def main():
    base_params = HYPERPARAMETERS.copy()

    num_runs = 100
    movement_modes = ['static', 'random', 'grouping']
    strategies = ['ucb', 'random']

    # Collect per-run results per (mode, strategy)
    results_runs = {f"{mode}_{strategy}": [] for mode in movement_modes for strategy in strategies}

    for run_i in range(num_runs):
        print(f"Run {run_i + 1}/{num_runs}")
        for mode in movement_modes:
            params = base_params.copy()
            params['gd_movement_mode'] = mode
            # Generate one shared dataset for this mode; reuse across both strategies
            simulation_data = generate_simulation_data(params)
            for strategy in strategies:
                label = f"{mode}_{strategy}"
                print(f"  {mode} | strategy: {strategy}")
                res = run_once(params, strategy=strategy, simulation_data=simulation_data)
                results_runs[label].append(res)

    # Average runs per label
    averaged_results = {label: average_runs(run_list) for label, run_list in results_runs.items()}

    out_dir = ensure_dir(os.path.join('simulation_results', 'gd_movement_modes'))
    save_metrics_csv(averaged_results, out_dir)
    plot_comparison(averaged_results, out_dir)
    print(f"Saved averaged GD movement-mode comparison outputs to {out_dir}")


if __name__ == '__main__':
    main()

