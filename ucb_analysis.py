# ucb_analysis.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import csv
import os
from environment import Environment
from debug_utils import DebugManager, DebugConfig, DebugLevel, DebugCategory
from typing import Optional
from generators import generate_simulation_data
from main import HYPERPARAMETERS

def smooth_data(data, window_size=100):
    """
    Apply moving average smoothing to the data.
    
    Args:
        data (numpy.ndarray): Input data to smooth
        window_size (int): Size of the moving average window
        
    Returns:
        numpy.ndarray: Smoothed data
    """
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def run_ucb_analysis():
    """
    Compare in each run 5 cases using the same generated data:
      - ucb (ucb_c=1), ucb (ucb_c=2),
      - ucb_sleeping_bandit (ucb_c=1), ucb_sleeping_bandit (ucb_c=2),
      - random baseline.
    Aggregate over multiple runs, plot and save CSVs.
    """
    num_runs = 30
    ucb_values = [1.0, 2.0, 3.0, 5.0]

    # Prepare results directory
    results_dir = "simulation_results/ucb_analysis"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    all_runs_results = []
    for run_i in range(num_runs):
        print(f"Run {run_i + 1}/{num_runs}")
        # Use base hyperparameters for data generation in this run
        base_params = HYPERPARAMETERS.copy()
        # Generate identical data for all 5 cases within this run
        simulation_data = generate_simulation_data(base_params)

        run_results = {}
        # UCB and Sleeping variants for c in {1,2}
        for cval in ucb_values:
            # UCB
            params_ucb = base_params.copy()
            params_ucb["ucb_c"] = cval
            run_results[f"ucb_c{int(cval)}"] = run_simulation(
                params_ucb, "ucb", *simulation_data
            )
            """
            # UCB Sleeping Bandit
            params_sleep = base_params.copy()
            params_sleep["ucb_c"] = cval
            run_results[f"ucb_sleeping_c{int(cval)}"] = run_simulation(
                params_sleep, "ucb_sleeping_bandit", *simulation_data
            )
            """
        # Random baseline (ucb_c not used)
        run_results["random"] = run_simulation(
            base_params, "random", *simulation_data
        )

        all_runs_results.append(run_results)

    # Average results across runs into a single dict keyed by label
    averaged_results = average_results(all_runs_results)

    # Plot and save
    plot_ucb_comparison(averaged_results, results_dir)
    save_ucb_results_to_csv(averaged_results, results_dir)

    print("\nAnalysis completed.")

def run_simulation(params, strategy, uav_positions, gd_positions, uav_states,
        uav_task_sizes, uav_compute_cycles, gd_task_sizes, gd_compute_cycles, uav_bandwidth,
        debug_config: Optional[DebugConfig] = None):
    """
    Run a single simulation with given parameters.
    """
    # Initialize debug manager if config provided
    debug_manager = DebugManager(debug_config) if debug_config else None
    
    # Initialize environment
    env = Environment(
        num_gds=params["num_gds"],
        num_uavs=params["num_uavs"],
        gd_positions=gd_positions,
        uav_positions=uav_positions,
        uav_states=uav_states,
        uav_bandwidth=uav_bandwidth,
        uav_cpu_freq=params["uav_cpu_freq"],
        uav_tau=params["uav_tau"],
        gd_cpu_freq=params["gd_cpu_freq"],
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
        debug_manager=debug_manager,
        ucb_c=params["ucb_c"],
        use_discounted=params.get("use_discounted", False),
        discount_beta=params.get("discount_beta", 0.10),
        resource_allocation_mode=params["resource_allocation_mode"],
    )
    
    # Initialize metrics storage
    metrics_over_time = {}
    
    # Run simulation
    for t in range(params["time_steps"]):
        env.next_step()
        metrics = env.get_metrics()
        if t == 0:
            for key in metrics:
                metrics_over_time[key] = []
        for key, val in metrics.items():
            metrics_over_time[key].append(val)
    
    return metrics_over_time

def average_results(all_runs_results):
    """
    Average results across multiple simulation runs.
    """
    averaged_results = {}
    num_runs = len(all_runs_results)
    
    # Initialize structure and sum
    first_run = all_runs_results[0]
    for label in first_run:
        averaged_results[label] = {}
        for metric in first_run[label]:
            averaged_results[label][metric] = np.zeros(len(first_run[label][metric]))
    for run_results in all_runs_results:
        for label, values in run_results.items():
            for metric in values:
                averaged_results[label][metric] += np.array(values[metric])
    for label in averaged_results:
        for metric in averaged_results[label]:
            averaged_results[label][metric] = (averaged_results[label][metric] / num_runs).tolist()
    
    return averaged_results

def plot_ucb_comparison(averaged_results, results_dir):
    """
    Create comparison plots for different ucb_c values and strategies.
    """
    # Define metrics to plot
    key_metrics = [
        'avg_gd_utility',
        'sum_gd_utility',
        'avg_uav_utility',
        'sum_uav_utility',
        'acceptance_rate',
        'rejection_rate',
        'proposal_rate',
        'total_proposals',
        'accepted_proposals',
        'rejected_proposals',
    ]
    
    # Create a figure with subplots
   # Create a figure with enough subplots for all metrics
    n = len(key_metrics)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 6 * rows))
    axes = np.array(axes).reshape(-1)
    
    # Colors per label
    color_map = {
        'ucb_c1': '#1f77b4',
        'ucb_c2': '#ff7f0e',
        'ucb_c3': '#2ca02c',
        'ucb_c5': '#d62728',
        'random': '#9467bd',
    }
    
    # Plot each metric
    for idx, metric in enumerate(key_metrics):
        ax = axes[idx]
        
        # Plot each averaged label
        for label, metrics in averaged_results.items():
            data = metrics[metric]
            smoothed_data = smooth_data(np.array(data), window_size=100)
            x = np.arange(len(smoothed_data))
            ax.plot(
                x,
                smoothed_data,
                label=label,
                color=color_map.get(label, '#333333'),
                linewidth=2,
            )
        
        ax.set_title(metric.replace('_', ' ').title())
        ax.set_xlabel('Time Steps')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.grid(True)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
     # Hide any unused axes
    for j in range(len(key_metrics), len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'ucb_comparison.pdf'), bbox_inches='tight')
    plt.close()

def save_ucb_results_to_csv(averaged_results, results_dir):
    """
    Save results to CSV files for each metric.
    """
    metrics = list(next(iter(averaged_results.values())).keys())
    
    for metric in metrics:
        filename = os.path.join(results_dir, f"ucb_analysis_{metric}.csv")
        with open(filename, mode="w", newline="") as file:
            writer = csv.writer(file)
            # Write header
            header = ["Time Step"] + list(averaged_results.keys())
            writer.writerow(header)
            
            # Write data
            length = len(next(iter(averaged_results.values()))[metric])
            for t in range(length):
                row = [t] + [averaged_results[label][metric][t] for label in averaged_results]
                writer.writerow(row)

if __name__ == "__main__":
    run_ucb_analysis() 
