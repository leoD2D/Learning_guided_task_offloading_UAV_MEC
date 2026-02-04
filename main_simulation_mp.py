
# main_simulation_mp.py
import numpy as np
import csv
import os
import argparse
import multiprocessing as mp
import tempfile
import shutil
from typing import Optional, Tuple, Dict, Any, List
from environment import Environment
from generators import generate_simulation_data  # Import the generation functions

try:
    from tqdm import tqdm  # type: ignore
    HAS_TQDM = True
except Exception:
    tqdm = None  # type: ignore
    HAS_TQDM = False


DEBUGMODES = {
    "debug_gd_position" : False,
    "debug_gd_task" : False,
    "debug_gd_proposals" : False,
    "debug_gd_utility" : False,
    "debug_uav_position" : False,
    "debug_uav_task" : False,
    "debug_uav_proposals": False,
    "debug_uav_selection" : False,
    "debug_uav_acceptance" : False,
    "debug_env_proposals" : False,
    "debug_env_metrics" : False
}


# Hypermodes
HYPERMODES_S1 = {
    "gd_movement_mode": "static",       # "static" | "random" | "grouping"
    "gd_task_types": True,              #
    "gd_negative_reward": True,         #
    "uav_resource_allocation_mode": "equal",        # "equal" | "proportional" | "optimal"
    "uav_offline_mode": True,           #
    "uav_movement_mode": "static",      # "static" | "random" 
    "uav_task_changing": False,          #
}

# Hypermodes
HYPERMODES_S2 = {
    "gd_movement_mode": "grouping",       # "static" | "random" | "grouping"
    "gd_task_types": True,              #
    "gd_negative_reward": True,         #
    "uav_resource_allocation_mode": "equal",        # "equal" | "proportional" | "optimal"
    "uav_offline_mode": True,           #
    "uav_movement_mode": "static",      # "static" | "random" 
    "uav_task_changing": False,          #
}

# Hypermodes
HYPERMODES_S3 = {
    "gd_movement_mode": "grouping",       # "static" | "random" | "grouping"
    "gd_task_types": True,              #
    "gd_negative_reward": True,         #
    "uav_resource_allocation_mode": "equal",        # "equal" | "proportional" | "optimal"
    "uav_offline_mode": True,           #
    "uav_movement_mode": "random",      # "static" | "random" 
    "uav_task_changing": True,          #
}


# Hyperparameters
HYPERPARAMETERS = {
    "num_gds": 60,                # Number of ground devices 60
    "num_uavs": 10,                # Number of UAVs 10
    "area_size": (1000,1000),       # Simulation area (width, height in meters)
    "uav_height": 120,            # UAV height in meters
    "gd_height": 0,               # GD height in meters
    "time_steps": 20000,             # Number of simulation time steps
    "uav_bandwidth_min": 5e6,          # Bandwidth per UAV (in Hz)
    "uav_bandwidth_max": 5e6,
    "uav_cpu_freq": 20e9,           # Max CPU frequency of UAVs (in Hz)
    #"uav_task_size_mean": 10e6,      # Mean task size of UAVs (in bits)
    #"uav_task_size_std": 1e6,       # Standard deviation of task size
    #"uav_task_size_min": 2e6,
    #"uav_task_size_max": 20e6,
    "uav_task_size_fixed": 10e6,
    "uav_compute_cycles_mean": 4000, # Mean compute cycles per bit
    "uav_compute_cycles_std": 1500,  # Standard deviation of compute cycles
    "uav_compute_cycles_min": 800,
    "uav_compute_cycles_max": 8000,
    "uav_tau":4.0,  # Max time allowed for UAV to finish its own task [seconds]
    "gd_cpu_freq": 0.5e9,           #CPU frequency of GDs (in Hz)
    "gd_task_size_mean": 1e6,      # Mean task size of GDs (in bits)
    "gd_task_size_std": 1e5,       # Standard deviation of task size
    "gd_task_size_min": 2e5,
    "gd_task_size_max": 2e6,
    "gd_compute_cycles_mean": 4000, # Mean compute cycles per bit
    "gd_compute_cycles_std": 400,  # Standard deviation of compute cycles
    "gd_compute_cycles_min": 800,
    "gd_compute_cycles_max": 8000,
    #"gd_task_types": True,
    "gd_task_type_one_size": 12e6,
    "gd_task_type_two_size": 6e6,
    "gd_task_type_three_size": 3e6,
    "gd_task_type_compute_cycles_mean": 1000,
    "gd_task_type_compute_cycles_std": 200,
    "gd_task_type_compute_cycles_min": 500,
    "gd_task_type_compute_cycles_max": 2000,
    "noise_power": 1e-13,          # Noise power (in W)
    "transmit_power": 0.2,         # Transmit power of GDs (in W)
    "gd_static_power": 0.05,              # W (p_static)
    "gd_kappa": 1e-28,                    # Switched capacitance (J/Hz^2)
    "path_loss_exponent": 2,       # Path loss exponent
    "online_duration_min": 500,    # Minimum UAV online duration
    "online_duration_max": 1000,   # Maximum UAV online duration
    "offline_duration_min": 100,   # Minimum UAV offline duration
    "offline_duration_max": 200,    # Maximum UAV offline duration
    "fc": 2.4e9,                    # Carrier frequency (2.4 GHz)
    "c": 3e8,                       # Speed of light (m/s)
    "l_los": 1,                     # Loss factor for LoS
    "l_nlos": 20,                   # Loss factor for NLoS
    # Dense urban environment
    "constants": {"C": 9.61, "D": 0.16},

    # Mobility/grid settings
    "gd_step_size": 1.0,            # GD per-step move (m)
    #"gd_movement_mode": "random",   # "static" | "random" | "grouping"
    "gd_group_num_centers": 5,      # Number of cluster centers (grouping mode)
    "gd_cluster_spread": 50.0,      # Std dev around cluster centers (m, grouping mode)
    # Discounted update settings
    #"use_discounted": True,        # toggles discounted update on/off
    "discount_beta": 0.10,         # constant step-size (0.05-0.2 are good starters)
    #"resource_allocation_mode": "equal", # "equal" | "proportional" | "optimal"C
    "context_distance_steps":8, 
    "context_frequency_steps":8, 
    "context_position_steps":6, 
    "tile_num_tilings":10
}


STRATEGIES = {
    "epsilon_greedy": {
        "label": "EG",
        "selection_mode": "epsilon_greedy",
        "learning_param": 0.05,
        "utilities_initial": 0.0
    },
"""
    "epsilon_greedy_discounted": {
        "label": "D-EG",
        "selection_mode": "epsilon_greedy_discounted",
        "learning_param": 0.1,
        "utilities_initial": 0.0
    },
    "epsilon_greedy_new_arm": {
        "label": "D-EG-NA",
        "selection_mode": "epsilon_greedy_new_arm",
        "learning_param": 0.1,
        "utilities_initial": 0.0
    },
"""
    "ucb": {
        "label": "UCB",
        "selection_mode": "ucb",
        "learning_param": 0.1,
        "utilities_initial": 0.0
    },
"""
    "ucb_discounted": {
        "label": "D-UCB",
        "selection_mode": "ucb_discounted",
        "learning_param": 0.1,
        "utilities_initial": 0.0
    },
"""
    "ucb_new_arm": {
        "label": "D-UCB-NA",
        "selection_mode": "ucb_new_arm",
        "learning_param": 0.1,
        "utilities_initial": 0.8
    },
"""
    "thompson": {
        "label": "TS",
        "selection_mode": "thompson",
        "learning_param": 0.3,
        "utilities_initial": 0.2
    },
    "thompson_discounted": {
        "label": "D-TS",
        "selection_mode": "thompson_discounted",
        "learning_param": 0.1,
        "utilities_initial": 0.0
    },
    "thompson_new_arm": {
        "label": "D-TS-NA",
        "selection_mode": "thompson_new_arm",
        "learning_param": 0.1,
        "utilities_initial": 0.0
    },
    "context_ucb": {
        "label": "CON-UCB",
        "selection_mode": "context_ucb",
        "learning_param": 0.1,
        "utilities_initial": 0.0
    },
    "context_ucb_tile": {
        "label": "CON-UCB-TC",
        "selection_mode": "context_ucb_tile",
        "learning_param": 0.1,
        "utilities_initial": 0.0
    },
"""
    "random": {
        "label": "Random",
        "selection_mode": "random",
        "learning_param": 0.0,
        "utilities_initial": 0.0
    },
    "closest": {
        "label": "Closest",
        "selection_mode": "closest",
        "learning_param": 0.0,
        "utilities_initial": 0.0
    },
    "local": {
        "label": "Local",
        "selection_mode": "local",
        "learning_param": 0.0,
        "utilities_initial": 0.0
    }
}


def ensure_results_dir():
    """Create a results directory if it doesn't exist."""
    results_dir = "simulation_results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    return results_dir


def run_simulation(modes, params, strategy, learning_param, utility_initial, uav_positions, gd_positions, uav_states, 
        uav_task_sizes, uav_compute_cycles, gd_task_sizes, gd_compute_cycles, uav_bandwidth,
        debug_modes):
    # Initialize environment with debug manager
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
        utilities_initial=utility_initial,
        learning_param=learning_param,
        negative_rewards=modes["gd_negative_reward"],
        discount_beta=params["discount_beta"],
        resource_allocation_mode=modes["uav_resource_allocation_mode"],
        context_distance_steps=params["context_distance_steps"], 
        context_frequency_steps=params["context_frequency_steps"], 
        context_position_steps=params["context_position_steps"], 
        tile_num_tilings=params["tile_num_tilings"],
        debug_modes = debug_modes
    )

    # Initialize lists to store metrics over time
    metrics_over_time = {
        'avg_gd_utility': [],
        'sum_gd_utility': [],
        'avg_uav_utility': [],
        'sum_uav_utility': [],
        'active_uavs': [],
        'total_proposals': [],       # Proposal metrics
        'accepted_proposals': [],
        'rejected_proposals': [],
        'acceptance_rate': [],
        'rejection_rate': [],
        'proposal_rate': [],
        # Energy metrics
        'avg_gd_energy_local': [],
        'sum_gd_energy_local': [],
        'avg_gd_energy_execution': [],
        'sum_gd_energy_execution': [],
        'avg_gd_energy_offload': [],
        'sum_gd_energy_offload': [],
        'avg_gd_energy_static_offload': [],
        'sum_gd_energy_static_offload': [],
        'avg_gd_energy_communication_offload': [],
        'sum_gd_energy_communication_offload': [],
        # Time metrics
        'avg_gd_time_local': [],
        'sum_gd_time_local': [],
        'avg_gd_time_execution': [],
        'sum_gd_time_execution': [],
        'avg_gd_time_offload': [],
        'sum_gd_time_offload': [],
        'avg_gd_time_computation_offload': [],
        'avg_gd_time_communication_offload': []
    }

    for t in range(params["time_steps"]):
        env.next_step()

        # Collect metrics for this time step
        metrics = env.get_metrics()
        for key in metrics_over_time:
            metrics_over_time[key].append(metrics[key])

    return metrics_over_time


def average_results(all_runs_results):
    """
    Average results across multiple simulation runs.

    Args:
        all_runs_results (list): List of dictionaries containing results from each run

    Returns:
        dict: Averaged results for each strategy
    """
    # Initialize dictionary to store summed results
    averaged_results = {}
    num_runs = len(all_runs_results)

    # Initialize the structure based on the first run
    first_run = all_runs_results[0]
    for label in first_run:
        averaged_results[label] = {}
        for metric in first_run[label]:
            averaged_results[label][metric] = np.zeros_like(first_run[label][metric])

    # Sum up all runs
    for run_results in all_runs_results:
        for label, values in run_results.items():
            for metric in values:
                averaged_results[label][metric] += np.array(values[metric])

    # Calculate averages
    for label in averaged_results:
        for metric in averaged_results[label]:
            averaged_results[label][metric] = averaged_results[label][metric] / num_runs

    return averaged_results


def save_detailed_results_to_csv(results):
    """
    Save all metrics to separate CSV files.
    """
    metrics = list(next(iter(results.values())).keys())
    results_dir = ensure_results_dir()

    for metric in metrics:
        filename = os.path.join(results_dir, f"simulation_results_{metric}.csv")
        with open(filename, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Time Step"] + list(results.keys()))
            for t in range(len(next(iter(results.values()))[metric])):
                row = [t] + [results[label][metric][t] for label in results]
                writer.writerow(row)


# -------- Multiprocessing helpers --------

def _load_simulation_data(simulation_data):
    """
    Accept either in-memory arrays (tuple of arrays) or a dict with file paths
    and mmap-load them read-only. Returns the canonical tuple expected by
    run_simulation.
    """
    # If we've been passed a dict of file paths, mmap-load them
    if isinstance(simulation_data, dict) and simulation_data.get("type") == "npy_bundle":
        files = simulation_data["files"]
        uav_positions = np.load(files["uav_positions"], mmap_mode='r')
        gd_positions = np.load(files["gd_positions"], mmap_mode='r')
        uav_states = np.load(files["uav_states"], mmap_mode='r')
        uav_task_sizes = np.load(files["uav_task_sizes"], mmap_mode='r')
        uav_compute_cycles = np.load(files["uav_compute_cycles"], mmap_mode='r')
        gd_task_sizes = np.load(files["gd_task_sizes"], mmap_mode='r')
        gd_compute_cycles = np.load(files["gd_compute_cycles"], mmap_mode='r')
        uav_bandwidth = np.load(files["uav_bandwidth"], mmap_mode='r')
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
    # Otherwise assume it's the original tuple of arrays
    return simulation_data


def _run_strategy_worker(args_tuple):
    """
    Worker to run a single strategy. Executed in a subprocess.
    Returns (label, metrics_over_time).
    """
    (strategy_name, strategy_dict, modes, params, simulation_data, debug_modes) = args_tuple
    label = strategy_dict["label"]
    selection_mode = strategy_dict["selection_mode"]
    learning_param = strategy_dict["learning_param"]
    utilities_initial = strategy_dict["utilities_initial"]

    # Unpack pre-generated, shared simulation setup for this run.
    # Supports either direct arrays or mmap-loaded arrays from .npy files.
    (uav_positions, gd_positions, uav_states, uav_task_sizes, uav_compute_cycles,
     gd_task_sizes, gd_compute_cycles, uav_bandwidth) = _load_simulation_data(simulation_data)

    # Optional: reduce noisy prints in workers
    # print(f"Worker starting {label}")

    metrics = run_simulation(
        modes,
        params,
        selection_mode,
        learning_param,
        utilities_initial,
        uav_positions, gd_positions, uav_states,
        uav_task_sizes, uav_compute_cycles, gd_task_sizes, gd_compute_cycles, uav_bandwidth,
        debug_modes
    )
    return (label, metrics)


def parse_args():
    parser = argparse.ArgumentParser(description="UAV-MEC Simulation (Multiprocessing)")
    parser.add_argument("--runs", type=int, default=2, help="Number of independent runs")
    parser.add_argument("--procs", type=int, default=None, help="Number of worker processes (default: all CPUs)")
    parser.add_argument("--scenario", type=str, default="S1", choices=["S1", "S2", "S3"], help="Scenario selection")
    return parser.parse_args()


def main():
    args = parse_args()
    num_runs = args.runs
    n_procs = args.procs or os.cpu_count() or 1

    # Choose Scenario hypermodes
    if args.scenario == "S1":
        HYPERMODES = HYPERMODES_S1
    elif args.scenario == "S2":
        HYPERMODES = HYPERMODES_S2
    else:
        HYPERMODES = HYPERMODES_S3

    all_runs_results: List[Dict[str, Any]] = []

    # Overall progress bar across all strategies and runs (parent process only)
    total_units = num_runs * len(STRATEGIES)
    pbar = tqdm(total=total_units, desc="Overall", unit="strategy") if HAS_TQDM else None

    for run_i in range(num_runs):
        print(f"simulation run {run_i + 1}/{num_runs} (procs={n_procs}, scenario={args.scenario})")

        # Generate a single shared simulation setup for this run.
        # -> This ensures all strategies see the exact same initial positions/tasks, etc.
        simulation_data = generate_simulation_data(HYPERMODES, HYPERPARAMETERS)

        # To avoid sending large arrays to every worker via pickle (slow and memory-heavy),
        # write arrays once to a temporary directory as .npy files and let workers mmap them.
        tmp_dir = tempfile.mkdtemp(prefix=f"sim_run_{run_i}_", dir=ensure_results_dir())

        def _save_array(path, arr):
            # Use default dtype; arrays can be large, so save in a single file
            np.save(path, arr)

        (uav_positions, gd_positions, uav_states, uav_task_sizes, uav_compute_cycles,
         gd_task_sizes, gd_compute_cycles, uav_bandwidth) = simulation_data

        npy_bundle = {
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

        # Persist arrays for mmap access in workers
        _save_array(npy_bundle["files"]["uav_positions"], uav_positions)
        _save_array(npy_bundle["files"]["gd_positions"], gd_positions)
        _save_array(npy_bundle["files"]["uav_states"], uav_states)
        _save_array(npy_bundle["files"]["uav_task_sizes"], uav_task_sizes)
        _save_array(npy_bundle["files"]["uav_compute_cycles"], uav_compute_cycles)
        _save_array(npy_bundle["files"]["gd_task_sizes"], gd_task_sizes)
        _save_array(npy_bundle["files"]["gd_compute_cycles"], gd_compute_cycles)
        _save_array(npy_bundle["files"]["uav_bandwidth"], uav_bandwidth)

        # Build tasks for each strategy
        tasks = [
            (name, strategy, HYPERMODES, HYPERPARAMETERS, npy_bundle, DEBUGMODES)
            for name, strategy in STRATEGIES.items()
        ]

        run_results: Dict[str, Any] = {}

        # Use a Pool to execute strategies in parallel
        with mp.get_context("spawn").Pool(processes=n_procs) as pool:
            for label, metrics in pool.imap_unordered(_run_strategy_worker, tasks):
                run_results[label] = metrics
                if pbar is not None:
                    pbar.update(1)

        all_runs_results.append(run_results)

        # Cleanup temp directory for this run after workers finished
        try:
            shutil.rmtree(tmp_dir)
        except Exception:
            pass

    # Average results across runs
    averaged_results = average_results(all_runs_results)

    # Create results directory and save detailed results to CSVs
    ensure_results_dir()
    save_detailed_results_to_csv(averaged_results)

    print("\nSimulation completed.")
    if pbar is not None:
        pbar.close()


if __name__ == "__main__":
    # On Windows/macOS the "spawn" context is default; explicitly set for safety.
    mp.set_start_method("spawn", force=True)
    main()
