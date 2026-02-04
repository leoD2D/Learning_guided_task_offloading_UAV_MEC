import numpy as np
import logging
import matplotlib.pyplot as plt
import os
from typing import Dict, List, Tuple, Any, Optional
from enum import Enum, auto
from dataclasses import dataclass
from generators import generate_simulation_data
from environment import Environment
from debug_utils import DebugManager, DebugConfig, DebugLevel, DebugCategory, ensure_results_dir

# Debug Run Configuration
DEBUG_HYPERPARAMETERS = {
    "num_gds": 10,                # Number of ground devices
    "num_uavs": 3,                # Number of UAVs
    "area_size": (300, 300),       # Simulation area (width, height in meters)
    "uav_height": 120,            # UAV height in meters
    "gd_height": 0,               # GD height in meters
    "time_steps": 10,             # Number of simulation time steps
    "uav_bandwidth": 1e6,          # Bandwidth per UAV (in Hz)
    "uav_cpu_freq": 5e9,           # Max CPU frequency of UAVs (in Hz)
    "uav_task_size_mean": 10e6,      # Mean task size of UAVs (in bits)
    "uav_task_size_std": 1e6,       # Standard deviation of task size
    "uav_task_size_min": 2e6,
    "uav_task_size_max": 20e6,
    "uav_compute_cycles_mean": 4000, # Mean compute cycles per bit
    "uav_compute_cycles_std": 400,  # Standard deviation of compute cycles
    "uav_compute_cycles_min": 800,
    "uav_compute_cycles_max": 8000,
    "gd_cpu_freq": 0.5e9,           #CPU frequency of GDs (in Hz)
    "gd_task_size_mean": 1e6,      # Mean task size of GDs (in bits)
    "gd_task_size_std": 1e5,       # Standard deviation of task size
    "gd_task_size_min": 2e5,
    "gd_task_size_max": 2e6,
    "gd_compute_cycles_mean": 4000, # Mean compute cycles per bit
    "gd_compute_cycles_std": 400,  # Standard deviation of compute cycles
    "gd_compute_cycles_min": 800,
    "gd_compute_cycles_max": 8000,
    "noise_power": 1e-13,          # Noise power (in W)
    "transmit_power": 0.2,         # Transmit power of GDs (in W)
    "path_loss_exponent": 2,       # Path loss exponent
    "line_of_sight_prob": 0.95,    # LoS probability threshold for communication
    "online_duration_min": 500,    # Minimum UAV online duration
    "online_duration_max": 1000,   # Maximum UAV online duration
    "offline_duration_min": 100,   # Minimum UAV offline duration
    "offline_duration_max": 200,   # Maximum UAV offline duration
    "fc": 2.4e9,                    # Carrier frequency (2.4 GHz)
    "c": 3e8,                       # Speed of light (m/s)
    "l_los": 1,                     # Loss factor for LoS
    "l_nlos": 10,                   # Loss factor for NLoS
    "constants": {"C": 9.61, "D": 0.16},  # Dense urban environment
    "uav_omega": 0.9,  # Weight factor for UAV utility calculation
}

# Default Debug Configuration
DEFAULT_DEBUG_CONFIG = DebugConfig(
    level=DebugLevel.DETAILED,
    categories=[
        DebugCategory.PROPOSALS,
        DebugCategory.TASK_PROCESSING,
        DebugCategory.SENSING,
        DebugCategory.RESOURCE_ALLOCATION,
        DebugCategory.PERFORMANCE,
        DebugCategory.ACCEPTANCE_PROCESS
    ],
    log_to_file=True,
    print_to_console=True
)

def print_state_info(env: Environment, time_step: int):
    """Print detailed state information about the environment."""
    print(f"\n=== Time Step {time_step} ===")
    
    # UAV States and Resource Usage
    print("\nUAV States and Resources:")
    for uav_id, uav in enumerate(env.uavs):
        print(f"\nUAV {uav_id}:")
        print(f"  Position: {uav.position}")
        print(f"  Online: {env.uav_states[time_step][uav_id]}")
        print(f"  Available Bandwidth: {uav.bandwidth} Hz")
        print(f"  Available CPU Frequency: {uav.cpu_frequency} Hz")
        print(f"  Task Size: {uav.task_size} bits")
        print(f"  Compute Cycles: {uav.compute_cycles}")

    # Detailed GD Analysis
    print("\nGround Device Detailed Analysis:")
    successful_offloads = 0

    failed_by_computation = 0
    failed_by_communication = 0
    
    for gd_id, gd in enumerate(env.gds):
        print(f"\nGD {gd_id}:")
        print(f"  Position: {gd.position}")
        print(f"  Task Size: {gd.task_size} bits")
        print(f"  Compute Cycles: {gd.compute_cycles}")
        
        # Local computation baseline
        t_local = gd.task_size * gd.compute_cycles / gd.cpu_freq
        print(f"\n  Local Computing Time: {t_local:.4f} seconds")
        
        print("\n  Offloading Analysis for each UAV:")
        best_offload_time = float('inf')
        best_uav = None
        
        for uav in env.uavs:
            if env.uav_states[time_step][uav.id]:
                print(f"\n    UAV {uav.id}:")
                
                # Communication analysis
                distance = np.linalg.norm(np.array(gd.position) - np.array(uav.position))
                print(f"    Distance: {distance:.2f}m")
                
                # Channel conditions
                channel_gain = gd.calculate_channel_gain(uav.position)
                print(f"    Channel Gain: {channel_gain:.2e}")
                
                # Communication time
                channel_rate = (uav.bandwidth/4) * np.log2(
                    1 + (channel_gain * gd.transmit_power) / 
                    ((uav.bandwidth/4) * gd.noise_power)
                )
                t_comm = gd.task_size / channel_rate if channel_rate > 0 else float('inf')
                print(f"    Channel Rate: {channel_rate:.2e} bps")
                print(f"    Communication Time: {t_comm:.4f} seconds")

def run_debug_simulation():
    """Run a simulation with debug logging enabled."""
    from main import run_simulation
    
    # Generate simulation data
    simulation_data = generate_simulation_data(DEBUG_HYPERPARAMETERS)
    
    # Run simulation with debug config
    results = run_simulation(
        DEBUG_HYPERPARAMETERS,
        strategy="epsilon_greedy",  # Use epsilon-greedy for debug
        debug_config=DEFAULT_DEBUG_CONFIG,
        uav_positions=simulation_data[0],
        gd_positions=simulation_data[1],
        uav_states=simulation_data[2],
        uav_task_sizes=simulation_data[3],
        uav_compute_cycles=simulation_data[4],
        gd_task_sizes=simulation_data[5],
        gd_compute_cycles=simulation_data[6]
    )
    
    # Save debug plots
    results_dir = ensure_results_dir()
    
    # Plot and save utility over time
    plt.figure(figsize=(10, 6))
    # Plot each metric
    for metric in results:
        plt.plot(results[metric], label=metric)
    plt.xlabel("Time Steps")
    plt.ylabel("Value")
    plt.title("Debug Run Results")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(results_dir, 'debug_utility_plot.pdf'))
    plt.close()
    
    return results

if __name__ == "__main__":
    run_debug_simulation() 