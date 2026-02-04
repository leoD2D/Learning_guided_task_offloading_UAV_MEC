#!/usr/bin/env python3
"""
Test script to verify the new metrics are working correctly.
"""

import numpy as np
from environment import Environment
from generators import generate_simulation_data

def test_metrics():
    """Test that all metrics can be accessed without errors."""
    
    # Use a small set of parameters for testing
    test_params = {
        "num_gds": 10,
        "num_uavs": 3,
        "area_size": (100, 100),
        "uav_height": 120,
        "gd_height": 0,
        "time_steps": 10,
        "uav_bandwidth": 1e6,
        "uav_cpu_freq": 5e9,
        "uav_task_size_fixed": 10e6,
        "uav_compute_cycles_mean": 4000,
        "uav_compute_cycles_std": 1500,
        "uav_compute_cycles_min": 800,
        "uav_compute_cycles_max": 8000,
        "uav_tau": 15.0,
        "gd_cpu_freq": 0.5e9,
        "gd_task_size_mean": 1e6,
        "gd_task_size_std": 1e5,
        "gd_task_size_min": 2e5,
        "gd_task_size_max": 2e6,
        "gd_compute_cycles_mean": 4000,
        "gd_compute_cycles_std": 400,
        "gd_compute_cycles_min": 800,
        "gd_compute_cycles_max": 8000,
        "noise_power": 1e-13,
        "transmit_power": 0.2,
        "gd_static_power": 0.05,
        "gd_kappa": 1e-28,
        "path_loss_exponent": 2,
        "online_duration_min": 500,
        "online_duration_max": 1000,
        "offline_duration_min": 100,
        "offline_duration_max": 200,
        "fc": 2.4e9,
        "c": 3e8,
        "l_los": 1,
        "l_nlos": 20,
        "constants": {"C": 9.61, "D": 0.16},
        "ucb_c": 1.0,
    }
    
    print("Generating simulation data...")
    simulation_data = generate_simulation_data(test_params)
    
    print("Creating environment...")
    env = Environment(
        num_gds=test_params["num_gds"],
        num_uavs=test_params["num_uavs"],
        gd_positions=simulation_data[1],
        uav_positions=simulation_data[0],
        uav_states=simulation_data[2],
        uav_bandwidth=test_params["uav_bandwidth"],
        uav_cpu_freq=test_params["uav_cpu_freq"],
        gd_cpu_freq=test_params["gd_cpu_freq"],
        uav_tau=test_params["uav_tau"],
        gd_static_power=test_params["gd_static_power"],
        gd_kappa=test_params["gd_kappa"],
        uav_task_sizes=simulation_data[3],
        uav_compute_cycles=simulation_data[4],
        gd_task_sizes=simulation_data[5],
        gd_compute_cycles=simulation_data[6],
        noise_power=test_params["noise_power"],
        transmit_power=test_params["transmit_power"],
        path_loss_exponent=test_params["path_loss_exponent"],
        fc=test_params["fc"],
        c=test_params["c"],
        l_los=test_params["l_los"],
        l_nlos=test_params["l_nlos"],
        constants=test_params["constants"],
        gd_selection_mode="random",
        ucb_c=test_params["ucb_c"],
    )
    
    print("Running simulation for 5 time steps...")
    for t in range(5):
        print(f"Time step {t}")
        env.next_step()
        
        # Get metrics
        metrics = env.get_metrics()
        
        # Print some key metrics
        print(f"  Active UAVs: {metrics['active_uavs']}")
        print(f"  Avg GD Utility: {metrics['avg_gd_utility']:.6f}")
        print(f"  Total Proposals: {metrics['total_proposals']}")
        print(f"  Acceptance Rate: {metrics['acceptance_rate']:.3f}")
        print(f"  Avg GD Energy Local: {metrics['avg_gd_energy_local']:.6f}")
        print(f"  Avg GD Time Local: {metrics['avg_gd_time_local']:.6f}")
        
        # Check if energy and time metrics are working
        if t == 4:  # Last time step
            print("\nFinal metrics check:")
            expected_metrics = [
                'avg_gd_utility', 'sum_gd_utility', 'avg_uav_utility', 'sum_uav_utility',
                'total_proposals', 'accepted_proposals', 'rejected_proposals', 
                'acceptance_rate', 'rejection_rate', 'proposal_rate',
                'avg_gd_energy_local', 'sum_gd_energy_local', 'avg_gd_energy_execution', 
                'sum_gd_energy_execution', 'avg_gd_energy_offload', 'sum_gd_energy_offload',
                'avg_gd_energy_static_offload', 'sum_gd_energy_static_offload',
                'avg_gd_energy_communication_offload', 'sum_gd_energy_communication_offload',
                'avg_gd_time_local', 'sum_gd_time_local', 'avg_gd_time_execution', 
                'sum_gd_time_execution', 'avg_gd_time_offload', 'sum_gd_time_offload',
                'avg_gd_time_computation_offload', 'avg_gd_time_communication_offload',
                'active_uavs', 'num_accepted_tasks'
            ]
            
            missing_metrics = []
            for metric in expected_metrics:
                if metric not in metrics:
                    missing_metrics.append(metric)
                else:
                    print(f"  ✓ {metric}: {metrics[metric]}")
            
            if missing_metrics:
                print(f"\n❌ Missing metrics: {missing_metrics}")
            else:
                print(f"\n✅ All {len(expected_metrics)} metrics are present and working!")

if __name__ == "__main__":
    test_metrics() 