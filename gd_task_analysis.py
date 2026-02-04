import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from generators import generate_simulation_data, generate_gd_tasks

# Parameters (from main.py)
num_gds = 100000
gd_task_size_mean = 1e6
gd_task_size_std = 1e5
gd_task_size_min = 2e5
gd_task_size_max = 2e6
gd_compute_cycles_mean = 4000
gd_compute_cycles_std = 400
gd_compute_cycles_min = 800
gd_compute_cycles_max = 8000
gd_cpu_freq = 0.5e9  # Hz
gd_kappa = 1e-28
gd_static_power = 0.05  # W

gd_task_types = True
gd_task_type_one_size = 12e6
gd_task_type_two_size = 6e6
gd_task_type_three_size = 3e6
gd_task_type_compute_cycles_mean = 1000
gd_task_type_compute_cycles_std = 200
gd_task_type_compute_cycles_min = 500
gd_task_type_compute_cycles_max = 2000
# --- With Task Types ---
gd_task_sizes_types, gd_compute_cycles_types = generate_gd_tasks(
    num_gds,
    gd_task_size_mean, gd_task_size_std, gd_task_size_min, gd_task_size_max,
    gd_compute_cycles_mean, gd_compute_cycles_std, gd_compute_cycles_min, gd_compute_cycles_max,
    gd_task_types, gd_task_type_one_size, gd_task_type_two_size, gd_task_type_three_size,
    gd_task_type_compute_cycles_mean, gd_task_type_compute_cycles_std, gd_task_type_compute_cycles_min,
    gd_task_type_compute_cycles_max
)

local_times_types = (gd_compute_cycles_types * gd_task_sizes_types) / gd_cpu_freq
energy_computation_types = gd_kappa * (gd_cpu_freq ** 2) * gd_task_sizes_types * gd_compute_cycles_types
energy_static_types = gd_static_power * local_times_types
local_energies_types = energy_computation_types + energy_static_types

# --- Without Task Types ---
gd_task_types = False  # Disable task types
gd_task_sizes_no_types, gd_compute_cycles_no_types = generate_gd_tasks(
    num_gds,
    gd_task_size_mean, gd_task_size_std, gd_task_size_min, gd_task_size_max,
    gd_compute_cycles_mean, gd_compute_cycles_std, gd_compute_cycles_min, gd_compute_cycles_max,
    gd_task_types, gd_task_type_one_size, gd_task_type_two_size, gd_task_type_three_size,
    gd_task_type_compute_cycles_mean, gd_task_type_compute_cycles_std, gd_task_type_compute_cycles_min,
    gd_task_type_compute_cycles_max
)

local_times_no_types = (gd_compute_cycles_no_types * gd_task_sizes_no_types) / gd_cpu_freq
energy_computation_no_types = gd_kappa * (gd_cpu_freq ** 2) * gd_task_sizes_no_types * gd_compute_cycles_no_types
energy_static_no_types = gd_static_power * local_times_no_types
local_energies_no_types = energy_computation_no_types + energy_static_no_types

# --- Plotting ---
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
sns.histplot(local_times_types, bins=30, kde=True, color='blue', label='With Task Types', stat='density', alpha=0.5)
sns.histplot(local_times_no_types, bins=30, kde=True, color='orange', label='Without Task Types', stat='density', alpha=0.5)
plt.title('Local Execution Time Distribution')
plt.xlabel('Local Execution Time (s)')
plt.ylabel('Density')
plt.legend()

plt.subplot(1, 2, 2)
sns.histplot(local_energies_types, bins=30, kde=True, color='blue', label='With Task Types', stat='density', alpha=0.5)
sns.histplot(local_energies_no_types, bins=30, kde=True, color='orange', label='Without Task Types', stat='density', alpha=0.5)
plt.title('Local Energy Consumption Distribution')
plt.xlabel('Local Energy (J)')
plt.ylabel('Density')
plt.legend()

plt.tight_layout()
plt.savefig('gd_task_types_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nComparison plot saved as 'gd_task_types_comparison.png'")

# Print summary statistics
print(f"Generated {num_gds} GD tasks")
print(f"\nLocal Execution Time Statistics:")
print(f"  Mean: {np.mean(local_times):.6f} seconds")
print(f"  Std: {np.std(local_times):.6f} seconds")
print(f"  Min: {np.min(local_times):.6f} seconds")
print(f"  Max: {np.max(local_times):.6f} seconds")

print(f"\nLocal Energy Consumption Statistics:")
print(f"  Mean: {np.mean(local_energies):.6f} Joules")
print(f"  Std: {np.std(local_energies):.6f} Joules")
print(f"  Min: {np.min(local_energies):.6f} Joules")
print(f"  Max: {np.max(local_energies):.6f} Joules")

# Plot distributions
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.histplot(local_times, bins=30, kde=True, color='skyblue', alpha=0.7)
plt.title('Distribution of Local Execution Time', fontsize=14, fontweight='bold')
plt.xlabel('Local Execution Time (s)', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
sns.histplot(local_energies, bins=30, kde=True, color='lightcoral', alpha=0.7)
plt.title('Distribution of Local Energy Consumption', fontsize=14, fontweight='bold')
plt.xlabel('Local Energy (J)', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Save the plot
plt.savefig('gd_task_analysis_results.png', dpi=300, bbox_inches='tight')
print(f"\nPlot saved as 'gd_task_analysis_results.png'")