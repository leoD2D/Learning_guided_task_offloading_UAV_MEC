# tau_analysis.py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from generators import generate_simulation_data

def calculate_f_available(uav_task_size, uav_compute_cycles, uav_tau, uav_cpu_freq):
    """
    Calculate the available frequency for GD task offloading.
    
    Args:
        uav_task_size (float): UAV's task size in bits
        uav_compute_cycles (float): UAV's compute cycles per bit
        uav_tau (float): Maximum time allowed for UAV to finish its own task [seconds]
        uav_cpu_freq (float): Maximum CPU frequency of UAVs (in Hz)
    
    Returns:
        float: Available frequency for GD tasks
    """
    # Calculate required sensing frequency
    f_s = (uav_task_size * uav_compute_cycles) / uav_tau
    
    # If required frequency exceeds available, no frequency is available for GDs
    if f_s > uav_cpu_freq:
        f_available = 0
    else:
        f_available = uav_cpu_freq - f_s
    
    return f_available

def analyze_tau_impact():
    """
    Analyze the impact of uav_tau on available frequency for GD task offloading.
    """
    # Parameters from main.py
    uav_cpu_freq = 20e9  # Max CPU frequency of UAVs (in Hz)
    uav_task_size_fixed = 10e6  # Fixed task size of UAVs (in bits)
    uav_compute_cycles_mean = 4000  # Mean compute cycles per bit
    uav_compute_cycles_std = 1500  # Increased standard deviation for more spread
    uav_compute_cycles_min = 800
    uav_compute_cycles_max = 8000
    
    # Tau values to analyze
    tau_values = [2, 3 , 4 , 5, 6]
    
    # Generate 1000 UAV tasks
    num_tasks = 1000
    
    # Generate fixed task sizes and varying compute cycles
    uav_task_sizes = np.full(num_tasks, uav_task_size_fixed)
    
    #uav_compute_cycles = np.random.normal(uav_compute_cycles_mean, uav_compute_cycles_std, num_tasks)
    #uav_compute_cycles = np.clip(uav_compute_cycles, uav_compute_cycles_min, uav_compute_cycles_max)
    
    uav_compute_cycles = np.random.uniform(uav_compute_cycles_min, uav_compute_cycles_max, num_tasks)

    # Calculate f_available for each tau value
    results = {}
    
    for tau in tau_values:
        f_available_list = []
        f_s_list = []
        
        for i in range(num_tasks):
            f_s = (uav_task_sizes[i] * uav_compute_cycles[i]) / tau
            f_available = calculate_f_available(
                uav_task_sizes[i], 
                uav_compute_cycles[i], 
                tau, 
                uav_cpu_freq
            )
            
            f_s_list.append(f_s)
            f_available_list.append(f_available)
        
        results[tau] = {
            'f_available': np.array(f_available_list),
            'f_s': np.array(f_s_list),
            'task_sizes': uav_task_sizes,
            'compute_cycles': uav_compute_cycles
        }
    
    return results

def plot_tau_analysis(results):
    """
    Create plots to visualize the impact of tau on available frequency.
    """
    tau_values = list(results.keys())
    
    # Set up the plotting style
    try:
        plt.style.use('seaborn-v0_8')
    except:
        plt.style.use('default')
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Color palette
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFA07A']
    
    # Plot 1: Box plot of f_available
    ax1 = axes[0]
    f_available_data = [results[tau]['f_available'] for tau in tau_values]
    box_plot = ax1.boxplot(f_available_data, tick_labels=[f'τ = {tau}s' for tau in tau_values], 
                          patch_artist=True)
    
    # Color the boxes
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax1.set_ylabel('Available Frequency (Hz)')
    ax1.set_title('Box Plot of Available Frequency')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Percentage of UAVs with zero available frequency
    ax2 = axes[1]
    zero_freq_percentages = []
    for tau in tau_values:
        zero_count = np.sum(results[tau]['f_available'] == 0)
        percentage = (zero_count / len(results[tau]['f_available'])) * 100
        zero_freq_percentages.append(percentage)
    
    bars = ax2.bar(tau_values, zero_freq_percentages, color=colors[:len(tau_values)], alpha=0.7)
    ax2.set_xlabel('τ (seconds)')
    ax2.set_ylabel('Percentage of UAVs with Zero Available Frequency (%)')
    ax2.set_title('Percentage of UAVs Unable to Serve GD Tasks')
    ax2.grid(True, alpha=0.3)
    
    # Add percentage labels on bars
    for bar, percentage in zip(bars, zero_freq_percentages):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{percentage:.1f}%', ha='center', va='bottom')
    
    # Plot 3: Scatter plot of task complexity vs f_available
    ax3 = axes[2]
    for i, tau in enumerate(tau_values):
        task_complexity = results[tau]['task_sizes'] * results[tau]['compute_cycles']
        f_available = results[tau]['f_available']
        ax3.scatter(task_complexity, f_available, alpha=0.6, 
                   label=f'τ = {tau}s', color=colors[i], s=20)
    
    ax3.set_xlabel('Task Load (bits × cycles/bit)')
    ax3.set_ylabel('Available Frequency (Hz)')
    ax3.set_title('Task Load vs Available Frequency')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('tau_analysis_results.pdf', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

def print_statistics(results):
    """
    Print statistical summary of the analysis.
    """
    print("=" * 60)
    print("TAU ANALYSIS STATISTICS")
    print("=" * 60)
    
    for tau in results.keys():
        f_available = results[tau]['f_available']
        f_s = results[tau]['f_s']
        
        print(f"\nτ = {tau} seconds:")
        print(f"  Mean available frequency: {np.mean(f_available):.2e} Hz")
        print(f"  Median available frequency: {np.median(f_available):.2e} Hz")
        print(f"  Std available frequency: {np.std(f_available):.2e} Hz")
        print(f"  Min available frequency: {np.min(f_available):.2e} Hz")
        print(f"  Max available frequency: {np.max(f_available):.2e} Hz")
        print(f"  UAVs with zero available frequency: {np.sum(f_available == 0)} ({np.sum(f_available == 0)/len(f_available)*100:.1f}%)")
        print(f"  Mean required sensing frequency: {np.mean(f_s):.2e} Hz")
        print(f"  Max required sensing frequency: {np.max(f_s):.2e} Hz")

def main():
    """
    Main function to run the tau analysis.
    """
    print("Starting tau analysis...")
    
    # Run the analysis
    results = analyze_tau_impact()
    
    # Print statistics
    print_statistics(results)
    
    # Create plots
    print("\nCreating plots...")
    plot_tau_analysis(results)
    
    print("\nAnalysis completed! Results saved to 'tau_analysis_results.pdf'")

if __name__ == "__main__":
    main() 