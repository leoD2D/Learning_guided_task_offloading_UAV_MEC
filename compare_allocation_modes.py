"""
Small-world allocation-mode comparison.

Goal: Compare UAV resource allocation modes ('equal', 'proportional', 'optimal')
in a small scenario with 10 GDs in a 200x200 m area, a single UAV, and one
time step. GDs select the closest UAV and the UAV accepts a set of GDs using
its allocation strategy. Repeat 10 times with different environments and plot
the average UAV utility per mode as a bar chart.
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt

from environment import Environment
from generators import generate_simulation_data
from main import HYPERPARAMETERS, HYPERMODES, DEBUGMODES


def ensure_dir(path: str) -> str:
    if not os.path.exists(path):
        os.makedirs(path)
    return path


def build_small_params() -> tuple[dict, dict]:
    params = HYPERPARAMETERS.copy()
    params.update(
        {
            "num_gds": 4,
            "num_uavs": 1,
            "area_size": (200, 200),
            "time_steps": 1,
        }
    )

    modes = HYPERMODES.copy()
    modes.update(
        {
            # Ensure the single UAV is online at the time step
            "uav_offline_mode": False,
            # Trajectories irrelevant for 1 step; keep simple/static
            "uav_movement_mode": "static",
            "gd_movement_mode": "static",
            # Task profiles don't matter for one step
            "uav_task_changing": False,
        }
    )
    return params, modes


def run_single_step(avg_params: dict, allocation_mode: str, simulation_data) -> tuple[float, int]:
    # Use the same pre-generated environment data for fair comparison across modes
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
        num_gds=avg_params["num_gds"],
        num_uavs=avg_params["num_uavs"],
        uav_bandwidth=uav_bandwidth,
        uav_cpu_freq=avg_params["uav_cpu_freq"],
        uav_task_sizes=uav_task_sizes,
        uav_compute_cycles=uav_compute_cycles,
        uav_tau=avg_params["uav_tau"],
        gd_cpu_freq=avg_params["gd_cpu_freq"],
        gd_task_sizes=gd_task_sizes,
        gd_compute_cycles=gd_compute_cycles,
        noise_power=avg_params["noise_power"],
        transmit_power=avg_params["transmit_power"],
        gd_static_power=avg_params["gd_static_power"],
        gd_kappa=avg_params["gd_kappa"],
        path_loss_exponent=avg_params["path_loss_exponent"],
        fc=avg_params["fc"],
        c=avg_params["c"],
        l_los=avg_params["l_los"],
        l_nlos=avg_params["l_nlos"],
        constants=avg_params["constants"],
        uav_positions=uav_positions,
        gd_positions=gd_positions,
        uav_states=uav_states,
        gd_selection_mode="closest",
        ucb_c=avg_params["ucb_c"],
        use_discounted=True,
        discount_beta=avg_params.get("discount_beta", 0.10),
        resource_allocation_mode=allocation_mode,
        debug_modes=DEBUGMODES,
    )

    env.next_step()
    metrics = env.get_metrics()
    # single UAV => avg == sum for UAV utility
    return float(metrics["avg_uav_utility"]), int(metrics["accepted_proposals"])


def plot_bar(results: dict[str, list[float]], out_dir: str) -> None:
    ensure_dir(out_dir)
    modes = list(results.keys())
    means = [np.mean(results[m]) for m in modes]
    stds = [np.std(results[m]) for m in modes]

    plt.figure(figsize=(6, 4))
    x = np.arange(len(modes))
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    plt.bar(x, means, yerr=stds, color=colors[: len(modes)], capsize=4)
    plt.xticks(x, modes)
    plt.ylabel("Average UAV Utility")
    runs_count = max((len(v) for v in results.values()), default=0)
    plt.title(f"Allocation Modes ({runs_count} runs, small world)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(os.path.join(out_dir, "allocation_modes_smallworld_bar.png"), dpi=150)
    plt.savefig(os.path.join(out_dir, "allocation_modes_smallworld_bar.pdf"))
    plt.close()


def save_csv(results: dict[str, list[float]], out_dir: str) -> None:
    ensure_dir(out_dir)
    path = os.path.join(out_dir, "allocation_modes_smallworld_results.csv")
    modes = list(results.keys())
    # Rows: run index -> per-mode utility
    max_len = max(len(v) for v in results.values())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Run"] + modes)
        for i in range(max_len):
            row = [i]
            for m in modes:
                vals = results[m]
                row.append(vals[i] if i < len(vals) else "")
            w.writerow(row)


def plot_bar_accepted(accepted: dict[str, list[int]], out_dir: str) -> None:
    ensure_dir(out_dir)
    modes = list(accepted.keys())
    means = [np.mean(accepted[m]) for m in modes]
    stds = [np.std(accepted[m]) for m in modes]

    plt.figure(figsize=(6, 4))
    x = np.arange(len(modes))
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    plt.bar(x, means, yerr=stds, color=colors[: len(modes)], capsize=4)
    plt.xticks(x, modes)
    plt.ylabel("Average Accepted Tasks")
    runs_count = max((len(v) for v in accepted.values()), default=0)
    plt.title(f"Accepted Tasks ({runs_count} runs, small world)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(os.path.join(out_dir, "allocation_modes_smallworld_accepted_bar.png"), dpi=150)
    plt.savefig(os.path.join(out_dir, "allocation_modes_smallworld_accepted_bar.pdf"))
    plt.close()


def save_csv_accepted(accepted: dict[str, list[int]], out_dir: str) -> None:
    ensure_dir(out_dir)
    path = os.path.join(out_dir, "allocation_modes_smallworld_accepted_results.csv")
    modes = list(accepted.keys())
    max_len = max(len(v) for v in accepted.values())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Run"] + modes)
        for i in range(max_len):
            row = [i]
            for m in modes:
                vals = accepted[m]
                row.append(vals[i] if i < len(vals) else "")
            w.writerow(row)


def main():
    params, modes = build_small_params()

    allocation_modes = ["equal", "proportional", "optimal"]
    num_runs = 10

    results = {m: [] for m in allocation_modes}
    accepted = {m: [] for m in allocation_modes}

    for run_i in range(num_runs):
        print(f"Environment {run_i + 1}/{num_runs}")
        # Generate one environment per run and reuse for all allocation modes
        simulation_data = generate_simulation_data(modes, params)
        for mode in allocation_modes:
            util, acc = run_single_step(params, allocation_mode=mode, simulation_data=simulation_data)
            results[mode].append(util)
            accepted[mode].append(acc)

    out_dir = ensure_dir(os.path.join("simulation_results", "allocation_smallworld"))
    save_csv(results, out_dir)
    plot_bar(results, out_dir)
    plot_bar_accepted(accepted, out_dir)

    means = {m: float(np.mean(v)) for m, v in results.items()}
    acc_means = {m: float(np.mean(v)) for m, v in accepted.items()}
    print(f"Average UAV utility over {num_runs} runs:")
    for m in allocation_modes:
        print(f"  {m}: {means[m]:.6f}")
    print(f"Average accepted tasks over {num_runs} runs:")
    for m in allocation_modes:
        print(f"  {m}: {acc_means[m]:.2f}")
    print(f"Saved results and plots to {out_dir}")


if __name__ == "__main__":
    main()
