import os
import numpy as np
import matplotlib.pyplot as plt

from main import HYPERPARAMETERS, HYPERMODES
from generators import generate_gd_grouping_trajectories_with_centers


def ensure_dir(path: str) -> str:
    if not os.path.exists(path):
        os.makedirs(path)
    return path


def plot_gd_grouping_snapshot(
    time_steps: int = 2001,
    num_trace_gds: int = 3,
    trace_indices: list[int] | None = None,
    out_dir: str = os.path.join("simulation_results", "gd_movement"),
    out_name: str = "gd_grouping_snapshots.png",
):
    """
    Generate GD trajectories with 'grouping' movement and create two snapshots:
      - t=0: initial positions of all GDs.
      - t=2000: positions of all GDs with traces for a small subset of GDs.

    Only movement is considered; no matching/utilities are simulated here.
    """
    # Prepare modes/params focused on movement generation
    modes = HYPERMODES.copy()
    modes["gd_movement_mode"] = "grouping"

    params = HYPERPARAMETERS.copy()
    params["time_steps"] = max(2001, int(time_steps))  # need index 2000
    params["num_gds"] = 60  # enforce 60 GDs as requested

    # Directly generate GD grouping trajectories (movement only) and centers
    gd_positions, centers = generate_gd_grouping_trajectories_with_centers(
        num_gds=params["num_gds"],
        time_steps=params["time_steps"],
        area_size=params["area_size"],
        gd_height=params["gd_height"],
        step_size=params.get("gd_step_size", 1.0),
        num_centers=params.get("gd_group_num_centers", 3),
        cluster_spread=params.get("gd_cluster_spread", 50.0),
    )

    # gd_positions: (T, K, 3)
    T, K, _ = gd_positions.shape
    assert K == 60, f"Expected 60 GDs, got {K}"
    assert T > 2000, "time_steps must be >= 2001 to snapshot t=2000"

    # Decide which GDs to trace
    if trace_indices is None:
        rng = np.random.default_rng(42)  # stable pick of indices only
        trace_indices = sorted(rng.choice(K, size=min(num_trace_gds, K), replace=False).tolist())

    # Area limits
    width, height = params["area_size"]

    # Build figure with two panels
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Snapshot at t=0
    ax0 = axes[0]
    xy0 = gd_positions[0, :, :2]
    base_color = "#7f7f7f"  # consistent color for non-traced GDs
    ax0.scatter(xy0[:, 0], xy0[:, 1], s=20, c=base_color, label="GDs (t=0)")
    # Mark centers with red crosses
    ax0.scatter(centers[:, 0], centers[:, 1], marker='x', s=80, c='red', label='Centers')
    ax0.set_title("GD Positions (t=0)")
    ax0.set_xlim(0, width)
    ax0.set_ylim(0, height)
    ax0.set_xlabel("x [m]")
    ax0.set_ylabel("y [m]")
    ax0.grid(True, alpha=0.3)

    # Snapshot at t=2000 with traces
    ax1 = axes[1]
    xyT = gd_positions[2000, :, :2]
    # Plot all GDs in the same base color for consistency with t=0
    ax1.scatter(xyT[:, 0], xyT[:, 1], s=20, c=base_color, label="GDs (t=2000)")
    # Mark centers with red crosses
    ax1.scatter(centers[:, 0], centers[:, 1], marker='x', s=80, c='red', label='Centers')

    colors = plt.cm.tab10.colors
    for j, idx in enumerate(trace_indices):
        traj_xy = gd_positions[:2001, idx, :2]
        c = colors[j % len(colors)]
        ax1.plot(traj_xy[:, 0], traj_xy[:, 1], color=c, linewidth=1.5, label=f"GD {idx} trace")
        ax1.scatter(traj_xy[0, 0], traj_xy[0, 1], color=c, marker="o", s=30)
        ax1.scatter(traj_xy[-1, 0], traj_xy[-1, 1], color=c, marker="x", s=40)

    ax1.set_title("GD Postions and Traces (t=2000) ")
    ax1.set_xlim(0, width)
    ax1.set_ylim(0, height)
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.grid(True, alpha=0.3)
    # Keep legend compact
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.8)

    plt.tight_layout()

    # Save
    out_dir = ensure_dir(out_dir)
    out_path = os.path.join(out_dir, out_name)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    out_file = plot_gd_grouping_snapshot()
    print(f"Saved GD grouping snapshots to: {out_file}")
