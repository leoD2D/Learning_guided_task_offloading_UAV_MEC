import os
import pandas as pd
import matplotlib.pyplot as plt
from plot_results import _color_for, _marker_for, _smooth_series


def main():
    csv_path = os.path.join(
        "simulation_results", "longtime_comparison", "longtime_avg_gd_utility_100000steps_30runs.csv"
    )
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "time_step" not in df.columns:
        raise ValueError("CSV must contain a 'time_step' column")

    value_cols = [c for c in df.columns if c != "time_step"]
    if not value_cols:
        raise ValueError("CSV must contain at least one value column besides 'time_step'")

    # Smooth with the same helper used in longtime_run.py, window=3000
    window = 10000

    # Plot with same styling (colors/markers/figsize) as longtime_run
    plt.figure(figsize=(5.787, 3.436))
    for col in value_cols:
        y = df[col].tolist()
        ys = _smooth_series(y, window=window)
        label = col
        marker = _marker_for(label)
        plt.plot(
            ys,
            label=label,
            color=_color_for(label),
            marker=marker if marker else None,
            markevery=max(1, len(ys)//25) if marker else None,
            linewidth=1.8,
            alpha=0.95,
        )

    plt.title("Avg. GD Utility over Time (Long-time)")
    plt.xlabel("Time Steps")
    plt.ylabel("Utility")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    out_dir = os.path.dirname(csv_path)
    out_pdf = os.path.join(out_dir, "longtime_avg_gd_utility_100000steps_30runs_smoothed_w10000.pdf")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
