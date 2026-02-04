import os
import csv
import argparse
from typing import Dict, List, Iterable, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Reuse styling and CSV loader from plot_results to ensure consistent labels/colors/markers
from plot_results import (
    load_results_from_csv,
    _color_for,  # type: ignore
    _marker_for,  # type: ignore
)


# -----------------------------
# Helpers
# -----------------------------
def _smooth_series(y: List[float], window: int = 300) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    if arr.size < window or window <= 1:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def _select_labels(all_labels: Iterable[str], selected: Iterable[str] | None) -> List[str]:
    all_list = list(all_labels)
    if not selected:
        # Default: select all labels except 'Local' for time-series plots
        return [l for l in all_list if l.strip().lower() != "local"]
    wanted = set(s.strip() for s in selected)
    # Preserve input order where possible; otherwise keep CSV order
    ordered: List[str] = []
    for s in selected:
        s_norm = s.strip()
        if s_norm in all_list and s_norm not in ordered:
            ordered.append(s_norm)
    return ordered


def _mean_ignore_nan(values: List[float]) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan")
    return float(np.nanmean(arr))


def _bar_positions(n: int, width: float = 0.8) -> np.ndarray:
    # Centered bars across n categories
    return np.arange(n)


def _plot_lines(ax, x_series: List[np.ndarray], labels: List[str], ylabel: str, title: str) -> None:
    for y, lab in zip(x_series, labels):
        marker = _marker_for(lab)
        ax.plot(
            y,
            label=lab,
            color=_color_for(lab),
            marker=marker if marker else None,
            markevery=max(1, len(y) // 20) if marker else None,
            linewidth=1.8,
            alpha=0.95,
        )
    ax.set_title(title)
    ax.set_xlabel("Time Steps")
    ax.set_ylabel(ylabel)
    ax.grid(True)


def _plot_bars(ax, values: List[float], labels: List[str], title: str, ylabel: str) -> None:
    x = _bar_positions(len(values))
    colors = [_color_for(l) for l in labels]
    ax.bar(x, values, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle=":", alpha=0.6)


def _labels_figure(labels: List[str], results_dir: str, filename: str = "final_selected_labels.pdf") -> None:
    # Exclude Local explicitly if present (defensive)
    labels = [l for l in labels if l.strip().lower() != "local"]
    if not labels:
        return

    n = len(labels)
    ncols = min(7, n)
    nrows = (n + ncols - 1) // ncols

    handles = []
    for lab in labels:
        marker = _marker_for(lab)
        handles.append(
            Line2D(
                [], [],
                color=_color_for(lab),
                marker=marker if marker else None,
                linestyle='-',
                linewidth=2.0,
                markersize=6,
                label=lab,
            )
        )

    # Fixed width as requested; height scaled by row count
    width = 5.787
    height = max(1.6, 0.9 * nrows)
    fig = plt.figure(figsize=(width, height))
    leg = fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc='center',
        ncol=ncols,
        frameon=True,
        handlelength=2.5,
        handletextpad=0.6,
        columnspacing=1.2,
        borderaxespad=0.0,
    )
    frame = leg.get_frame()
    frame.set_edgecolor('#D3D3D3')
    frame.set_linewidth(0.8)
    frame.set_facecolor('white')
    plt.axis('off')
    out_path = os.path.join(results_dir, filename)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


# -----------------------------
# Main plotting routine
# -----------------------------
def plot_final(
    results_dir: str,
    selected_strategies: List[str] | None,
    output_prefix: str = "final_",
) -> None:
    results = load_results_from_csv(results_dir)
    all_labels = list(results.keys())

    # Strategy selection for time-series comparisons
    sel_labels = _select_labels(all_labels, selected_strategies)
    # Create a legend-only figure for the selected strategies (excluding Local)
    _labels_figure(sel_labels, results_dir, filename=f"{output_prefix}selected_labels.pdf")

    # Collect summary of averages to report and save
    summary_rows = []  # (figure, metric, strategy, average)

    # Figure 1: Average GD Utility over time
    fig = plt.figure(figsize=(5.787, 3.3))
    ax = fig.add_subplot(1, 1, 1)
    y_series = []
    pl_labels = []
    for lab in sel_labels:
        if "avg_gd_utility" in results.get(lab, {}):
            y_series.append(_smooth_series(results[lab]["avg_gd_utility"]))
            pl_labels.append(lab)
            avg_val = _mean_ignore_nan(results[lab]["avg_gd_utility"])
            summary_rows.append(("Figure 1", "avg_gd_utility", lab, avg_val))
    _plot_lines(ax, y_series, pl_labels, ylabel="Utility", title="Average GD Utility")
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, f"{output_prefix}avg_gd_utility.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Average UAV Utility over time
    fig = plt.figure(figsize=(5.787, 3.3))
    ax = fig.add_subplot(1, 1, 1)
    y_series = []
    pl_labels = []
    for lab in sel_labels:
        if "avg_uav_utility" in results.get(lab, {}):
            y_series.append(_smooth_series(results[lab]["avg_uav_utility"]))
            pl_labels.append(lab)
            avg_val = _mean_ignore_nan(results[lab]["avg_uav_utility"])
            summary_rows.append(("Figure 2", "avg_uav_utility", lab, avg_val))
    _plot_lines(ax, y_series, pl_labels, ylabel="Utility", title="Average UAV Utility")
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, f"{output_prefix}avg_uav_utility.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Proposals timeseries (2 subplots side by side)
    fig, axes = plt.subplots(1, 2, figsize=(5.787, 2.6), sharex=False)
    # 3.1 Total proposals
    y_series = []
    pl_labels = []
    for lab in sel_labels:
        if "total_proposals" in results.get(lab, {}):
            y_series.append(_smooth_series(results[lab]["total_proposals"]))
            pl_labels.append(lab)
            avg_val = _mean_ignore_nan(results[lab]["total_proposals"])
            summary_rows.append(("Figure 3", "total_proposals", lab, avg_val))
    _plot_lines(axes[0], y_series, pl_labels, ylabel="Count", title="Total Proposals")
    # 3.2 Accepted proposals
    y_series = []
    pl_labels = []
    for lab in sel_labels:
        if "accepted_proposals" in results.get(lab, {}):
            y_series.append(_smooth_series(results[lab]["accepted_proposals"]))
            pl_labels.append(lab)
            avg_val = _mean_ignore_nan(results[lab]["accepted_proposals"])
            summary_rows.append(("Figure 3", "accepted_proposals", lab, avg_val))
    _plot_lines(axes[1], y_series, pl_labels, ylabel="Count", title="Accepted Proposals")
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, f"{output_prefix}proposals_timeseries.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Proposal rates (averaged over time) as bar plots
    fig, axes = plt.subplots(1, 3, figsize=(5.787, 2.4))
    # 4.1 Average proposal rate
    vals = []
    lbls = []
    for lab in sel_labels:
        if "proposal_rate" in results.get(lab, {}):
            vals.append(_mean_ignore_nan(results[lab]["proposal_rate"]))
            lbls.append(lab)
    _plot_bars(axes[0], vals, lbls, title="Avg Proposal Rate", ylabel="Rate")
    for lab, v in zip(lbls, vals):
        summary_rows.append(("Figure 4", "proposal_rate", lab, float(v)))
    # 4.2 Average accepted proposal rate
    vals = []
    lbls = []
    for lab in sel_labels:
        if "acceptance_rate" in results.get(lab, {}):
            vals.append(_mean_ignore_nan(results[lab]["acceptance_rate"]))
            lbls.append(lab)
    _plot_bars(axes[1], vals, lbls, title="Avg Acceptance Rate", ylabel="Rate")
    for lab, v in zip(lbls, vals):
        summary_rows.append(("Figure 4", "acceptance_rate", lab, float(v)))
    # 4.3 Average rejected proposal rate
    vals = []
    lbls = []
    for lab in sel_labels:
        if "rejection_rate" in results.get(lab, {}):
            vals.append(_mean_ignore_nan(results[lab]["rejection_rate"]))
            lbls.append(lab)
    _plot_bars(axes[2], vals, lbls, title="Avg Rejection Rate", ylabel="Rate")
    for lab, v in zip(lbls, vals):
        summary_rows.append(("Figure 4", "rejection_rate", lab, float(v)))
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, f"{output_prefix}proposal_rates_bar.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Execution energy/time (averaged) bar plots with Local included
    # Always include 'Local' label if available
    local_label = None
    for l in results.keys():
        if l.strip().lower() == "local":
            local_label = l
            break

    fig, axes = plt.subplots(1, 2, figsize=(5.787, 2.4))
    # Build the set of labels for this figure: selected + Local (if not already)
    fig5_labels = list(sel_labels)
    if local_label and local_label not in fig5_labels:
        fig5_labels.append(local_label)

    # 5.1 Avg execution energy
    vals = []
    lbls = []
    for lab in fig5_labels:
        if "avg_gd_energy_execution" in results.get(lab, {}):
            vals.append(_mean_ignore_nan(results[lab]["avg_gd_energy_execution"]))
            lbls.append(lab)
    _plot_bars(axes[0], vals, lbls, title="Avg Execution Energy", ylabel="Energy (J)")
    for lab, v in zip(lbls, vals):
        summary_rows.append(("Figure 5", "avg_gd_energy_execution", lab, float(v)))

    # 5.2 Avg execution time
    vals = []
    lbls = []
    for lab in fig5_labels:
        if "avg_gd_time_execution" in results.get(lab, {}):
            vals.append(_mean_ignore_nan(results[lab]["avg_gd_time_execution"]))
            lbls.append(lab)
    _plot_bars(axes[1], vals, lbls, title="Avg Execution Time", ylabel="Time (s)")
    for lab, v in zip(lbls, vals):
        summary_rows.append(("Figure 5", "avg_gd_time_execution", lab, float(v)))

    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, f"{output_prefix}execution_energy_time_bar.pdf"), bbox_inches="tight")
    plt.close(fig)

    # Save averages to CSV and print a short summary
    out_csv = os.path.join(results_dir, f"{output_prefix}averages.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "metric", "strategy", "average"])
        for row in summary_rows:
            w.writerow(row)

    # Console summary
    print("Averages per figure/metric (also saved to:", out_csv, ")")
    for fig_name in ["Figure 1", "Figure 2", "Figure 3", "Figure 4", "Figure 5"]:
        entries = [r for r in summary_rows if r[0] == fig_name]
        if not entries:
            continue
        print(fig_name + ":")
        # Group by metric
        metrics = {}
        for _, met, lab, val in entries:
            metrics.setdefault(met, []).append((lab, val))
        for met, items in metrics.items():
            print("  -", met, ":", ", ".join(f"{lab}={val:.4g}" for lab, val in items))


def main():
    parser = argparse.ArgumentParser(description="Create final plots for selected strategies.")
    parser.add_argument(
        "--dir",
        dest="results_dir",
        default="simulation_results",
        help="Directory with simulation_results_*.csv files",
    )
    parser.add_argument(
        "--select",
        dest="select",
        nargs="*",
        default=None,
        help=(
            "List of strategy labels to include (default: all except 'Local' for time-series). "
            "Example: --select UCB EG TS"
        ),
    )
    parser.add_argument(
        "--prefix",
        dest="prefix",
        default="final_",
        help="Filename prefix for generated figures",
    )

    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    plot_final(args.results_dir, args.select, args.prefix)


if __name__ == "__main__":
    main()
