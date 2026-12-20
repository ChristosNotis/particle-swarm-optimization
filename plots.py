import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# Project directories
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"

PLOTS_DIR.mkdir(exist_ok=True)


# Consistent colors across all plots
COLORS = {
    "Original PSO": "#2563EB",
    "Fixed Inertia PSO": "#EA580C",
    "Linear Decreasing PSO": "#059669"
}

LINE_STYLES = {
    "Original PSO": "-",
    "Fixed Inertia PSO": "--",
    "Linear Decreasing PSO": "-."
}


# General plot configuration
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "legend.fontsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False
})


# Load convergence history
def load_convergence_history():

    file_path = RESULTS_DIR / "convergence_history.csv"

    with open(file_path, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


# Plot median convergence curves
def plot_convergence():

    data = load_convergence_history()

    fig, ax = plt.subplots(figsize=(12, 7))

    iterations = np.arange(101)

    for algorithm, color in COLORS.items():

        runs = [
            row for row in data
            if row["Algorithm"] == algorithm
        ]

        histories = np.array([
            [float(row[f"Iteration_{i}"]) for i in iterations]
            for row in runs
        ])

        # Median MSE across all runs
        median_mse = np.median(histories, axis=0)

        ax.plot(
            iterations,
            median_mse,
            label=algorithm,
            color=color,
            linestyle=LINE_STYLES[algorithm],
            linewidth=2.8
        )

    # Target error threshold
    ax.axhline(
        y=0.05,
        color="#64748B",
        linestyle=":",
        linewidth=2,
        label="Target MSE = 0.05"
    )

    ax.set_title(
        "PSO Convergence on the XOR Problem",
        pad=20,
        fontweight="bold"
    )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Median Best MSE (Log Scale)")

    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 10))

    ax.grid(
        True,
        which="major",
        linestyle="--",
        alpha=0.3
    )

    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.95
    )

    fig.tight_layout()

    # Export high-resolution figure
    fig.savefig(
        PLOTS_DIR / "01_convergence_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print("Convergence plot saved successfully.")


# Compare iterations required to reach the target MSE
def plot_iterations_boxplot():

    file_path = RESULTS_DIR / "experiment_results.csv"

    with open(file_path, "r", encoding="utf-8") as file:
        data = list(csv.DictReader(file))

    iterations = []
    labels = []

    for algorithm in COLORS:

        # Include only successful runs
        values = [
            int(row["First_Iteration"])
            for row in data
            if row["Algorithm"] == algorithm
            and row["Success"] == "True"
        ]

        iterations.append(values)
        labels.append(f"{algorithm}\n(n = {len(values)})")

    fig, ax = plt.subplots(figsize=(12, 7))

    boxplot = ax.boxplot(
        iterations,
        tick_labels=labels,
        patch_artist=True,
        widths=0.5,
        showmeans=True,
        medianprops=dict(color="#111827", linewidth=2.5),
        meanprops=dict(
            marker="D",
            markerfacecolor="white",
            markeredgecolor="#111827",
            markersize=8
        ),
        whiskerprops=dict(linewidth=1.5),
        capprops=dict(linewidth=1.5),
        flierprops=dict(
            marker="o",
            markerfacecolor="#64748B",
            markeredgecolor="#64748B",
            markersize=5,
            alpha=0.7
        )
    )

    # Apply consistent algorithm colors
    for box, color in zip(boxplot["boxes"], COLORS.values()):
        box.set_facecolor(color)
        box.set_alpha(0.7)

    ax.set_title(
        "PSO Convergence Speed Comparison",
        pad=20,
        fontweight="bold"
    )

    ax.set_ylabel("Iterations to Reach MSE < 0.05")
    ax.set_xlabel("PSO Variant", labelpad=15)
    ax.set_ylim(bottom=0)

    ax.grid(
        True,
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    # Mean and median legend
    ax.legend(
        [boxplot["means"][0], boxplot["medians"][0]],
        ["Mean", "Median"],
        loc="upper right"
    )

    fig.tight_layout()

    # Export high-resolution figure
    fig.savefig(
        PLOTS_DIR / "02_iterations_boxplot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print("Iterations boxplot saved successfully.")

if __name__ == "__main__":
    plot_convergence()
    plot_iterations_boxplot()