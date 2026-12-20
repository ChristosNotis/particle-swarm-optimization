import csv
import numpy as np
from pathlib import Path


# Load experimental results
def load_results():

    file_path = Path(__file__).resolve().parent / "results" / "experiment_results.csv"

    with open(file_path, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


# Calculate descriptive statistics
def calculate_statistics(results, algorithm):

    runs = [r for r in results if r["Algorithm"] == algorithm]

    successful_runs = [r for r in runs if r["Success"] == "True"]

    # Iterations required to reach the target
    iterations = np.array([
        int(r["First_Iteration"]) for r in successful_runs
    ])

    # Evaluations until success or budget exhaustion
    evaluations = np.array([
        int(r["Evaluations"]) for r in runs
    ])

    # Final MSE after 100 iterations
    final_mse = np.array([
        float(r["Final_MSE"]) for r in runs
    ])

    return {
        "Algorithm": algorithm,
        "Total Runs": len(runs),
        "Successful Runs": len(successful_runs),
        "Failed Runs": len(runs) - len(successful_runs),
        "Success Rate": len(successful_runs) / len(runs) * 100,
        "Mean Iterations": np.mean(iterations),
        "Median Iterations": np.median(iterations),
        "Std Iterations": np.std(iterations, ddof=1),
        "Min Iterations": np.min(iterations),
        "Max Iterations": np.max(iterations),
        "Mean Evaluations": np.mean(evaluations),
        "Mean Final MSE": np.mean(final_mse),
        "Median Final MSE": np.median(final_mse),
        "Std Final MSE": np.std(final_mse, ddof=1),
        "Best Final MSE": np.min(final_mse),
        "Worst Final MSE": np.max(final_mse)
    }


# Display statistical results
def print_statistics(stats):

    print("=" * 60)
    print(f"Algorithm: {stats['Algorithm']}")
    print("=" * 60)

    print(f"Total Runs           : {stats['Total Runs']}")
    print(f"Successful Runs      : {stats['Successful Runs']}")
    print(f"Failed Runs          : {stats['Failed Runs']}")
    print(f"Success Rate         : {stats['Success Rate']:.2f}%")

    print("-" * 60)
    print("               CONVERGENCE STATISTICS")
    print("-" * 60)

    print(f"Mean Iterations      : {stats['Mean Iterations']:.2f}")
    print(f"Median Iterations    : {stats['Median Iterations']:.2f}")
    print(f"Std Iterations       : {stats['Std Iterations']:.2f}")
    print(f"Min Iterations       : {stats['Min Iterations']}")
    print(f"Max Iterations       : {stats['Max Iterations']}")
    print(f"Mean Evaluations     : {stats['Mean Evaluations']:.2f}")

    print("-" * 60)
    print("                 FINAL MSE STATISTICS")
    print("-" * 60)

    print(f"Mean Final MSE       : {stats['Mean Final MSE']:.10f}")
    print(f"Median Final MSE     : {stats['Median Final MSE']:.10f}")
    print(f"Std Final MSE        : {stats['Std Final MSE']:.10f}")
    print(f"Best Final MSE       : {stats['Best Final MSE']:.10f}")
    print(f"Worst Final MSE      : {stats['Worst Final MSE']:.10f}")

    print()


def main():

    results = load_results()

    algorithms = list(dict.fromkeys(
        r["Algorithm"] for r in results
    ))

    print("=" * 60)
    print("            PSO DESCRIPTIVE STATISTICS")
    print("=" * 60)

    for algorithm in algorithms:
        stats = calculate_statistics(results, algorithm)
        print_statistics(stats)


if __name__ == "__main__":
    main()