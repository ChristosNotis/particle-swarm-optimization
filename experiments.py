import csv
from pathlib import Path
import numpy as np
from pso import run_pso


# Experimental configuration
N_RUNS = 100
N_PARTICLES = 20
DIMENSIONS = 13
MAX_ITERATIONS = 100
TARGET_ERROR = 0.05


# PSO variants
ALGORITHMS = {
    "Original PSO": {
        "w": 1.0,
        "linear": False
    },
    "Fixed Inertia PSO": {
        "w": 0.7,
        "linear": False
    },
    "Linear Decreasing PSO": {
        "linear": True,
        "w_max": 0.9,
        "w_min": 0.4
    }
}


# Execute a single experimental run
def run_experiment(algorithm, seed):

    parameters = ALGORITHMS[algorithm]

    # Run PSO without early stopping
    best_position, best_score, history = run_pso(
        n_particles=N_PARTICLES,
        dimensions=DIMENSIONS,
        max_iterations=MAX_ITERATIONS,
        target_error=TARGET_ERROR,
        seed=seed,
        early_stopping=False,
        **parameters
    )

    # Find the first iteration reaching the target
    history = np.array(history)
    successful_iterations = np.where(history < TARGET_ERROR)[0]

    success = len(successful_iterations) > 0

    if success:
        first_iteration = int(successful_iterations[0])
        evaluations = (first_iteration + 1) * N_PARTICLES
    else:
        first_iteration = None
        evaluations = (MAX_ITERATIONS + 1) * N_PARTICLES

    # Store experimental results
    return {
        "algorithm": algorithm,
        "seed": seed,
        "success": success,
        "first_iteration": first_iteration,
        "evaluations": evaluations,
        "initial_mse": history[0],
        "final_mse": best_score,
        "history": history
    }

# Execute all PSO experiments
def run_all_experiments():

    results = []

    print("=" * 60)
    print("             PSO EXPERIMENTAL EVALUATION")
    print("=" * 60)

    print(f"Algorithms           : {len(ALGORITHMS)}")
    print(f"Runs per algorithm   : {N_RUNS}")
    print(f"Total experiments    : {N_RUNS * len(ALGORITHMS)}")
    print(f"Swarm size           : {N_PARTICLES}")
    print(f"Dimensions           : {DIMENSIONS}")
    print(f"Maximum iterations   : {MAX_ITERATIONS}")
    print(f"Target MSE           : {TARGET_ERROR}")
    print(f"Seeds                : 0 - {N_RUNS - 1}")

    # Evaluate each algorithm using identical seeds
    for algorithm in ALGORITHMS:

        print("-" * 60)
        print(f"Running: {algorithm}")
        print("-" * 60)

        for seed in range(N_RUNS):

            result = run_experiment(algorithm, seed)
            results.append(result)

            # Display progress every 10 runs
            if (seed + 1) % 10 == 0:
                print(f"Progress: {seed + 1}/{N_RUNS} runs completed")

    return results

# Export experimental results and convergence history
def save_results(results):

    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(exist_ok=True)

    # Export individual experiment results
    with open(output_dir / "experiment_results.csv",
              "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Algorithm",
            "Seed",
            "Success",
            "First_Iteration",
            "Evaluations",
            "Initial_MSE",
            "Final_MSE"
        ])

        for result in results:
            writer.writerow([
                result["algorithm"],
                result["seed"],
                result["success"],
                result["first_iteration"],
                result["evaluations"],
                result["initial_mse"],
                result["final_mse"]
            ])

    # Export convergence history for all runs
    with open(output_dir / "convergence_history.csv",
              "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        header = ["Algorithm", "Seed"]
        header += [f"Iteration_{i}" for i in range(MAX_ITERATIONS + 1)]

        writer.writerow(header)

        for result in results:
            writer.writerow([
                result["algorithm"],
                result["seed"],
                *result["history"]
            ])

    print("=" * 60)
    print("             EXPERIMENTS COMPLETED")
    print("=" * 60)
    print(f"Total runs completed : {len(results)}")
    print("Results saved in     : results/")
    print("=" * 60)

if __name__ == "__main__":
    results = run_all_experiments()
    save_results(results)