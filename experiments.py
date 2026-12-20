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