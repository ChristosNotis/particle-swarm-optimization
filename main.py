import numpy as np
from neural_network import X, Y, forward_pass
from pso import run_pso


def main():

    # PSO configuration
    n_particles = 20
    dimensions = 13
    max_iterations = 100
    target_error = 0.05
    seed = 42

    print("=" * 55)
    print("       PARTICLE SWARM OPTIMIZATION (1995)")
    print("          XOR Neural Network Training")
    print("=" * 55)

    print(f"Network architecture : 2-3-1")
    print(f"Swarm size           : {n_particles}")
    print(f"Dimensions           : {dimensions}")
    print(f"Maximum iterations   : {max_iterations}")
    print(f"Target MSE           : {target_error}")
    print(f"Random seed          : {seed}")

    # Run Original PSO
    best_position, best_score, history = run_pso(
        n_particles=n_particles,
        dimensions=dimensions,
        max_iterations=max_iterations,
        target_error=target_error,
        seed=seed
    )

    # Display convergence history
    print("-" * 55)
    print("               CONVERGENCE HISTORY")
    print("-" * 55)

    for i, score in enumerate(history):
        print(f"Iteration {i:03d} | Best MSE: {score:.8f}")

    # Calculate final predictions
    predictions = forward_pass(X, best_position)
    classifications = (predictions >= 0.5).astype(int)
    accuracy = np.mean(classifications == Y) * 100

    print("-" * 55)
    print("                XOR PREDICTIONS")
    print("-" * 55)
    print("Input       Target      Prediction      Class")

    for i in range(len(X)):
        x1, x2 = X[i].astype(int)
        target = int(Y[i, 0])
        prediction = predictions[i, 0]
        classification = classifications[i, 0]

        print(f"[{x1}, {x2}]        {target}          "
              f"{prediction:.6f}         {classification}")

    # Training summary
    print("-" * 55)
    print("                TRAINING RESULTS")
    print("-" * 55)

    print(f"Initial MSE          : {history[0]:.8f}")
    print(f"Final MSE            : {best_score:.8f}")
    print(f"Iterations           : {len(history) - 1}")
    print(f"Fitness evaluations  : {len(history) * n_particles}")
    print(f"Accuracy             : {accuracy:.2f}%")

    if best_score < target_error:
        print("Target reached       : YES")
    else:
        print("Target reached       : NO")

    print("=" * 55)


if __name__ == "__main__":
    main()