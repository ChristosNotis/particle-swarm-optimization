import argparse
import numpy as np
from neural_network import X, Y, forward_pass
from pso import run_pso


def main():

    # Command-line arguments
    parser = argparse.ArgumentParser(description="PSO XOR Training")

    group = parser.add_mutually_exclusive_group()

    group.add_argument("--w", type=float, default=1.0,
                       help="Fixed inertia weight (default: 1.0)")

    group.add_argument("--linear", action="store_true",
                       help="Enable linearly decreasing inertia weight")

    args = parser.parse_args()

    # PSO configuration
    n_particles = 20
    dimensions = 13
    max_iterations = 100
    target_error = 0.05
    seed = 42
    w = args.w
    linear = args.linear
    w_max = 0.9
    w_min = 0.4

    # Select algorithm variant
    if linear:
        algorithm = "Linear Decreasing Inertia Weight PSO"
    elif w == 1.0:
        algorithm = "Original PSO (1995)"
    else:
        algorithm = "Fixed Inertia Weight PSO"

    print("=" * 60)
    print("              PARTICLE SWARM OPTIMIZATION")
    print("             XOR Neural Network Training")
    print("=" * 60)

    print(f"Algorithm            : {algorithm}")
    print(f"Network architecture : 2-3-1")
    print(f"Swarm size           : {n_particles}")
    print(f"Dimensions           : {dimensions}")

    if linear:
        print(f"Maximum inertia (w)  : {w_max}")
        print(f"Minimum inertia (w)  : {w_min}")
    else:
        print(f"Inertia weight       : {w}")

    print(f"Maximum iterations   : {max_iterations}")
    print(f"Target MSE           : {target_error}")
    print(f"Random seed          : {seed}")

    # Run PSO
    best_position, best_score, history = run_pso(
        n_particles=n_particles,
        dimensions=dimensions,
        max_iterations=max_iterations,
        target_error=target_error,
        seed=seed,
        w=w,
        linear=linear,
        w_max=w_max,
        w_min=w_min
    )

    # Display convergence history
    print("-" * 60)
    print("                  CONVERGENCE HISTORY")
    print("-" * 60)

    for i, score in enumerate(history):
        if linear and i > 0:
            progress = (i - 1) / max(max_iterations - 1, 1)
            current_w = w_max - (w_max - w_min) * progress

            print(f"Iteration {i:03d} | Best MSE: {score:.8f} "
                  f"| w: {current_w:.4f}")
        else:
            print(f"Iteration {i:03d} | Best MSE: {score:.8f}")

    # Calculate final predictions
    predictions = forward_pass(X, best_position)
    classifications = (predictions >= 0.5).astype(int)
    accuracy = np.mean(classifications == Y) * 100

    print("-" * 60)
    print("                   XOR PREDICTIONS")
    print("-" * 60)
    print("Input       Target      Prediction      Class")

    for i in range(len(X)):
        x1, x2 = X[i].astype(int)
        target = int(Y[i, 0])
        prediction = predictions[i, 0]
        classification = classifications[i, 0]

        print(f"[{x1}, {x2}]        {target}          "
              f"{prediction:.6f}         {classification}")

    # Training summary
    iterations = len(history) - 1

    print("-" * 60)
    print("                   TRAINING RESULTS")
    print("-" * 60)

    print(f"Initial MSE          : {history[0]:.8f}")
    print(f"Final MSE            : {best_score:.8f}")
    print(f"Iterations           : {iterations}")
    print(f"Fitness evaluations  : {len(history) * n_particles}")
    print(f"Accuracy             : {accuracy:.2f}%")

    if linear and iterations > 0:
        progress = (iterations - 1) / max(max_iterations - 1, 1)
        final_w = w_max - (w_max - w_min) * progress

        print(f"Initial inertia (w)  : {w_max:.4f}")
        print(f"Final inertia (w)    : {final_w:.4f}")

    if best_score < target_error:
        print("Target reached       : YES")
    else:
        print("Target reached       : NO")

    print("=" * 60)


if __name__ == "__main__":
    main()