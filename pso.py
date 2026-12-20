import numpy as np
from neural_network import fitness


# Initialize particle positions and velocities
def initialize_swarm(n_particles, dimensions, rng):
    positions = rng.uniform(-1, 1, (n_particles, dimensions))
    velocities = rng.uniform(-1, 1, (n_particles, dimensions))

    return positions, velocities

# Initialize personal and global bests
def initialize_bests(positions):
    # Initial positions are the first personal bests
    pbest_positions = positions.copy()
    pbest_scores = np.array([fitness(p) for p in positions])

    # Find the particle with the lowest MSE
    best_index = np.argmin(pbest_scores)

    gbest_position = pbest_positions[best_index].copy()
    gbest_score = pbest_scores[best_index]

    return pbest_positions, pbest_scores, gbest_position, gbest_score

# Update particle velocities and positions
def update_swarm(positions, velocities, pbest_positions, gbest_position,
                 rng, c1=2.0, c2=2.0, vmax=4.0, bound=10.0, w=1.0):

    # Random coefficients for each particle and dimension
    r1 = rng.random(positions.shape)
    r2 = rng.random(positions.shape)

    # Cognitive and social components
    cognitive = c1 * r1 * (pbest_positions - positions)
    social = c2 * r2 * (gbest_position - positions)

    # Velocity update with inertia weight
    velocities = w * velocities + cognitive + social

    # Limit particle velocities
    velocities = np.clip(velocities, -vmax, vmax)

    # Update particle positions
    positions = positions + velocities

    # Keep particles within the search space
    positions = np.clip(positions, -bound, bound)

    return positions, velocities

# Update personal and global bests
def update_bests(positions, pbest_positions, pbest_scores):

    # Evaluate current particle positions
    current_scores = np.array([fitness(p) for p in positions])

    # Identify particles that improved
    improved = current_scores < pbest_scores

    # Update personal bests
    pbest_positions[improved] = positions[improved]
    pbest_scores[improved] = current_scores[improved]

    # Update global best
    best_index = np.argmin(pbest_scores)

    gbest_position = pbest_positions[best_index].copy()
    gbest_score = pbest_scores[best_index]

    return pbest_positions, pbest_scores, gbest_position, gbest_score

# Run Particle Swarm Optimization
# Run Particle Swarm Optimization
def run_pso(n_particles=20, dimensions=13, max_iterations=100,
            target_error=0.05, seed=42, w=1.0,
            linear=False, w_max=0.9, w_min=0.4,
            early_stopping=True):

    rng = np.random.default_rng(seed)

    # Initialize swarm
    positions, velocities = initialize_swarm(n_particles, dimensions, rng)

    # Initialize personal and global bests
    pbest_positions, pbest_scores, gbest_position, gbest_score = (
        initialize_bests(positions)
    )

    # Store convergence history
    history = [gbest_score]

    # Main optimization loop
    for iteration in range(1, max_iterations + 1):

        # Optional early stopping
        if early_stopping and gbest_score < target_error:
            break

        # Calculate inertia weight
        if linear:
            progress = (iteration - 1) / max(max_iterations - 1, 1)
            current_w = w_max - (w_max - w_min) * progress
        else:
            current_w = w

        # Update velocities and positions
        positions, velocities = update_swarm(
            positions, velocities, pbest_positions, gbest_position,
            rng, w=current_w
        )

        # Update personal and global bests
        pbest_positions, pbest_scores, gbest_position, gbest_score = (
            update_bests(positions, pbest_positions, pbest_scores)
        )

        # Record best fitness
        history.append(gbest_score)

    return gbest_position, gbest_score, history