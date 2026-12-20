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