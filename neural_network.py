import numpy as np


# XOR inputs (4x2)
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)


# XOR target outputs (4x1)
Y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)


# Maps values to (0, 1) and introduces non-linearity
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# Decode a 13-dimensional particle into network parameters
def decode_particle(particle):
    W1 = particle[0:6].reshape(2, 3)    # Input-to-hidden weights
    b1 = particle[6:9].reshape(1, 3)    # Hidden biases
    W2 = particle[9:12].reshape(3, 1)   # Hidden-to-output weights
    b2 = particle[12:13].reshape(1, 1)  # Output bias

    return W1, b1, W2, b2

# Compute network predictions using forward propagation
def forward_pass(X, particle):
    W1, b1, W2, b2 = decode_particle(particle)

    # Hidden layer
    hidden_layer = sigmoid(X @ W1 + b1)

    # Output layer
    output_layer = sigmoid(hidden_layer @ W2 + b2)

    return output_layer

# Mean Squared Error (PSO fitness function)
def fitness(particle):
    predictions = forward_pass(X, particle)

    # Calculate the average squared prediction error
    mse = np.mean((Y - predictions) ** 2)

    return mse