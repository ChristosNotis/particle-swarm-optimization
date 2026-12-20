# Particle Swarm Optimization (PSO)

A Python implementation of Particle Swarm Optimization (PSO) from
scratch for training a feedforward neural network on the XOR problem,
based on the original work of Kennedy and Eberhart (1995).

The project investigates how different inertia weight strategies
affect convergence speed, optimization accuracy and computational cost.

Developed as part of the postgraduate course
*Advanced Computational Intelligence Techniques*
at the University of Ioannina.

## Overview

The objective is to optimize the weights and biases of a 2-3-1
neural network without using gradient-based training or backpropagation.

Each particle represents a candidate solution consisting of
13 trainable parameters (9 weights and 4 biases).

Three PSO variants are implemented and experimentally compared.

- Original PSO (1995)
- Fixed Inertia Weight PSO
- Linearly Decreasing Inertia Weight PSO

## Neural Network Architecture

| Layer | Neurons |
|---|---:|
| Input Layer | 2 |
| Hidden Layer | 3 |
| Output Layer | 1 |

- Activation function: Sigmoid
- Fitness function: Mean Squared Error (MSE)
- Classification threshold: 0.5
- Total trainable parameters: 13

## Experimental Configuration

| Parameter | Value |
|---|---:|
| Swarm size | 20 |
| Dimensions | 13 |
| Maximum iterations | 100 |
| Target MSE | 0.05 |
| Cognitive coefficient (c1) | 2.0 |
| Social coefficient (c2) | 2.0 |
| Maximum velocity | 4.0 |
| Search bounds | [-10, 10] |
| Initial position and velocity range | [-1, 1] |
| Original PSO inertia | 1.0 |
| Fixed inertia weight | 0.7 |
| Linearly decreasing inertia | 0.9 → 0.4 |
| Independent runs per variant | 100 |
| Random seeds | 0–99 |
| Total experiments | 300 |

Each variant uses the same set of random seeds to ensure comparable
initial conditions.

All experimental runs complete 100 iterations. The first iteration
at which the target MSE is reached is recorded separately.

## Experimental Results

### Convergence Performance

| Metric | Original PSO | Fixed Inertia | Linear Decreasing |
|---|---:|---:|---:|
| Success Rate | 97% | 97% | 95% |
| Mean Iterations | 25.81 | 20.29 | 21.17 |
| Median Iterations | 22 | 18 | 18 |
| Standard Deviation | 15.51 | 10.89 | 13.57 |
| Minimum Iterations | 4 | 5 | 4 |
| Maximum Iterations | 79 | 66 | 81 |
| Mean Fitness Evaluations to Target or Limit | 580.80 | 473.60 | 522.20 |

Iteration statistics include successful runs only.
Unsuccessful runs are assigned the full budget of 2,020 fitness
evaluations when calculating the mean evaluation cost.

### Final Optimization Error

| Metric | Original PSO | Fixed Inertia | Linear Decreasing |
|---|---:|---:|---:|
| Mean MSE | 0.00383388 | 0.00380618 | 0.00631009 |
| Median MSE | 0.00004432 | 0.00003835 | 0.00003831 |
| Standard Deviation | 0.02146728 | 0.02145273 | 0.02740829 |
| Best MSE | 0.00003643 | 0.00003625 | 0.00003625 |
| Worst MSE | 0.12558166 | 0.12523541 | 0.12544656 |

Final MSE statistics include all 100 runs per variant.

## Visualizations

### Convergence Curves

Median best MSE across 100 runs per variant on a logarithmic scale.

![PSO Convergence Curves](plots/01_convergence_curves.png)

### Convergence Speed Comparison

Distribution of iterations required to reach the target MSE
across successful runs.

![PSO Iterations Boxplot](plots/02_iterations_boxplot.png)

## Statistical Analysis

A two-sided paired sign test with Holm correction was performed
to compare the frequency with which each variant required fewer
fitness evaluations to reach the target or exhaust the budget.

The significance level was set to 0.05.

| Comparison | Raw p-value | Adjusted p-value |
|---|---:|---:|
| Original vs Fixed | 0.051911 | 0.118825 |
| Original vs Linear | 0.039608 | 0.118825 |
| Fixed vs Linear | 0.546713 | 0.546713 |

None of the pairwise differences in win frequency reached statistical
significance after Holm correction.

## Key Findings

- Fixed Inertia PSO achieved the lowest mean evaluation cost.
- Fixed Inertia PSO required approximately 18.46% fewer fitness
  evaluations on average than Original PSO.
- Original and Fixed Inertia PSO achieved a 97% success rate.
- Both inertia weight variants achieved a median of 18 iterations
  among successful runs.
- The results are specific to the XOR problem and the selected
  experimental configuration.

## Project Structure

| File / Directory | Description |
|---|---|
| `neural_network.py` | Neural network implementation and fitness function |
| `pso.py` | Particle swarm optimization algorithm |
| `main.py` | Individual training runs |
| `experiments.py` | Automated experimental evaluation |
| `analysis.py` | Descriptive statistical analysis |
| `statistical_tests.py` | Paired sign tests and Holm correction |
| `plots.py` | Experimental visualizations |
| `results/` | Experimental results and convergence history |
| `plots/` | Generated figures |
| `requirements.txt` | Python dependencies |

## Installation

The project was developed and tested using Python 3.14.10.

### Clone the repository

```bash
git clone https://github.com/ChristosNotis/particle-swarm-optimization.git
cd particle-swarm-optimization
```

### Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Usage

### Original PSO

```bash
python main.py --w 1.0
```

### Fixed Inertia Weight PSO

```bash
python main.py --w 0.7
```

### Linearly Decreasing Inertia Weight PSO

```bash
python main.py --linear
```

### Run all 300 experiments

```bash
python experiments.py
```

### Generate descriptive statistics

```bash
python analysis.py
```

### Perform statistical tests

```bash
python statistical_tests.py
```

### Generate visualizations

```bash
python plots.py
```

## Technologies

- Python
- NumPy
- SciPy
- Matplotlib

## References

1. Kennedy, J., & Eberhart, R. (1995).
   Particle Swarm Optimization.
   Proceedings of the IEEE International Conference on Neural Networks,
   1942–1948.
   [DOI](https://doi.org/10.1109/ICNN.1995.488968)

2. Shi, Y., & Eberhart, R. (1998).
   A Modified Particle Swarm Optimizer.
   IEEE International Conference on Evolutionary Computation.
   [DOI](https://doi.org/10.1109/ICEC.1998.699146)

3. Shi, Y., & Eberhart, R. C. (1999).
   Empirical Study of Particle Swarm Optimization.
   Congress on Evolutionary Computation.
   [DOI](https://doi.org/10.1109/CEC.1999.785511)

## Author

Christos Notis

MSc in Informatics and Networks  
Department of Informatics and Telecommunications  
University of Ioannina

[GitHub](https://github.com/ChristosNotis) |
[LinkedIn](https://www.linkedin.com/in/christosnotis/)