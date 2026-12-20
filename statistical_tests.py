from itertools import combinations
from scipy.stats import binomtest
from analysis import load_results


ALPHA = 0.05


# Apply Holm correction for multiple comparisons
def holm_correction(p_values):

    n = len(p_values)
    order = sorted(range(n), key=lambda i: p_values[i])

    adjusted = [0.0] * n
    previous = 0.0

    for rank, index in enumerate(order):
        corrected = (n - rank) * p_values[index]
        previous = max(previous, corrected)
        adjusted[index] = min(previous, 1.0)

    return adjusted


# Perform a paired sign test
def paired_sign_test(results, algorithm_a, algorithm_b):

    scores_a = {
        int(r["Seed"]): int(r["Evaluations"])
        for r in results if r["Algorithm"] == algorithm_a
    }

    scores_b = {
        int(r["Seed"]): int(r["Evaluations"])
        for r in results if r["Algorithm"] == algorithm_b
    }

    if scores_a.keys() != scores_b.keys():
        raise ValueError("Algorithms must have identical seeds.")

    wins_a = 0
    wins_b = 0
    ties = 0

    # Compare evaluation cost for each shared seed
    for seed in scores_a:

        if scores_a[seed] < scores_b[seed]:
            wins_a += 1

        elif scores_a[seed] > scores_b[seed]:
            wins_b += 1

        else:
            ties += 1

    # Exclude ties from the sign test
    n = wins_a + wins_b

    if n > 0:
        test = binomtest(
            wins_a,
            n=n,
            p=0.5,
            alternative="two-sided"
        )
        p_value = test.pvalue
    else:
        p_value = 1.0

    return {
        "algorithm_a": algorithm_a,
        "algorithm_b": algorithm_b,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "p_value": p_value
    }


def main():

    results = load_results()

    algorithms = list(dict.fromkeys(
        r["Algorithm"] for r in results
    ))

    comparisons = []

    # Perform all pairwise comparisons
    for algorithm_a, algorithm_b in combinations(algorithms, 2):

        result = paired_sign_test(
            results, algorithm_a, algorithm_b
        )

        comparisons.append(result)

    # Correct p-values using Holm's method
    p_values = [r["p_value"] for r in comparisons]
    adjusted_p_values = holm_correction(p_values)

    print("=" * 60)
    print("              PSO STATISTICAL ANALYSIS")
    print("          Paired Sign Test - Holm Correction")
    print("=" * 60)

    print(f"Significance level   : {ALPHA}")
    print(f"Comparisons          : {len(comparisons)}")
    print("Metric               : Fitness Evaluations")

    for result, adjusted_p in zip(comparisons, adjusted_p_values):

        print("-" * 60)
        print(f"Algorithm A          : {result['algorithm_a']}")
        print(f"Algorithm B          : {result['algorithm_b']}")
        print("-" * 60)

        print(f"Algorithm A wins     : {result['wins_a']}")
        print(f"Algorithm B wins     : {result['wins_b']}")
        print(f"Ties                 : {result['ties']}")
        print(f"Raw p-value          : {result['p_value']:.6f}")
        print(f"Adjusted p-value     : {adjusted_p:.6f}")

        if adjusted_p < ALPHA:
            print("Significant          : YES")
        else:
            print("Significant          : NO")

    print("=" * 60)


if __name__ == "__main__":
    main()