import numpy as np
from scipy.stats import wasserstein_distance


def calculate_psi(expected, actual, bins=10):

    expected = np.array(expected)
    actual = np.array(actual)

    breakpoints = np.linspace(0, 100, bins + 1)
    breakpoints = np.percentile(expected, breakpoints)

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_perc = expected_counts / len(expected)
    actual_perc = actual_counts / len(actual)

    psi_values = (actual_perc - expected_perc) * np.log(
        (actual_perc + 1e-6) / (expected_perc + 1e-6)
    )

    psi = np.sum(psi_values)

    return psi


def compute_wasserstein(expected, actual):

    return wasserstein_distance(expected, actual)