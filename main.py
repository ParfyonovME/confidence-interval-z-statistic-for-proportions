import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm


def ci(successes, n, N=None, confidence=0.95, graph=True):
    """
    Calculates and graphs confidence interval for a proportion using z-statistic.

    :param successes: number of successes
    :param n: sample size
    :param N: entire population size (optional, for independence test)
    :param confidence: confidence level (default 0.95)
    :param graph: whether to plot Gaussian and CI
    :return: tuple (sample_proportion, margin_of_error, lower_bound, upper_bound)
    """

    z_critical = {
        0.80: 1.2816,
        0.85: 1.4395,
        0.90: 1.6449,
        0.95: 1.9600,
        0.98: 2.3263,
        0.99: 2.5758,
        0.999: 3.2905
    } # for educational purposes - scipy.stats.norm.ppf is better

    if confidence not in z_critical:
        raise ValueError(f"Confidence level {confidence} is not a standard one")

    if successes < 10 or n - successes < 10:
        raise ValueError("Sample size too small for reliable inference (successes < 10 or failures < 10).")

    if N is not None and n / N > 0.1:
        raise ValueError("Sample is too large relative to population (n/N > 0.1).")

    # Sample proportion
    p_hat = successes / n

    # Standard error
    sd = (p_hat * (1 - p_hat) / n) ** 0.5

    # Margin of error
    z = z_critical[confidence]
    ME = z * sd

    # Confidence interval
    lower = p_hat - ME
    upper = p_hat + ME

    # -------------------------------
    # Optional graph
    # -------------------------------
    if graph:
        x = np.linspace(p_hat - 4 * sd, p_hat + 4 * sd, 1000)
        y = norm.pdf(x, p_hat, sd)

        plt.figure(figsize=(8, 5))
        plt.plot(x, y, label="Sampling distribution (Gaussian)")
        plt.fill_between(x, y, 0, where=(x >= lower) & (x <= upper), color='skyblue', alpha=0.5,
                         label=f"{int(confidence * 100)}% CI")
        plt.axvline(p_hat, color='red', linestyle='--', label=f"Sample proportion (p̂={p_hat:.2f})")
        plt.xlabel("Proportion")
        plt.ylabel("Density")
        plt.title("Confidence Interval for Proportion")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()

    return round(p_hat, 3), round(ME, 3), round(lower, 3), round(upper, 3)


# Example
N = 80000  # Population size (optional)
n = 100  # Sample size
successes = 55
confidence = 0.99

p_hat, ME, lower, upper = ci(successes, n, N, confidence, graph=True)

print(f"Sample proportion: {p_hat}")
print(f"Margin of error: ±{ME}")
print(f"{int(confidence * 100)}% CI: {p_hat} ± {ME}")
print(f"{int(confidence * 100)}% CI: [{lower}, {upper}]")
