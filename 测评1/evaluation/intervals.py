"""Bootstrap routines for the independently checked V2 and ImageNet-C intervals."""
from bisect import bisect_left
from functools import lru_cache
from itertools import accumulate
import math
import random


@lru_cache(maxsize=128)
def binomial_cdf(trials, success, total):
    p = success / total
    weights = [0.0] * (trials + 1)
    pivot = ((trials + 1) * success) // total
    weights[pivot] = 1.0
    for k in range(pivot - 1, -1, -1):
        weights[k] = weights[k+1] * (k + 1) * (1-p) / ((trials - k) * p)
    for k in range(pivot + 1, trials + 1):
        weights[k] = weights[k-1] * (trials - k + 1) * p / (k * (1-p))
    cdf = list(accumulate(weights))
    whole = cdf[-1]
    return tuple(value / whole for value in cdf)


def quantile(values, q):
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (position - low) * (values[high] - values[low])


def bootstrap(contributions, total_samples, draws, seed):
    # Uniform resampling of equal-size class/ID clusters is exactly equivalent to
    # multinomial draw counts over the observed cluster-level signed hit changes.
    generator = random.Random(seed)
    clusters = sum(contributions.values())
    ordered = sorted(contributions.items())
    if len(ordered) == 1:
        return [100 * ordered[0][0] * clusters / total_samples] * draws
    stages = []
    remaining = clusters
    for change, count in ordered[:-1]:
        stages.append((change, count, remaining))
        remaining -= count
    final_change = ordered[-1][0]
    values = []
    for _ in range(draws):
        available, total = clusters, 0
        for change, count, denominator in stages:
            if not available:
                break
            selected = bisect_left(binomial_cdf(available, count, denominator), generator.random())
            total += selected * change
            available -= selected
        values.append(100 * (total + available * final_change) / total_samples)
    return sorted(values)


def v2_reserve_interval(changes):
    """Resample 1,000 equal-sized classes, keeping both images per class."""
    ordered = [changes[label] for label in sorted(changes)]
    generator = random.Random(97115)
    draw = generator.randrange
    n_classes = len(ordered)
    values = sorted(100 * sum(ordered[draw(n_classes)] for _ in range(n_classes))
                    / (2 * n_classes) for _ in range(8000))
    return [quantile(values, q) for q in (0.025, 0.975)]
