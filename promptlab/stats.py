"""Small-sample statistics, standard library only.

With 60 test cases one ticket is worth 1.7 points of accuracy, so "v3 scored 4
points higher than v2" can easily be luck. These two tools tell us when a
difference is real.
"""

from __future__ import annotations

import random
from math import comb


def bootstrap_ci(outcomes: list[bool], n_resamples: int = 2000, confidence: float = 0.95,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for accuracy, in percent.

    Resample the test set with replacement many times, recompute accuracy on
    each resample, and keep the middle 95% of those accuracies.
    """
    n = len(outcomes)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    values = [int(o) for o in outcomes]
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    tail = (1 - confidence) / 2
    lo = means[int(tail * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - tail) * n_resamples))]
    return (round(100 * lo, 1), round(100 * hi, 1))


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Exact McNemar test for two prompts scored on the SAME test cases.

    Only the cases where the prompts disagree carry information:
      fixed = a wrong, b right      broke = a right, b wrong
    If the prompts were equally good, each disagreement would be a coin flip,
    so we ask how likely a split this lopsided is under a fair coin.
    """
    if len(a) != len(b):
        raise ValueError("both prompts must be scored on the same cases")
    fixed = sum(1 for x, y in zip(a, b) if not x and y)
    broke = sum(1 for x, y in zip(a, b) if x and not y)
    n = fixed + broke
    if n == 0:
        p = 1.0
    else:
        k = min(fixed, broke)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"fixed": fixed, "broke": broke, "p_value": round(p, 4)}
