"""Statistics for honest comparisons: bootstrap intervals, paired bootstrap, Cohen's kappa."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def mean_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 7
            ) -> tuple[float, float, float]:
    """Mean with a percentile bootstrap (1 - alpha) interval. Returns (mean, low, high)."""
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    return float(x.mean()), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def stat_ci(items: Sequence, statistic: Callable[[Sequence], float], n_boot: int = 2000,
            alpha: float = 0.05, seed: int = 7) -> tuple[float, float, float]:
    """Bootstrap interval for any statistic of a list of items (e.g. abstention precision)."""
    rng = np.random.default_rng(seed)
    n = len(items)
    point = statistic(items)
    boots = [statistic([items[i] for i in rng.integers(0, n, size=n)]) for _ in range(n_boot)]
    return float(point), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 5000, seed: int = 7
                     ) -> dict[str, float]:
    """Difference b - a on the same items. Returns mean diff, 95% interval and P(diff <= 0)."""
    pairs = np.array([(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None], dtype=float)
    if pairs.size == 0:
        return {"diff": float("nan"), "low": float("nan"), "high": float("nan"), "p_not_better": float("nan")}
    d = pairs[:, 1] - pairs[:, 0]
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    return {"diff": float(d.mean()), "low": float(np.quantile(boots, 0.025)),
            "high": float(np.quantile(boots, 0.975)), "p_not_better": float((boots <= 0).mean())}


def cohen_kappa(r1: Sequence, r2: Sequence) -> float:
    """Agreement between two raters beyond chance (e.g. LLM judge vs human labels)."""
    if len(r1) != len(r2) or not r1:
        raise ValueError("ratings must be non-empty and the same length")
    labels = sorted(set(r1) | set(r2))
    n = len(r1)
    po = sum(x == y for x, y in zip(r1, r2, strict=True)) / n
    pe = sum((list(r1).count(lab) / n) * (list(r2).count(lab) / n) for lab in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
