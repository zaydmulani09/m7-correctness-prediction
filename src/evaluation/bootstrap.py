import numpy as np


def bootstrap_ci(metric_fn, *arrays, n_resamples: int = 1000, ci: float = 0.95, seed: int = 0):
    """Nonparametric bootstrap CI, resampling indices with replacement
    WITHIN one (seed, condition) sample -- never mixing shift families,
    since the events in different families are not exchangeable draws
    from the same distribution."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    stats = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        resampled = [a[idx] for a in arrays]
        try:
            val = metric_fn(*resampled)
        except Exception:
            continue
        if val == val:
            stats.append(val)
    if not stats:
        return {"mean": float("nan"), "lower": float("nan"), "upper": float("nan"), "n": 0}
    stats = np.array(stats)
    alpha = 1 - ci
    lower = np.percentile(stats, 100 * alpha / 2)
    upper = np.percentile(stats, 100 * (1 - alpha / 2))
    return {"mean": float(stats.mean()), "lower": float(lower), "upper": float(upper), "n": len(stats)}
