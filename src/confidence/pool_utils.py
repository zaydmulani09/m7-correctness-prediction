import torch


def nested_split_indices(n: int, val_fraction: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_val = int(n * val_fraction)
    return perm[n_val:], perm[:n_val]


def slice_pool(pool: dict, idx: torch.Tensor) -> dict:
    return {k: v[idx] for k, v in pool.items()}


def slice_pool_features(pool: dict, feature_slice_fn) -> dict:
    out = dict(pool)
    out["features"] = feature_slice_fn(pool["features"])
    return out
