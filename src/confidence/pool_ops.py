import torch


def nested_split_indices(n: int, val_fraction: float, seed: int):
    """DEPRECATED for pool-derived data: a row-level split lets rows from
    the SAME base image (its clean + 9 shifted variants) land in both
    train and val, letting a model partly "recognize" an image via
    correlated features even under label permutation -- confirmed via the
    Sec permutation-null test (0.744 AUROC on shuffled-train-label models,
    should be ~0.5). Use grouped_split_indices for any pool built by
    build_features.py. Kept only for non-pool callers (e.g. tests)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_val = int(n * val_fraction)
    return perm[n_val:], perm[:n_val]


def compute_group_ids(n: int, images_per_classifier: int = 6000, rows_per_classifier: int = 60000) -> torch.Tensor:
    """Assigns a group id to every pool row such that all rows derived
    from the SAME base validation image (across its clean + 9 shifted
    variants) share a group, and rows from different classifiers never
    share a group even at the same local index (different underlying
    images). Relies on build_features.py's fixed condition order: each
    classifier's block is `rows_per_classifier` rows, and within a block
    each of the 10 conditions contributes `images_per_classifier` rows in
    identical image order."""
    idx = torch.arange(n)
    block = idx // rows_per_classifier
    local_image_id = idx % images_per_classifier
    return block * images_per_classifier + local_image_id


def grouped_split_indices(group_ids: torch.Tensor, val_fraction: float, seed: int):
    """Splits by GROUP (base image), not by row, so no base image's rows
    appear in both train and val."""
    unique_groups = group_ids.unique()
    g = torch.Generator().manual_seed(seed)
    perm = unique_groups[torch.randperm(len(unique_groups), generator=g)]
    n_val_groups = int(len(perm) * val_fraction)
    val_groups = set(perm[:n_val_groups].tolist())
    train_groups = set(perm[n_val_groups:].tolist())
    is_val = torch.tensor([g_id.item() in val_groups for g_id in group_ids])
    val_idx = is_val.nonzero(as_tuple=True)[0]
    train_idx = (~is_val).nonzero(as_tuple=True)[0]
    return train_idx, val_idx


def slice_dict(d: dict, idx: torch.Tensor) -> dict:
    out = {}
    for k, v in d.items():
        out[k] = v[idx] if torch.is_tensor(v) else v
    return out


def concat_dicts(dicts: list) -> dict:
    out = {}
    keys = [k for k, v in dicts[0].items() if torch.is_tensor(v)]
    for k in keys:
        out[k] = torch.cat([d[k] for d in dicts], dim=0)
    return out
