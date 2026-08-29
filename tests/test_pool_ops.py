import torch

from src.confidence.pool_ops import compute_group_ids, grouped_split_indices


def test_compute_group_ids_within_one_classifier_block():
    # 60000 rows = 10 conditions x 6000 images, one classifier block
    n = 60000
    ids = compute_group_ids(n)
    assert ids.shape == (n,)
    # row i and row i+6000 (same image, different condition) must share a group
    assert ids[42].item() == ids[42 + 6000].item() == ids[42 + 2 * 6000].item()
    # different images in the same condition must NOT share a group
    assert ids[42].item() != ids[43].item()


def test_compute_group_ids_across_classifier_blocks_never_collide():
    n = 120000  # 2 classifiers x 60000
    ids = compute_group_ids(n)
    # row 42 (classifier 1) and row 60042 (classifier 2, same local index) must differ
    assert ids[42].item() != ids[60042].item()


def test_grouped_split_no_group_appears_in_both_partitions():
    n = 60000
    ids = compute_group_ids(n)
    train_idx, val_idx = grouped_split_indices(ids, val_fraction=0.2, seed=1)
    train_groups = set(ids[train_idx].tolist())
    val_groups = set(ids[val_idx].tolist())
    assert train_groups.isdisjoint(val_groups)
    assert len(train_idx) + len(val_idx) == n


def test_grouped_split_reproducible():
    n = 60000
    ids = compute_group_ids(n)
    a_train, a_val = grouped_split_indices(ids, 0.2, seed=5)
    b_train, b_val = grouped_split_indices(ids, 0.2, seed=5)
    assert torch.equal(torch.sort(a_train).values, torch.sort(b_train).values)
    assert torch.equal(torch.sort(a_val).values, torch.sort(b_val).values)


def test_grouped_split_val_fraction_approximately_correct():
    n = 60000
    ids = compute_group_ids(n)
    train_idx, val_idx = grouped_split_indices(ids, val_fraction=0.2, seed=1)
    frac = len(val_idx) / n
    assert 0.15 < frac < 0.25
