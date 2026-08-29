"""Shared torch-model training loop for M3-replica / M4-replica /
M5-best-replica baselines (BCE, optionally + ranking). Normalization
fit only on the training split, stored with the model."""
import copy

import torch
from sklearn.metrics import roc_auc_score


def fit_norm(x):
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True).clamp(min=1e-6)
    return mean, std


def apply_norm(x, mean, std):
    return (x - mean) / std


def build_pairs(raw, targets, max_pairs=2048, generator=None):
    wrong = (targets == 1).nonzero(as_tuple=True)[0]
    correct = (targets == 0).nonzero(as_tuple=True)[0]
    if wrong.numel() == 0 or correct.numel() == 0:
        return wrong.new_empty(0), correct.new_empty(0)
    n_pairs = wrong.numel() * correct.numel()
    if n_pairs > max_pairs:
        gen = generator or torch.Generator()
        w = wrong[torch.randint(0, wrong.numel(), (max_pairs,), generator=gen)]
        c = correct[torch.randint(0, correct.numel(), (max_pairs,), generator=gen)]
        return w, c
    return wrong.repeat_interleave(correct.numel()), correct.repeat(wrong.numel())


def ranking_loss(raw, targets, margin=0.2, max_pairs=2048, generator=None):
    w, c = build_pairs(raw, targets, max_pairs, generator)
    if w.numel() == 0:
        return raw.sum() * 0.0
    return torch.clamp(margin - raw[w] + raw[c], min=0.0).mean()


def train_torch_confidence(model_ctor, train_x, train_y, val_x, val_y, cfg, in_dim, seed,
                            use_ranking=False, lambda_rank=1.0, margin=0.2):
    torch.manual_seed(seed)
    mean, std = fit_norm(train_x)
    tx, vx = apply_norm(train_x, mean, std), apply_norm(val_x, mean, std)
    model = model_ctor(in_dim)
    n_pos = train_y.sum().item()
    n_neg = train_y.numel() - n_pos
    pos_weight = torch.tensor(n_neg / max(n_pos, 1.0))
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    gen = torch.Generator().manual_seed(seed)

    best_auroc, best_state, no_improve = -1.0, copy.deepcopy(model.state_dict()), 0
    n = tx.shape[0]
    for epoch in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, cfg["batch_size"]):
            idx = perm[start:start + cfg["batch_size"]]
            optimizer.zero_grad()
            raw = model(tx[idx])
            loss = criterion(raw, train_y[idx])
            if use_ranking:
                loss = loss + lambda_rank * ranking_loss(raw, train_y[idx], margin, 2048, gen)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(vx)).numpy()
        yv = val_y.numpy()
        auroc = 0.5 if yv.min() == yv.max() else roc_auc_score(yv, vp)
        if auroc > best_auroc:
            best_auroc, best_state, no_improve = auroc, copy.deepcopy(model.state_dict()), 0
        else:
            no_improve += 1
            if no_improve >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, mean, std, best_auroc
