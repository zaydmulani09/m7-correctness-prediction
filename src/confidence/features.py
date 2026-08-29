import torch
import torch.nn.functional as F

EPS = 1e-12

# Feature layout (168 total), consistent with M3/M4:
#   [0:128)    representation (penultimate layer, 128-dim)
#   [128:138)  logits (10-dim)
#   [138:148)  probabilities (10-dim)
#   [148:161)  13 single-pass statistics
#   [161:168)  7 MC Dropout statistics

SINGLE_PASS_STAT_NAMES = [
    "msp", "entropy", "normalized_entropy", "top2_prob", "top3_prob",
    "top2_margin", "top3_margin", "max_logit", "min_logit", "mean_logit",
    "logit_std", "logit_range", "logit_sum",
]

MC_STAT_NAMES = [
    "mc_msp", "predictive_entropy", "mean_per_class_variance",
    "max_per_class_variance", "predicted_class_variance",
    "variation_ratio", "disagreement_rate",
]

FEATURE_DIM = 128 + 10 + 10 + len(SINGLE_PASS_STAT_NAMES) + len(MC_STAT_NAMES)
assert FEATURE_DIM == 168

REPRESENTATION_SLICE = slice(0, 128)
LOGITS_SLICE = slice(128, 138)
PROBS_SLICE = slice(138, 148)
SINGLE_STATS_SLICE = slice(148, 161)
MC_STATS_SLICE = slice(161, 168)

ABLATION_SLICES = {
    "uncertainty_only": [SINGLE_STATS_SLICE, MC_STATS_SLICE],
    "logits_probs": [LOGITS_SLICE, PROBS_SLICE],
    "representation_only": [REPRESENTATION_SLICE],
    "full": [slice(0, FEATURE_DIM)],
}


def select_ablation_features(features, ablation_name: str):
    slices = ABLATION_SLICES[ablation_name]
    return torch.cat([features[:, s] for s in slices], dim=1)


STAT_COLUMN = {name: 148 + i for i, name in enumerate(SINGLE_PASS_STAT_NAMES)}
STAT_COLUMN.update({name: 161 + i for i, name in enumerate(MC_STAT_NAMES)})


def _entropy(probs: torch.Tensor) -> torch.Tensor:
    return -(probs * (probs + EPS).log()).sum(dim=-1)


def _single_pass_stats(logits: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    n, c = probs.shape
    sorted_probs, _ = probs.sort(dim=-1, descending=True)
    msp = sorted_probs[:, 0]
    ent = _entropy(probs)
    norm_ent = ent / torch.log(torch.tensor(float(c)))
    top2_prob = sorted_probs[:, 1] if c > 1 else torch.zeros(n)
    top3_prob = sorted_probs[:, 2] if c > 2 else torch.zeros(n)
    top2_margin = sorted_probs[:, 0] - sorted_probs[:, 1] if c > 1 else torch.zeros(n)
    top3_margin = sorted_probs[:, 0] - sorted_probs[:, 2] if c > 2 else torch.zeros(n)
    max_logit = logits.max(dim=-1).values
    min_logit = logits.min(dim=-1).values
    mean_logit = logits.mean(dim=-1)
    logit_std = logits.std(dim=-1, unbiased=False)
    logit_range = max_logit - min_logit
    logit_sum = logits.sum(dim=-1)
    return torch.stack([
        msp, ent, norm_ent, top2_prob, top3_prob, top2_margin, top3_margin,
        max_logit, min_logit, mean_logit, logit_std, logit_range, logit_sum,
    ], dim=1)


def _mc_dropout_stats(mc_probs: torch.Tensor, single_pass_pred: torch.Tensor) -> torch.Tensor:
    passes, n, c = mc_probs.shape
    mean_probs = mc_probs.mean(dim=0)
    mc_msp = mean_probs.max(dim=-1).values
    predictive_entropy = _entropy(mean_probs)

    per_class_var = mc_probs.var(dim=0, unbiased=False)
    mean_per_class_var = per_class_var.mean(dim=-1)
    max_per_class_var = per_class_var.max(dim=-1).values

    mc_preds = mc_probs.argmax(dim=-1)
    mean_pred = mean_probs.argmax(dim=-1)
    predicted_class_variance = per_class_var.gather(1, mean_pred.unsqueeze(1)).squeeze(1)

    mode_counts = torch.zeros(n)
    for i in range(n):
        vals, counts = torch.unique(mc_preds[:, i], return_counts=True)
        mode_counts[i] = counts.max()
    variation_ratio = 1.0 - mode_counts / passes

    disagreement_rate = (mc_preds != single_pass_pred.unsqueeze(0)).float().mean(dim=0)

    return torch.stack([
        mc_msp, predictive_entropy, mean_per_class_var, max_per_class_var,
        predicted_class_variance, variation_ratio, disagreement_rate,
    ], dim=1)


@torch.no_grad()
def compute_features(model, images: torch.Tensor, n_mc_passes: int, batch_size: int = 512) -> torch.Tensor:
    device = next(model.parameters()).device
    all_feats = []
    was_training = model.training

    for start in range(0, images.shape[0], batch_size):
        batch = images[start:start + batch_size].to(device)

        model.eval()
        logits, rep = model(batch, return_features=True)
        probs = F.softmax(logits, dim=-1)
        single_pass_pred = logits.argmax(dim=-1)
        single_stats = _single_pass_stats(logits, probs)

        model.train()
        mc_probs = []
        for _ in range(n_mc_passes):
            mc_logits = model(batch, return_features=False)
            mc_probs.append(F.softmax(mc_logits, dim=-1))
        mc_probs = torch.stack(mc_probs, dim=0)
        mc_stats = _mc_dropout_stats(mc_probs, single_pass_pred)
        model.eval()

        feat = torch.cat([rep, logits, probs, single_stats, mc_stats], dim=1)
        all_feats.append(feat.cpu())

    model.train(was_training)
    out = torch.cat(all_feats, dim=0)
    assert out.shape[1] == FEATURE_DIM, f"expected {FEATURE_DIM}, got {out.shape[1]}"
    return out
