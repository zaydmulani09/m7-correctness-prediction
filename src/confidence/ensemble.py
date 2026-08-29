"""Ensemble-disagreement features (family B), computed from 5
independently-trained classifiers' predictions on the same input. The
ensemble itself is ALSO a standalone baseline (ensemble MSP, ensemble
entropy, ensemble disagreement), not merely an input to M6."""
import torch
import torch.nn.functional as F

EPS = 1e-12
ENSEMBLE_NAMES = [
    "mean_entropy", "mean_class_variance", "max_class_variance", "variation_ratio",
    "vote_entropy", "majority_agreement_fraction", "mean_pairwise_kl", "mean_pairwise_js",
    "logit_variance",
]
ENSEMBLE_DIM = len(ENSEMBLE_NAMES)
assert ENSEMBLE_DIM == 9


def _entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * (p + EPS).log()).sum(dim=-1)


@torch.no_grad()
def compute_ensemble_outputs(models: list, images: torch.Tensor, batch_size: int = 1000):
    """Returns (all_probs [M, N, C], all_logits [M, N, C]) for M ensemble
    members, computed in batches."""
    all_probs_batches, all_logits_batches = [], []
    for start in range(0, images.shape[0], batch_size):
        batch = images[start:start + batch_size]
        member_probs, member_logits = [], []
        for m in models:
            m.eval()
            logits = m(batch)
            member_logits.append(logits)
            member_probs.append(F.softmax(logits, dim=-1))
        all_probs_batches.append(torch.stack(member_probs, dim=0))    # [M, batch, C]
        all_logits_batches.append(torch.stack(member_logits, dim=0))  # [M, batch, C]
    return torch.cat(all_probs_batches, dim=1), torch.cat(all_logits_batches, dim=1)


def compute_ensemble_features(all_probs: torch.Tensor, all_logits: torch.Tensor) -> torch.Tensor:
    """all_probs/all_logits: [M, N, C]. Returns [N, 9]."""
    m, n, c = all_probs.shape
    mean_probs = all_probs.mean(dim=0)  # [N, C]
    mean_entropy = _entropy(mean_probs)

    per_class_var = all_probs.var(dim=0, unbiased=False)  # [N, C]
    mean_class_var = per_class_var.mean(dim=-1)
    max_class_var = per_class_var.max(dim=-1).values

    member_preds = all_probs.argmax(dim=-1)  # [M, N]
    majority_pred = mean_probs.argmax(dim=-1)  # [N]
    agreement_counts = (member_preds == majority_pred.unsqueeze(0)).float().sum(dim=0)  # [N]
    majority_fraction = agreement_counts / m
    variation_ratio = 1.0 - majority_fraction

    # vote entropy: entropy of the empirical vote distribution over classes
    vote_counts = torch.zeros(n, c)
    for i in range(m):
        vote_counts.scatter_add_(1, member_preds[i].unsqueeze(1), torch.ones(n, 1))
    vote_probs = vote_counts / m
    vote_entropy = _entropy(vote_probs)

    # mean pairwise KL / JS divergence across all (i,j) member pairs
    kl_sum = torch.zeros(n)
    js_sum = torch.zeros(n)
    n_pairs = 0
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            p_i, p_j = all_probs[i], all_probs[j]
            kl_sum += (p_i * ((p_i + EPS).log() - (p_j + EPS).log())).sum(dim=-1)
            mid = 0.5 * (p_i + p_j)
            js = 0.5 * (p_i * ((p_i + EPS).log() - (mid + EPS).log())).sum(dim=-1) + \
                 0.5 * (p_j * ((p_j + EPS).log() - (mid + EPS).log())).sum(dim=-1)
            js_sum += js
            n_pairs += 1
    mean_pairwise_kl = kl_sum / n_pairs
    mean_pairwise_js = js_sum / n_pairs

    logit_variance = all_logits.var(dim=0, unbiased=False).mean(dim=-1)

    return torch.stack([
        mean_entropy, mean_class_var, max_class_var, variation_ratio, vote_entropy,
        majority_fraction, mean_pairwise_kl, mean_pairwise_js, logit_variance,
    ], dim=1)
