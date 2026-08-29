"""Prediction-behavior features (family A). Classifier-agnostic: computed
entirely from softmax probabilities / logits and their change under
generic perturbation probes -- never from raw representation coordinates.
38 dims total: 14 single-pass scalars + 8 stability scalars x 3 probes."""
import torch
import torch.nn.functional as F

from src.confidence.perturbations import apply_perturbation

EPS = 1e-12

SINGLE_PASS_NAMES = [
    "msp", "top2_prob", "top3_prob", "top1_2_margin", "top1_3_margin",
    "entropy", "normalized_entropy", "prob_variance", "gini_impurity",
    "logit_margin", "logit_range", "logit_std", "logit_max", "logit_min",
]
PERTURBATION_NAMES = ["weak_gaussian", "weak_translation", "weak_pad_crop"]
STABILITY_NAMES = [
    "agreement_rate", "prob_cosine_sim", "kl_div", "js_div",
    "msp_change", "entropy_change", "top_class_flip", "mean_abs_prob_change",
]
BEHAVIOR_DIM = len(SINGLE_PASS_NAMES) + len(PERTURBATION_NAMES) * len(STABILITY_NAMES)
assert BEHAVIOR_DIM == 38


def _entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * (p + EPS).log()).sum(dim=-1)


def _single_pass(logits: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    n, c = probs.shape
    sp, _ = probs.sort(dim=-1, descending=True)
    msp, top2, top3 = sp[:, 0], sp[:, 1], sp[:, 2]
    margin12, margin13 = sp[:, 0] - sp[:, 1], sp[:, 0] - sp[:, 2]
    ent = _entropy(probs)
    norm_ent = ent / torch.log(torch.tensor(float(c)))
    prob_var = probs.var(dim=-1, unbiased=False)
    gini = 1.0 - (probs ** 2).sum(dim=-1)
    sl, _ = logits.sort(dim=-1, descending=True)
    logit_margin = sl[:, 0] - sl[:, 1]
    logit_max, logit_min = logits.max(dim=-1).values, logits.min(dim=-1).values
    logit_range = logit_max - logit_min
    logit_std = logits.std(dim=-1, unbiased=False)
    return torch.stack([
        msp, top2, top3, margin12, margin13, ent, norm_ent, prob_var, gini,
        logit_margin, logit_range, logit_std, logit_max, logit_min,
    ], dim=1)


def _stability(probs: torch.Tensor, probs_p: torch.Tensor) -> torch.Tensor:
    pred = probs.argmax(dim=-1)
    pred_p = probs_p.argmax(dim=-1)
    agreement = (pred == pred_p).float()
    cos_sim = F.cosine_similarity(probs, probs_p, dim=-1, eps=EPS)
    kl = (probs * ((probs + EPS).log() - (probs_p + EPS).log())).sum(dim=-1)
    m = 0.5 * (probs + probs_p)
    js = 0.5 * (probs * ((probs + EPS).log() - (m + EPS).log())).sum(dim=-1) + \
         0.5 * (probs_p * ((probs_p + EPS).log() - (m + EPS).log())).sum(dim=-1)
    msp_change = (probs.max(dim=-1).values - probs_p.max(dim=-1).values).abs()
    ent_change = (_entropy(probs) - _entropy(probs_p)).abs()
    flip = (pred != pred_p).float()
    mean_abs_change = (probs - probs_p).abs().mean(dim=-1)
    return torch.stack([agreement, cos_sim, kl, js, msp_change, ent_change, flip, mean_abs_change], dim=1)


@torch.no_grad()
def compute_behavior_features(model, images: torch.Tensor, perturb_cfg: dict, seed: int, batch_size: int = 1000) -> torch.Tensor:
    model.eval()
    all_feats = []
    for start in range(0, images.shape[0], batch_size):
        batch = images[start:start + batch_size]
        logits = model(batch)
        probs = F.softmax(logits, dim=-1)
        single = _single_pass(logits, probs)

        stabilities = []
        for name in PERTURBATION_NAMES:
            perturbed = apply_perturbation(name, batch, perturb_cfg, seed)
            p_logits = model(perturbed)
            p_probs = F.softmax(p_logits, dim=-1)
            stabilities.append(_stability(probs, p_probs))
        stability_feats = torch.cat(stabilities, dim=1)

        all_feats.append(torch.cat([single, stability_feats], dim=1))
    out = torch.cat(all_feats, dim=0)
    assert out.shape[1] == BEHAVIOR_DIM
    return out
