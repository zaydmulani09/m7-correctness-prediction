"""M7 perturbation-response-curve features (family D, new in M7).

Conceptual claim (H_B): a classifier's response to a *controlled,
label-free* intervention swept from weak to strong carries correctness
information that a single forward-pass score cannot recover. Two
predictions with identical MSP can decay very differently as the
perturbation strength rises; these features describe the *shape* of that
decay.

The intervention is per-pixel uniform noise ``x + U(-a, a)`` clamped to
[0, 1], a construction deliberately different from the Gaussian-noise
shift family (so there is zero overlap with any seen/unseen shift) and
from M6's 3 fixed behaviour probes. The perturbation NEVER uses the
ground-truth label (no label-conditioned noise, no per-class scaling).

Frozen ladder (M7_DESIGN.md Sec 5.2 / 14):
    strengths a = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]   (a=0.0 is clean)
"""
import torch
import torch.nn.functional as F

EPS = 1e-12

# a = 0.0 is the clean reference rung; the 5 non-zero rungs are the ladder.
LADDER_STRENGTHS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]

RESPONSE_CURVE_NAMES = [
    # raw MSP trajectory at the 5 perturbed rungs
    "msp_rung1", "msp_rung2", "msp_rung3", "msp_rung4", "msp_rung5",
    # shape of the MSP decay
    "msp_slope", "msp_retention_auc", "msp_curvature",
    # predicted-class behaviour
    "pred_stability", "class_switch_point", "half_fall_strength", "flip_count",
    # entropy response
    "entropy_at_max", "entropy_slope", "entropy_auc",
    # probability-margin response (top1 - top2 softmax prob)
    "prob_margin_at_max", "prob_margin_slope",
    # logit-margin response (top1 - top2 logit) + raw logit scale
    "logit_margin_at_max", "logit_margin_slope", "max_logit_slope",
    # divergence from the clean distribution
    "kl_to_clean_mean", "kl_to_clean_at_max",
]
RESPONSE_CURVE_DIM = len(RESPONSE_CURVE_NAMES)
assert RESPONSE_CURVE_DIM == 22


def _entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * (p + EPS).log()).sum(dim=-1)


def _uniform_noise(images: torch.Tensor, a: float, gen: torch.Generator) -> torch.Tensor:
    if a == 0.0:
        return images
    noise = (torch.rand(images.shape, generator=gen) * 2.0 - 1.0) * a
    return (images + noise).clamp(0.0, 1.0)


def _lstsq_slope(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """OLS slope of y (…, K) on the shared 1-D grid x (K,), per row."""
    xm = x - x.mean()
    denom = (xm * xm).sum().clamp_min(EPS)
    ym = y - y.mean(dim=-1, keepdim=True)
    return (ym * xm).sum(dim=-1) / denom


@torch.no_grad()
def compute_response_curve_features(model, images: torch.Tensor, seed: int,
                                    batch_size: int = 1000) -> torch.Tensor:
    """Returns [N, RESPONSE_CURVE_DIM]. Label-free."""
    model.eval()
    strengths = torch.tensor(LADDER_STRENGTHS)
    out_batches = []

    for start in range(0, images.shape[0], batch_size):
        batch = images[start:start + batch_size]
        n = batch.shape[0]
        # deterministic per (seed, batch offset) so caching is reproducible
        gen = torch.Generator().manual_seed(seed * 100_003 + start)

        msp_k, ent_k, pmarg_k, lmarg_k, maxlogit_k, kl_k = [], [], [], [], [], []
        pred_k = []
        clean_probs = None
        for a in LADDER_STRENGTHS:
            logits = model(_uniform_noise(batch, a, gen))
            probs = F.softmax(logits, dim=-1)
            sp, _ = probs.sort(dim=-1, descending=True)
            sl, _ = logits.sort(dim=-1, descending=True)
            msp_k.append(sp[:, 0])
            ent_k.append(_entropy(probs))
            pmarg_k.append(sp[:, 0] - sp[:, 1])
            lmarg_k.append(sl[:, 0] - sl[:, 1])
            maxlogit_k.append(logits.max(dim=-1).values)
            pred_k.append(probs.argmax(dim=-1))
            if a == 0.0:
                clean_probs = probs
                kl_k.append(torch.zeros(n))
            else:
                kl_k.append((clean_probs * ((clean_probs + EPS).log()
                             - (probs + EPS).log())).sum(dim=-1))

        msp = torch.stack(msp_k, dim=1)        # [N, 6]  col 0 = clean
        ent = torch.stack(ent_k, dim=1)
        pmarg = torch.stack(pmarg_k, dim=1)
        lmarg = torch.stack(lmarg_k, dim=1)
        maxlogit = torch.stack(maxlogit_k, dim=1)
        kl = torch.stack(kl_k, dim=1)
        preds = torch.stack(pred_k, dim=1)     # [N, 6]

        clean_msp = msp[:, 0].clamp_min(EPS)
        clean_pred = preds[:, 0]
        pert = slice(1, None)                  # the 5 non-zero rungs
        pert_strengths = strengths[pert]

        # MSP decay shape
        msp_slope = _lstsq_slope(strengths, msp)
        retention = msp / clean_msp.unsqueeze(1)            # [N, 6], starts at 1.0
        trapz = torch.trapz(retention, strengths, dim=1)
        msp_retention_auc = trapz / (strengths[-1] - strengths[0])
        second_diff = msp[:, 2:] - 2 * msp[:, 1:-1] + msp[:, :-2]
        msp_curvature = second_diff.mean(dim=1)

        # predicted-class behaviour
        same = (preds[:, pert] == clean_pred.unsqueeze(1))  # [N, 5]
        pred_stability = same.float().mean(dim=1)
        flip_count = (~same).float().sum(dim=1)

        # first strength at which the prediction flips (else max strength)
        flipped = ~same
        any_flip = flipped.any(dim=1)
        first_flip_idx = torch.argmax(flipped.float(), dim=1)  # 0..4
        class_switch_point = torch.where(
            any_flip, pert_strengths[first_flip_idx], torch.full((n,), float(strengths[-1])))

        # first strength at which MSP falls to <= 50% of clean (interp, capped)
        below = retention[:, pert] <= 0.5
        any_below = below.any(dim=1)
        first_below_idx = torch.argmax(below.float(), dim=1)
        half_fall_strength = torch.where(
            any_below, pert_strengths[first_below_idx], torch.full((n,), float(strengths[-1])))

        # entropy / margin / logit responses
        entropy_at_max = ent[:, -1]
        entropy_slope = _lstsq_slope(strengths, ent)
        entropy_auc = torch.trapz(ent, strengths, dim=1) / (strengths[-1] - strengths[0])
        prob_margin_at_max = pmarg[:, -1]
        prob_margin_slope = _lstsq_slope(strengths, pmarg)
        logit_margin_at_max = lmarg[:, -1]
        logit_margin_slope = _lstsq_slope(strengths, lmarg)
        max_logit_slope = _lstsq_slope(strengths, maxlogit)

        kl_to_clean_mean = kl[:, pert].mean(dim=1)
        kl_to_clean_at_max = kl[:, -1]

        feat = torch.stack([
            msp[:, 1], msp[:, 2], msp[:, 3], msp[:, 4], msp[:, 5],
            msp_slope, msp_retention_auc, msp_curvature,
            pred_stability, class_switch_point, half_fall_strength, flip_count,
            entropy_at_max, entropy_slope, entropy_auc,
            prob_margin_at_max, prob_margin_slope,
            logit_margin_at_max, logit_margin_slope, max_logit_slope,
            kl_to_clean_mean, kl_to_clean_at_max,
        ], dim=1)
        out_batches.append(feat)

    out = torch.cat(out_batches, dim=0)
    assert out.shape[1] == RESPONSE_CURVE_DIM
    assert torch.isfinite(out).all(), "non-finite response-curve feature"
    return out
