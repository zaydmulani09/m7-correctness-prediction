"""Shared feature-computation pipeline used by both build_features.py
(training pools) and run_benchmark.py (locked evaluation), so the exact
same code path produces both -- no drift between train-time and
eval-time feature computation."""
import torch

from src.confidence.behavior import compute_behavior_features
from src.confidence.ensemble import compute_ensemble_features, compute_ensemble_outputs
from src.confidence.feature_families import assemble_evidence
from src.confidence.features import compute_features as compute_features_168


@torch.no_grad()
def get_embedding(model, images, batch_size=1000):
    out = []
    for start in range(0, images.shape[0], batch_size):
        _, rep = model(images[start:start + batch_size], return_features=True)
        out.append(rep)
    return torch.cat(out, dim=0)


def compute_all_features(primary_model, all_member_models, geo_ref, images, labels, cfg, seed, knn_k):
    feats168 = compute_features_168(primary_model, images, n_mc_passes=cfg["mc_dropout"]["n_passes"])
    with torch.no_grad():
        preds = primary_model(images).argmax(dim=1)
    correct = (preds == labels).float()

    behavior = compute_behavior_features(primary_model, images, cfg["perturbations"], seed)

    ens_probs, ens_logits = compute_ensemble_outputs(all_member_models, images)
    ensemble = compute_ensemble_features(ens_probs, ens_logits)

    emb = get_embedding(primary_model, images)
    geometry = torch.zeros(images.shape[0], 8)
    gbatch = 500
    for start in range(0, images.shape[0], gbatch):
        geometry[start:start + gbatch] = geo_ref.compute(emb[start:start + gbatch], preds[start:start + gbatch], knn_k)

    evidence = assemble_evidence(behavior, ensemble, geometry)
    return feats168, evidence, correct.numpy()
