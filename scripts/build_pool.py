"""Phase 5. Build, per classifier seed, the M7 correctness-model pool from
that classifier's OWN validation split over the SEEN conditions
(clean + gaussian_noise/rotation/blur x 3). Never test, never
contrast/occlusion, never Fashion/KMNIST/EMNIST.

Caches named feature blocks so every downstream config / ablation reuses
one forward-pass pass:
    msp behavior ensemble geometry response single_unc logits mc_msp
  + labels_correct  shift_family_id  severity  classifier_id

Condition order is FIXED (clean, then gaussian_noise .1/.2/.3, rotation
15/30/45, blur 1/2/3): 10 blocks x 6000 rows, so M6's compute_group_ids
(base-image grouping) applies unchanged.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.confidence.behavior import compute_behavior_features
from src.confidence.ensemble import compute_ensemble_features, compute_ensemble_outputs
from src.confidence.features import compute_features as compute_features_168
from src.confidence.features import select_ablation_features, STAT_COLUMN
from src.confidence.geometry import GeometryReference
from src.confidence.pipeline import get_embedding
from src.confidence.response_curve import compute_response_curve_features
from src.data.datasets import dataset_to_tensors, load_mnist_train_full, split_train_val
from src.data.shifts import apply_shift
from src.models.classifier import SmallCNN
from src.utils.seed import set_seed

SHIFT_FAMILY_TO_ID = {"clean": 0, "gaussian_noise": 1, "rotation": 2, "blur": 3}
PERTURB_CFG = {"weak_gaussian": {"sigma": 0.05},
               "weak_translation": {"pixels": 1},
               "weak_pad_crop": {"pixels": 2}}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_classifiers(ckpt_dir, seeds):
    models = {}
    for s in seeds:
        m = SmallCNN()
        m.load_state_dict(torch.load(ckpt_dir / f"classifier_seed{s}.pt", map_location="cpu"))
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        models[s] = m
    return models


def build_conditions(val_x, val_y, shift_cfg, seed):
    conds = [("clean", 0.0, val_x, val_y)]
    for fam, spec in shift_cfg["seen"].items():
        for sev in spec["severities"]:
            conds.append((fam, float(sev), apply_shift(fam, val_x, sev, seed=seed), val_y))
    return conds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    m6 = ROOT / cfg["m6_repo"]
    ckpt_dir = m6 / "results" / "checkpoints"
    georef_dir = m6 / "results" / "raw"
    raw_dir = ROOT / "results" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    seeds = cfg["seed_list"]

    full_train = load_mnist_train_full()
    models = load_classifiers(ckpt_dir, seeds)
    member_models = [models[s] for s in seeds]
    manifest = {"classifier_sha": {}, "georef_sha": {}, "pools": {}}

    for ps in seeds:
        set_seed(ps)
        primary = models[ps]
        manifest["classifier_sha"][ps] = sha(ckpt_dir / f"classifier_seed{ps}.pt")

        _, val_ds = split_train_val(full_train, cfg["classifier"]["val_size"], ps)
        val_x, val_y = dataset_to_tensors(val_ds)

        # geometry reference: reuse M6's (fit on this classifier's val
        # embeddings -- identical classifier + identical split -> identical).
        gref_path = georef_dir / f"georef_seed{ps}.pt"
        if gref_path.exists():
            geo_ref = torch.load(gref_path, map_location="cpu", weights_only=False)
            manifest["georef_sha"][ps] = sha(gref_path)
        else:
            geo_ref = GeometryReference(get_embedding(primary, val_x), val_y)
            manifest["georef_sha"][ps] = "refit-local"

        blocks = {k: [] for k in ["msp", "behavior", "ensemble", "geometry",
                                  "response", "single_unc", "logits", "mc_msp"]}
        labels_correct, labels_true, fam_ids, sevs = [], [], [], []

        for fam, sev, images, labels in build_conditions(val_x, val_y, cfg["shifts"], ps):
            n = images.shape[0]
            print(f"[seed {ps}] {fam} sev={sev} n={n}")
            feats168 = compute_features_168(primary, images, n_mc_passes=cfg["mc_dropout"]["n_passes"])
            with torch.no_grad():
                preds = primary(images).argmax(dim=1)
            correct = (preds == labels).float()

            behavior = compute_behavior_features(primary, images, PERTURB_CFG, ps)
            ens_probs, ens_logits = compute_ensemble_outputs(member_models, images)
            ensemble = compute_ensemble_features(ens_probs, ens_logits)

            emb = get_embedding(primary, images)
            geometry = torch.zeros(n, 8)
            for st in range(0, n, 500):
                geometry[st:st + 500] = geo_ref.compute(emb[st:st + 500], preds[st:st + 500], cfg["geometry"]["knn_k"])

            response = compute_response_curve_features(primary, images, ps)

            blocks["msp"].append(feats168[:, STAT_COLUMN["msp"]].unsqueeze(1))
            blocks["behavior"].append(behavior)
            blocks["ensemble"].append(ensemble)
            blocks["geometry"].append(geometry)
            blocks["response"].append(response)
            blocks["single_unc"].append(select_ablation_features(feats168, "uncertainty_only"))
            blocks["logits"].append(feats168[:, 128:138])
            blocks["mc_msp"].append(feats168[:, STAT_COLUMN["mc_msp"]].unsqueeze(1))
            labels_correct.append(correct)
            labels_true.append(labels.long())
            fam_ids.append(torch.full((n,), SHIFT_FAMILY_TO_ID[fam], dtype=torch.long))
            sevs.append(torch.full((n,), sev))

        pool = {k: torch.cat(v, dim=0) for k, v in blocks.items()}
        pool["labels_correct"] = torch.cat(labels_correct, dim=0)
        pool["labels_true"] = torch.cat(labels_true, dim=0)
        pool["shift_family_id"] = torch.cat(fam_ids, dim=0)
        pool["severity"] = torch.cat(sevs, dim=0)
        pool["classifier_id"] = ps
        for k, v in pool.items():
            if torch.is_tensor(v):
                assert torch.isfinite(v).all(), f"non-finite in {k} (seed {ps})"
        out = raw_dir / f"pool_seed{ps}.pt"
        torch.save(pool, out)
        acc = pool["labels_correct"].mean().item()
        manifest["pools"][ps] = {"n": int(pool["labels_correct"].shape[0]), "accuracy": acc,
                                 "n_incorrect": int((1 - pool["labels_correct"]).sum().item())}
        print(f"[seed {ps}] pool -> {out}  n={manifest['pools'][ps]['n']}  acc={acc:.4f}")

    (ROOT / "results" / "manifests").mkdir(parents=True, exist_ok=True)
    json.dump(manifest, open(ROOT / "results" / "manifests" / "pool_manifest.json", "w"), indent=2)
    print("pool build complete.")


if __name__ == "__main__":
    main()
