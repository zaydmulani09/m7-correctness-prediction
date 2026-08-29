"""Phase 7/9 -- compute M7 feature blocks on the LOCKED evaluation
conditions. THIS IS THE ONLY M7 SCRIPT ALLOWED TO IMPORT THE LOCKED
LOADERS (asserted by scripts/audit_experiment.py).

Locked conditions (M7_DESIGN.md Sec 4.1), never used for any training or
model selection:
  clean         MNIST test (10k)
  contrast x3   MNIST test + contrast {0.3,0.5,0.7}
  occlusion x3  MNIST test + occlusion {4,8,12}
  fashion_ood   Fashion-MNIST test (10k)          [semantic OOD]
  kmnist_ood    KMNIST test (10k)                 [semantic OOD]
  emnist_ood    EMNIST-Letters test (<=10k)       [semantic OOD, optional]

Cache: results/raw/eval_seed{s}.pt = {cond_name: {block->tensor, correct,
y_true, is_ood, shift_type, severity}}.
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
from src.confidence.features import STAT_COLUMN, compute_features as compute_features_168
from src.confidence.features import select_ablation_features
from src.confidence.pipeline import get_embedding
from src.confidence.response_curve import compute_response_curve_features
from src.data.datasets import (
    dataset_to_tensors, load_emnist_letters_test, load_fashion_mnist_test,
    load_kmnist_test, load_mnist_test, load_mnist_train_full, split_train_val,
)
from src.data.shifts import apply_shift
from src.models.classifier import SmallCNN
from src.utils.seed import set_seed

PERTURB_CFG = {"weak_gaussian": {"sigma": 0.05},
               "weak_translation": {"pixels": 1},
               "weak_pad_crop": {"pixels": 2}}


def sha(p):
    h = hashlib.sha256()
    for c in iter(lambda: open(p, "rb").read(1 << 20), b""):
        h.update(c)
    return h.hexdigest()[:16]


def load_classifiers(ckpt_dir, seeds):
    ms = {}
    for s in seeds:
        m = SmallCNN()
        m.load_state_dict(torch.load(ckpt_dir / f"classifier_seed{s}.pt", map_location="cpu"))
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        ms[s] = m
    return ms


def build_locked_conditions(shift_cfg, seed, cap=10000):
    test_x, test_y = dataset_to_tensors(load_mnist_test())
    conds = [{"name": "clean", "x": test_x, "y": test_y, "is_ood": False, "shift": "clean", "sev": 0.0}]
    for fam, spec in shift_cfg["unseen"].items():
        for sev in spec["severities"]:
            conds.append({"name": f"{fam}_sev{sev}", "x": apply_shift(fam, test_x, sev, seed=seed),
                          "y": test_y, "is_ood": False, "shift": fam, "sev": float(sev)})
    fx, fy = dataset_to_tensors(load_fashion_mnist_test())
    kx, ky = dataset_to_tensors(load_kmnist_test())
    conds.append({"name": "fashion_ood", "x": fx, "y": fy, "is_ood": True, "shift": "fashion", "sev": 0.0})
    conds.append({"name": "kmnist_ood", "x": kx, "y": ky, "is_ood": True, "shift": "kmnist", "sev": 0.0})
    em = load_emnist_letters_test()
    if em is not None:
        ex, ey = dataset_to_tensors(em)
        conds.append({"name": "emnist_ood", "x": ex[:cap], "y": ey[:cap], "is_ood": True,
                      "shift": "emnist", "sev": 0.0})
    return conds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", default=None, help="comma list to restrict (default: all)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    m6 = ROOT / cfg["m6_repo"]
    ckpt_dir = m6 / "results" / "checkpoints"
    georef_dir = m6 / "results" / "raw"
    raw_dir = ROOT / "results" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg["seed_list"]

    models = load_classifiers(ckpt_dir, cfg["seed_list"])
    member_models = [models[s] for s in cfg["seed_list"]]
    manifest_path = ROOT / "results" / "manifests" / "eval_manifest.json"
    manifest = json.load(open(manifest_path)) if manifest_path.exists() else {"seeds": {}}

    for s in seeds:
        set_seed(s)
        primary = models[s]
        geo_ref = torch.load(georef_dir / f"georef_seed{s}.pt", map_location="cpu", weights_only=False)
        conds = build_locked_conditions(cfg["shifts"], s)
        out = {}
        for c in conds:
            x, y = c["x"], c["y"]
            n = x.shape[0]
            print(f"[eval seed {s}] {c['name']} n={n}")
            f168 = compute_features_168(primary, x, n_mc_passes=cfg["mc_dropout"]["n_passes"])
            with torch.no_grad():
                preds = primary(x).argmax(dim=1)
            correct = (preds == y).float()
            behavior = compute_behavior_features(primary, x, PERTURB_CFG, s)
            ep, el = compute_ensemble_outputs(member_models, x)
            ensemble = compute_ensemble_features(ep, el)
            emb = get_embedding(primary, x)
            geometry = torch.zeros(n, 8)
            for st in range(0, n, 500):
                geometry[st:st + 500] = geo_ref.compute(emb[st:st + 500], preds[st:st + 500], cfg["geometry"]["knn_k"])
            response = compute_response_curve_features(primary, x, s)
            out[c["name"]] = {
                "msp": f168[:, STAT_COLUMN["msp"]].unsqueeze(1),
                "mc_msp": f168[:, STAT_COLUMN["mc_msp"]].unsqueeze(1),
                "behavior": behavior, "ensemble": ensemble, "geometry": geometry,
                "response": response, "single_unc": select_ablation_features(f168, "uncertainty_only"),
                "logits": f168[:, 128:138],
                "correct": correct, "y_true": y.long(),
                "is_ood": bool(c["is_ood"]), "shift_type": c["shift"], "severity": c["sev"],
            }
            for k, v in out[c["name"]].items():
                if torch.is_tensor(v):
                    assert torch.isfinite(v).all(), f"non-finite {k} in {c['name']} seed {s}"
        torch.save(out, raw_dir / f"eval_seed{s}.pt")
        manifest["seeds"][str(s)] = {"conditions": list(out.keys()),
                                     "classifier_sha": sha(ckpt_dir / f"classifier_seed{s}.pt")}
        json.dump(manifest, open(manifest_path, "w"), indent=2)
        print(f"[eval seed {s}] saved -> {raw_dir / f'eval_seed{s}.pt'}")
    print("eval feature build complete.")


if __name__ == "__main__":
    main()
