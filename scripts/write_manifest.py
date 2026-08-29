"""Reproducibility manifest for M7 (M7_DESIGN.md Sec 11)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(p, n=16):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:n]


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main():
    import matplotlib
    import numpy
    import pandas
    import sklearn
    import scipy
    import torch

    pilot = json.load(open(ROOT / "results" / "metrics" / "pilot_results.json"))
    pool_manifest = json.load(open(ROOT / "results" / "manifests" / "pool_manifest.json"))
    eval_seeds = sorted(p.name for p in (ROOT / "results" / "raw").glob("eval_seed*.pt"))

    m = {
        "milestone": "M7 — correctness prediction",
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "packages": {
            "torch": torch.__version__, "numpy": numpy.__version__,
            "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
            "pandas": pandas.__version__, "matplotlib": matplotlib.__version__,
        },
        "config": "configs/milestone7.yaml",
        "config_sha": sha(ROOT / "configs" / "milestone7.yaml"),
        "classifier_seeds": [1, 2, 3, 4, 5],
        "classifier_checkpoint_sha": pool_manifest.get("classifier_sha", {}),
        "geometry_reference_sha": pool_manifest.get("georef_sha", {}),
        "pool_stats": pool_manifest.get("pools", {}),
        "eval_feature_caches_present": eval_seeds,
        "selected_calibrator": pilot.get("selected_calibrator"),
        "frozen_choices": {
            "response_curve_ladder": [0.0, 0.02, 0.05, 0.10, 0.15, 0.20],
            "response_curve_dim": 22,
            "mlp_configs": ["m7_core"],
            "mlp_init_seeds": [0],
        },
        "locked_conditions": ["clean", "contrast x3", "occlusion x3",
                              "fashion_mnist", "kmnist", "emnist_letters"],
        "data_root_note": "torchvision cache kept OUTSIDE OneDrive sync (M7_DATA_ROOT); "
                          "repo data_cache/ is a symlink. Datasets: MNIST, FashionMNIST, "
                          "KMNIST, EMNIST-Letters (torchvision downloads).",
    }
    out = ROOT / "results" / "manifests" / "reproducibility_manifest.json"
    json.dump(m, open(out, "w"), indent=2)
    print(f"wrote {out}")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
