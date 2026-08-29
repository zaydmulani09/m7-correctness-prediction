"""Locked evaluation conditions (purpose C): clean MNIST test, contrast,
occlusion (unseen), Fashion-MNIST + KMNIST (semantic OOD). None of this
data may be used for training or model selection."""
from src.data.shifts import apply_shift


def build_eval_conditions(test_x, test_y, fmnist_x, fmnist_y, kmnist_x, kmnist_y, shift_cfg, seed):
    conditions = [{"name": "clean", "images": test_x, "labels": test_y, "is_ood": False}]
    for shift_name, spec in shift_cfg["unseen"].items():
        for sev in spec["severities"]:
            shifted = apply_shift(shift_name, test_x, sev, seed=seed)
            conditions.append({"name": f"{shift_name}_sev{sev}", "shift_type": shift_name, "severity": sev,
                                "images": shifted, "labels": test_y, "is_ood": False})
    conditions.append({"name": "fashion_mnist_ood", "images": fmnist_x, "labels": fmnist_y, "is_ood": True})
    conditions.append({"name": "kmnist_ood", "images": kmnist_x, "labels": kmnist_y, "is_ood": True})
    return conditions
