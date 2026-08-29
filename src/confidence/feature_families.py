"""Assembles the M6 evidence vector from the three classifier-agnostic
families and defines every ablation combination requested by the spec."""
import torch

from src.confidence.behavior import BEHAVIOR_DIM
from src.confidence.ensemble import ENSEMBLE_DIM
from src.confidence.geometry import GEOMETRY_DIM

FULL_DIM = BEHAVIOR_DIM + ENSEMBLE_DIM + GEOMETRY_DIM
assert FULL_DIM == 55

# Fixed column order within the full evidence vector.
BEHAVIOR_SLICE = slice(0, BEHAVIOR_DIM)
ENSEMBLE_SLICE = slice(BEHAVIOR_DIM, BEHAVIOR_DIM + ENSEMBLE_DIM)
GEOMETRY_SLICE = slice(BEHAVIOR_DIM + ENSEMBLE_DIM, FULL_DIM)

FAMILY_COMBOS = {
    "behavior_only": [BEHAVIOR_SLICE],
    "geometry_only": [GEOMETRY_SLICE],
    "ensemble_only": [ENSEMBLE_SLICE],
    "behavior_geometry": [BEHAVIOR_SLICE, GEOMETRY_SLICE],
    "behavior_ensemble": [BEHAVIOR_SLICE, ENSEMBLE_SLICE],
    "geometry_ensemble": [GEOMETRY_SLICE, ENSEMBLE_SLICE],
    "full": [BEHAVIOR_SLICE, ENSEMBLE_SLICE, GEOMETRY_SLICE],
}


def select_family(features: torch.Tensor, family_name: str) -> torch.Tensor:
    slices = FAMILY_COMBOS[family_name]
    return torch.cat([features[:, s] for s in slices], dim=1)


def assemble_evidence(behavior: torch.Tensor, ensemble: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
    out = torch.cat([behavior, ensemble, geometry], dim=1)
    assert out.shape[1] == FULL_DIM
    return out
