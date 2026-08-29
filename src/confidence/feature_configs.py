"""Frozen M7 feature-config list (M7_DESIGN.md Sec 5.4).

Every config is assembled from named blocks that build_features.py caches
per classifier seed:
    msp        [N, 1]    max softmax prob
    behavior   [N, 38]   M6 behaviour family (verbatim)
    ensemble   [N, 9]    M6 ensemble-disagreement family (verbatim)
    geometry   [N, 8]    M6 geometric-novelty family (verbatim)
    response   [N, 22]   M7 perturbation-response-curve family (new)
    single_unc [N, 20]   M5-best uncertainty set (13 single-pass + 7 MC)
    env        [N, 12]   environment aggregates (ablation only; eval-time)

`simple_unc` is a fixed 8-scalar slice of `behavior`: familiar single-pass
uncertainty and nothing else -- the control that isolates whether an M7
gain comes from response *behaviour* or merely from more uncertainty
statistics.
"""
import numpy as np

# indices into the 38-dim behaviour block (see src/confidence/behavior.py
# SINGLE_PASS_NAMES): msp, entropy, normalized_entropy, top1_2_margin,
# prob_variance, gini_impurity, logit_margin, logit_range
SIMPLE_UNC_BEHAVIOR_IDX = [0, 5, 6, 3, 7, 8, 9, 10]


def _b(blocks, name):
    x = blocks[name]
    return np.asarray(x, dtype=float)


def assemble(blocks: dict, config: str) -> np.ndarray:
    """blocks: dict of name -> [N, d] arrays (numpy or tensor-like)."""
    beh = _b(blocks, "behavior")
    msp = beh[:, [0]]
    simple_unc = beh[:, SIMPLE_UNC_BEHAVIOR_IDX]

    table = {
        "msp": msp,
        "simple_unc": simple_unc,
        "msp_unc": _b(blocks, "single_unc"),
        "m6_behavior": beh,
        "m6_behavior_ensemble": np.concatenate([beh, _b(blocks, "ensemble")], axis=1),
        "m6_full": np.concatenate([beh, _b(blocks, "ensemble"), _b(blocks, "geometry")], axis=1),
        "resp": _b(blocks, "response"),
        "resp_msp": np.concatenate([msp, _b(blocks, "response")], axis=1),
        "simple_unc_resp": np.concatenate([simple_unc, _b(blocks, "response")], axis=1),
        "m7_core": np.concatenate([beh, _b(blocks, "ensemble"), _b(blocks, "response")], axis=1),
        "m7_core_geom": np.concatenate(
            [beh, _b(blocks, "ensemble"), _b(blocks, "response"), _b(blocks, "geometry")], axis=1),
    }
    if "env" in blocks:
        table["m7_core_env"] = np.concatenate(
            [beh, _b(blocks, "ensemble"), _b(blocks, "response"), _b(blocks, "env")], axis=1)

    if config not in table:
        raise KeyError(f"unknown feature config '{config}'. known: {sorted(table)}")
    return table[config]


# configs that never require the (eval-time) env block
PILOT_CONFIGS = [
    "msp", "simple_unc", "msp_unc", "m6_behavior", "m6_behavior_ensemble",
    "m6_full", "resp", "resp_msp", "simple_unc_resp", "m7_core", "m7_core_geom",
]

# nested ladder for the incremental-value analysis (M7_DESIGN.md Sec 9.8)
INCREMENTAL_LADDER = [
    ("msp", ["msp"]),
    ("+simple_unc", ["msp", "simple_unc"]),
    ("+m6_behavior_ensemble", ["msp", "behavior", "ensemble"]),
    ("+response_curve", ["msp", "response"]),
    ("+response+m6", ["msp", "behavior", "ensemble", "response"]),
]


def assemble_blocks(blocks: dict, names: list) -> np.ndarray:
    beh = _b(blocks, "behavior")
    parts = []
    for nm in names:
        if nm == "msp":
            parts.append(beh[:, [0]])
        elif nm == "simple_unc":
            parts.append(beh[:, SIMPLE_UNC_BEHAVIOR_IDX])
        elif nm == "behavior":
            parts.append(beh)
        else:
            parts.append(_b(blocks, nm))
    return np.concatenate(parts, axis=1)
