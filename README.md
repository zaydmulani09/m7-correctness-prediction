# Milestone 7 — Correctness Prediction

Research-project milestone 7. Predecessors: M3 `learned-confidence-shift`,
M4 `generalizable-uncertainty-shift`, M5 `m5-shift-invariant-confidence`,
M6 `m6-transferable-confidence`.

**North-star goal (whole project):** build a model that can look at another
classifier's prediction and observable behaviour and reliably predict
whether that prediction is *wrong*, before the true label is known, and
have that prediction stay useful under distribution shift and across
classifiers.

**M7 question.** M6 showed classifier-agnostic evidence *transfers* across
classifiers, but its learned confidence still did not function as a
calibrated `P(prediction is correct)` and did not beat MSP at per-example
error ranking under unseen shift. M7 reframes the task as **probability
estimation** and tests one unifying hypothesis:

> *Observable classifier behaviour under controlled, label-free
> interventions carries correctness information beyond a single-pass
> confidence score.*

- **H_A (calibration):** probability-first training (proper scoring rule,
  no class rebalancing) + a post-hoc calibration map yields a Predicted
  Correctness Probability better calibrated than raw / temperature / Platt
  MSP under shift, transferring across classifiers.
- **H_B (ranking):** perturbation-response-curve features (a graded
  label-free perturbation ladder → decay slope / AUC / class-switch point
  …) add error-*ranking* information beyond a single forward pass.

## Result

**H_A supported. H_B refuted.** On the locked unseen shifts (contrast ×3 +
occlusion ×3), `m7_core` improves Brier / NLL / ECE over raw MSP, temp-MSP
**and** Platt-MSP — every 95% bootstrap CI (paired over seed × condition)
excludes 0 — without compressing the score range and without a ranking
regression, and the advantage transfers across classifiers with ≤0.002
LOCO gap. But the perturbation-response curves add **nothing** to
error-ranking (incremental value: −0.005 AUROC vs MSP); the small residual
ranking gain (+0.007 AUROC / +0.066 AUPRC) is delivered by M6's existing
behaviour+ensemble evidence under M7's training recipe. M7 is a
**calibration** milestone — the PCP now means what it says under shift,
useful for risk-controlled abstention — not a solution to *ordering*
predictions by wrongness, which sits where M3–M6 left it.

See [`results/M7_DESIGN.md`](results/M7_DESIGN.md) (frozen protocol) and
[`results/MILESTONE7_FINAL_REPORT.md`](results/MILESTONE7_FINAL_REPORT.md).

## Layout

```
configs/milestone7.yaml        frozen config
src/confidence/                response_curve.py, calibration.py,
                               correctness_model.py, feature_configs.py (+ M6 extractors, reused verbatim)
src/evaluation/metrics.py      + NLL, adaptive ECE, calibration slope, decile table, score-spread guard
scripts/                       build_pool → run_pilot → build_eval_features →
                               run_benchmark → run_permutation_null → generate_outputs → audit → write_manifest
tests/                         36 tests (feature/leakage/audit/module)
results/metrics|plots|failure_analysis|manifests
```

Reproduction commands: `results/MILESTONE7_FINAL_REPORT.md` §10.
`M6`'s 5 classifier checkpoints are reused verbatim (internal / controlled
transfer eval — M8 must use fresh classifiers).
