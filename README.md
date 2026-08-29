# Milestone 7 — Correctness Prediction

Research project milestone 7. Predecessors: M3 (`learned-confidence-shift`),
M4 (`generalizable-uncertainty-shift`), M5 (`m5-shift-invariant-confidence`),
M6 (`m6-transferable-confidence`).

**North-star goal (whole project):** build a model that can look at another
classifier's prediction and observable behavior and reliably predict whether
that prediction is *wrong*, before the true label is known, and have that
prediction stay useful under distribution shift and across classifiers.

**M7 question:** M6 showed classifier-agnostic evidence *transfers* across
classifiers but its learned confidence still did not function as a calibrated
`P(prediction is correct)` and did not beat MSP at per-example error ranking
under unseen shift. M7 tests one focused hypothesis about *why*, and whether
fixing it produces a Predicted Correctness Probability (PCP) that is better
calibrated than MSP/temperature-scaled MSP under shift while retaining M6's
cross-classifier transfer.

See [`results/M7_DESIGN.md`](results/M7_DESIGN.md) for the frozen protocol.
Status: **protocol FROZEN** (see results/M7_DESIGN.md Section 14). Implementation + pilot next.
