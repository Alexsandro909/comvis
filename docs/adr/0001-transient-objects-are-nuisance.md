# Transient Objects are Nuisance, not Change

The app exists to show inspectors lasting changes to street structure (signs, barriers, construction), so vehicles and people are Transient Objects and never count as a Change, even though VL-CMU-CD and PSCD annotate them as changes. For evaluation we adapt the ground truth: PSCD change pixels labelled vehicle or person are scored as *unchanged*, so flagging a car is a false positive and suppressing it earns credit. VL-CMU-CD, whose labels we cannot split this way, is reported as a secondary benchmark with that mismatch stated.

## Considered Options

- **Follow the dataset definition (vehicles are Change)**: simplest to evaluate, but produces an app that flags every parked car, which is useless for inspection.
- **Ignore vehicle/person pixels during scoring**: avoids penalising, but hides whether suppression actually helps.
