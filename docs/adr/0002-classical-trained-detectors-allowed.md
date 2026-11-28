# Classical trained detectors are allowed for Transient Objects

The original proposal described a "non-trained pipeline", but pixel comparison alone cannot tell a parked car from a new barrier, and ADR-0001 makes vehicles and people Nuisance. We therefore allow pre-deep-learning trained detectors: OpenCV's built-in HOG people detector and our own HOG + linear SVM vehicle detector, trained on vehicle instances from PSCD's training locations only. Neural networks remain out of scope. The detectors only *suppress* Change Regions that fall mostly (≥ 50%) inside a detection; they never create Changes.

## Considered Options

- **Hand-crafted heuristics only** (e.g. car-shaped blobs on the road): keeps the pipeline untrained, but would suppress vehicles poorly and also remove road construction.
- **Haar `cars.xml` cascades from the internet**: no training work, but weak and mostly trained on side-view cars.
