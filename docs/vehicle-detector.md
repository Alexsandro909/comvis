# PSCD vehicle detector

Run `uv run python scripts/train_vehicle_detector.py` after preparing PSCD. The script reads train crops and Views, fits the linear SVM, mines vehicle-free hard negatives from train Views, and refits before opening dev Views. It used 2,880 train crops (5,760 examples with horizontal flips), 28,789 random negatives, and 21,600 hard negatives in the recorded run. The HOG window is 80×64 pixels, the nearest 8-pixel width to the train crops’ median aspect ratio of 1.19 at a height of 64 pixels.

The script selects the score threshold that maximizes F0.5 on dev to give precision more weight than recall. At the selected threshold of 1.0941 and an IoU of at least 0.5, the run achieved **2.57% precision** and **1.62% recall** across 1,200 dev Views, with 104 true positives, 3,938 false positives, and 6,298 missed vehicle instances. These scores show that suppression is unreliable across the full dev split. Evaluate reads the scores from `results/detector/vehicle.json`.

On 20 PSCD dev Views at 1024×768, the vehicle detector took 71 ms median and 72 ms at the 95th percentile. The combined people and vehicle detector took 89 ms median and 90 ms at the 95th percentile on the same Views (Intel Core i9-13980HX, warmed runs). These timings are per View for Transient Object detection.

## Inspect demo

With `vehicle_hog_svm.joblib` in the configured models directory, select **Dataset pair → PSCD → dev → `00000579_000`**. Use **Robust** with **SIFT** and enable **Show Suppressed Regions**. The silver vehicle alongside the curb is visible in Before and absent from the same location in After. Inspect AppTest verified the overlay label `suppressed: vehicle`. The Suppressed Region at `(195, 634, 66, 55)` was entirely inside the Before vehicle annotation and had zero overlap with the warped After vehicle annotations.

The PSCD images, generated report, and trained model are local artifacts in git-ignored directories.
