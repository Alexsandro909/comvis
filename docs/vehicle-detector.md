# PSCD vehicle detector

Run `uv run python scripts/train_vehicle_detector.py` after preparing PSCD. The script holds out approximately the final 15% of train panorama location blocks for calibration and omits a 10-panorama buffer on each side of the boundary. It fits the linear SVM on the remaining train locations, then mines hard negatives there and refits. Random and hard-negative windows must avoid the projected PSCD vehicle labels from both photographs of each fitting View. The recorded run used 2,880 fitting Views, 2,099 vehicle crops (4,198 examples after horizontal flips), 23,030 random negatives, and 17,280 hard negatives. The HOG window is 80×64 pixels, the nearest 8-pixel width to the train crops’ median aspect ratio of 1.19 at a height of 64 pixels.

PSCD vehicle annotations cover changed vehicles. Unlabelled vehicles can enter the negative samples and can count as false positives in evaluation. Reported precision is a lower bound with respect to this annotation coverage. The report's `scope` records the limitation, `n_views` counts Image Pairs, and `n_photos` counts Before and After photographs.

The threshold maximizes F0.5 on 560 held-out train Views in location blocks 38–44, with the buffer around panorama 370. The final threshold was **1.138094**. At that fixed threshold and an IoU of at least 0.5, the dev run achieved **2.23% precision** and **1.19% recall** across 600 Views (1,200 photographs), with 76 true positives, 3,326 false positives, and 6,326 missed annotated vehicle instances. Evaluate reads these scores and their scope from `results/detector/vehicle.json`.

On 20 photographs from 10 PSCD dev Views at 1024×768, Transient Object detection took 74 ms median and 80 ms at the 95th percentile for vehicles alone. It took 92 ms median and 98 ms at the 95th percentile for people and vehicles combined (Intel Core i9-13980HX, warmed runs). These timings are per photograph.

## Inspect demo

With `vehicle_hog_svm.joblib` in the configured models directory, select **Dataset pair → PSCD → dev → `00000579_000`**. Use **Robust** with **SIFT** and enable **Show Suppressed Regions**. The silver vehicle alongside the curb is visible in Before and absent from the same location in After. Inspect AppTest verified the overlay label `suppressed: vehicle`. The Suppressed Region at `(195, 634, 66, 55)` was entirely inside the Before vehicle annotation and had zero overlap with the warped After vehicle annotations.

The PSCD images, generated report, and trained model are local artifacts in git-ignored directories.
