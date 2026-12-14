# Shared contracts

The interfaces, file layouts and conventions that several tickets of spec #1 share. Code written by one ticket and read by another meets here. Add to it freely (new fields with defaults, new optional columns); never rename or remove an entry without updating every user and this file in the same change.

Vocabulary follows `GLOSSARY.md`.

## Project layout

```
pyproject.toml            uv project, Python 3.11, package "streetchange" (src layout)
src/streetchange/         core package: NO streamlit import anywhere (a test enforces it)
app/streamlit_app.py      Streamlit entry: st.navigation over the two pages
app/pages/inspect.py      Inspect mode
app/pages/evaluate.py     Evaluate mode (reads results/ only, never computes)
scripts/                  one file per command, run as `uv run python scripts/<name>.py`
  smoke_app.py            gate: runs every page headlessly via streamlit.testing.v1.AppTest, exits non-zero on any exception
  prepare_vlcmucd.py  prepare_pscd.py  train_vehicle_detector.py  tune.py  evaluate.py
tests/                    pytest; synthetic Image Pairs only, never real datasets
tests/synth.py            shared synthetic-scene helpers (textured scene, paste square, warp, shadow ...)
params/tuned.json         committed: dev-tuned Params per Pipeline Variant (written by scripts/tune.py)
data/  results/  models/  git-ignored
```

Launch the app: `uv run streamlit run app/streamlit_app.py`.

Paths: `data/`, `results/` and `models/` resolve relative to the current working directory, overridable with the env vars `STREETCHANGE_DATA`, `STREETCHANGE_RESULTS`, `STREETCHANGE_MODELS`. One helper, `streetchange.paths`, owns this resolution.

## Conventions

- Images are `numpy.ndarray` uint8, BGR, shape (H, W, 3), the OpenCV convention. Masks are `numpy.ndarray` bool, shape (H, W).
- Boxes are `(x, y, w, h)` ints in pixel coordinates.
- A homography maps **After pixel coordinates → Before pixel coordinates**, so `cv2.warpPerspective(after, H, (W, H_px))` gives the warped After. True homographies from the synthetic experiments use the same direction.
- Enums are `enum.StrEnum`, so their values serialise as plain strings in CSV/JSON.

## Core package public API (`import streetchange`)

Everything below is re-exported from `streetchange/__init__.py`. Internal modules (registration, change cues, regions) are private and may change freely; tests never import them.

```python
class Variant(StrEnum):          BASELINE = "baseline"; PLAIN = "plain"; ROBUST = "robust"
class FeatureDetector(StrEnum):  SIFT = "sift"; ORB = "orb"
class Direction(StrEnum):        APPEARED = "appeared"; DISAPPEARED = "disappeared"; MODIFIED = "modified"
class TransientKind(StrEnum):    VEHICLE = "vehicle"; PERSON = "person"

@dataclass(frozen=True, eq=False)
class ChangeRegion:
    bbox: tuple[int, int, int, int]   # x, y, w, h in working Before coordinates
    area: int                          # pixel count of the region itself (not the bbox)
    score: float                       # in [0, 1]; higher = more certain
    mask: np.ndarray                   # bool, shape (h, w): the region's pixels inside bbox
    direction: Direction | None = None # None until ticket #6 fills it

@dataclass(frozen=True, eq=False)
class SuppressedRegion:
    region: ChangeRegion
    reason: TransientKind

@dataclass(frozen=True)
class TransientBox:
    bbox: tuple[int, int, int, int]
    kind: TransientKind
    score: float = 1.0

class TransientObjectDetector(Protocol):
    def detect(self, image: np.ndarray) -> list[TransientBox]: ...
    # image: BGR at working resolution; boxes in that image's coordinates

@dataclass(frozen=True, eq=False)
class RegistrationQuality:
    inlier_count: int
    inlier_ratio: float     # MAGSAC inliers / matches surviving the ratio test; 0.0 if none
    overlap: float          # fraction of Before pixels covered by the warped After, in [0, 1]
    homography: np.ndarray  # 3x3 float64, After -> Before, working coordinates

@dataclass(eq=False)
class Analysis:
    variant: Variant
    detector: FeatureDetector | None     # None for Baseline
    before: np.ndarray                   # working-resolution Before
    warped_after: np.ndarray             # After aligned onto the Before (Baseline: just resized)
    mask: np.ndarray                     # bool: union of `regions` pixels (Suppressed Regions excluded)
    valid: np.ndarray                    # bool: overlap minus eroded warp borders (Baseline: all True)
    regions: list[ChangeRegion]          # ranked by score, highest first
    suppressed: list[SuppressedRegion]
    registration: RegistrationQuality | None   # None for Baseline
    low_confidence: bool                 # always False for Baseline
    scale: float                         # original Before long side / working long side
    runtime_s: float                     # wall time of analyze()
    params: Params

def analyze(before: np.ndarray, after: np.ndarray, *,
            variant: Variant = Variant.ROBUST,
            detector: FeatureDetector = FeatureDetector.SIFT,
            params: Params | None = None,                     # None -> load_params(variant)
            transient_detector: TransientObjectDetector | None = None,
            homography: np.ndarray | None = None,             # experiments only: fixed After->Before H
            ) -> Analysis
```

Rules for `analyze`:

- **Working resolution**: the Before is resized so its long side is `params.working_long_side` (1024); the After is resized to the Before's working (W, H). Every Analysis field is in working Before coordinates; `scale` maps back to the original photo (`map_bbox(bbox, scale)` helper).
- **Registration** (Plain, Robust): on any failure (too few matches, no homography, estimated homography fails the geometry check), use the identity homography with `inlier_count=0`, `inlier_ratio=0.0`, and set `low_confidence=True`. **Low Confidence** when `inlier_count < params.min_inliers` or `overlap < params.min_overlap`. Low Confidence never removes Change Regions. Estimated homographies must map the After corners to a convex quadrilateral with area ratio in `[params.min_warp_area_ratio, 1 / params.min_warp_area_ratio]` and normalised perspective terms within `params.max_warp_perspective`. Registration uses MAGSAC, RootSIFT descriptors for SIFT, and a sky detection mask when `params.registration_sky_mask=True` (falling back to no mask if fewer than 5% of pixels remain). Inspect hides Change Region boxes, the table and crops under Low Confidence by default; a toggle shows them anyway.
- **Valid region**: warped-After coverage eroded by `params.border_erode_px`. Change pixels outside it are dropped before regions are extracted, so warp borders never become Change Regions.
- **Fixed homography** (experiments only): when `homography` is given for Plain or Robust, feature Registration is skipped and that 3x3 After→Before homography in working coordinates is used (typically `analysis.registration.homography` from an unperturbed run). `RegistrationQuality` then reports `inlier_count=0`, `inlier_ratio=0.0`, the real `overlap`, the given homography, and `low_confidence` uses overlap only. Ignored for Baseline. The app never passes it.
- **Nuisance masking** (Robust only): when `params.nuisance_mask=True`, clear sky-in-both and vegetation-in-both pixels after comparison and before Change Region extraction. Plain and Baseline are unchanged.
- **Transient Objects**: `transient_detector=None` means no suppression. It is ignored for Baseline and Plain. Detection runs on `before` and on `warped_after`. A Change Region with at least `params.suppress_overlap` (0.5) of its area inside any single box becomes a Suppressed Region; when several boxes qualify, the reason comes from the box covering most of it. Detectors never create Change Regions. The app and the evaluation run pass `default_transient_detector()` for Robust; tests pass fakes.

### Params

One frozen dataclass `Params` with a default for every field, shared by all variants (each variant reads only the fields it uses). SIFT and ORB within a variant use the same Params, so post-Registration settings are always shared.

- Add fields with defaults; never rename them. Fields so far: `working_long_side=1024`, `min_inliers=15`, `min_overlap=0.5`, `border_erode_px`, `suppress_overlap=0.5`, `min_warp_area_ratio=0.5`, `max_warp_perspective=0.3`, `registration_sky_mask=True`, `nuisance_mask=True`; tickets add the rest (thresholds, kernel sizes, ratio test, RANSAC threshold, minimum region area ...).
- `Params.to_dict()`, `Params.from_dict(d)` (unknown keys ignored), `Params.id()`: an 8-hex-character hash of `to_dict()`, shown in Evaluate.
- `load_params(variant, path="params/tuned.json") -> Params`: the tuned set for that variant, or defaults when the file or the variant is missing.
- `params/tuned.json`: `{"_meta": {"dataset": ..., "split": "dev", "created": ...}, "baseline": {...}, "plain": {...}, "robust": {...}}`.

### Scoring (second seam)

```python
@dataclass(frozen=True)
class Scores:
    precision: float; recall: float; f1: float; iou: float
    tp: int; fp: int; fn: int
    hit_rate: float | None       # None when the ground truth has no change instance
    false_alarms: int            # Change Regions overlapping no ground-truth change pixel

def score(prediction: Analysis | np.ndarray, gt: np.ndarray, valid: np.ndarray, *,
          regions: list[ChangeRegion] | None = None,   # required for hit_rate/false_alarms when prediction is a mask
          gt_instances: np.ndarray | None = None,      # int label map; None -> 8-connected components of gt
          ) -> Scores

def corner_error(h_est: np.ndarray, h_true: np.ndarray, size: tuple[int, int], *,
                 threshold_px: float = 5.0) -> tuple[float, bool]
```

- Shapes must match the prediction mask. Callers resize ground truth and valid masks to the working resolution with nearest-neighbour interpolation.
- Pixels count only where `valid` (and, when an Analysis is given, also `analysis.valid`).
- Zero-division: no predicted pixels → precision 1.0 if fn == 0, else 0.0. No ground-truth pixels → recall 1.0 if fp == 0, else 0.0. f1 = 0 when p + r == 0. iou = tp / (tp + fp + fn), 1.0 when the denominator is 0.
- An instance is hit when any Change Region covers at least one of its valid pixels. Instances with no valid pixel are unscorable and left out of `hit_rate` entirely (numerator and denominator); `hit_rate` is `None` when no scorable instance remains.
- `false_alarms` checks overlap against all ground-truth Change pixels, valid or not: a region touching any ground-truth Change pixel is not a false alarm.
- `corner_error`: mean Euclidean distance between `h_est` and `h_true` applied to the four corners (0,0), (w-1,0), (w-1,h-1), (0,h-1) of an After of `size=(w, h)`; success when it is at most `threshold_px`.

### Other public helpers

- `load_photo(file_or_path) -> np.ndarray`: decodes a photograph to BGR with EXIF orientation applied (Pillow `ImageOps.exif_transpose`).
- `default_transient_detector(models_dir=None) -> TransientObjectDetector`: OpenCV HOG people detector, plus the vehicle detector when `models/vehicle_hog_svm.joblib` exists.
- `streetchange.datasets`: `available_datasets()`, `list_pairs(dataset, split=None) -> list[str]`, `load_pair(dataset, pair_id) -> DatasetPair` with fields `dataset, pair_id, before, after, gt (bool), valid (bool), instances (int array or None), meta (dict)`.
- `streetchange.perturb`: `geometric(image, kind, magnitude, seed=0) -> (after, h_true)` with kind in `translation` (px) | `rotation` (deg) | `scale` (factor), output the same size as the input; `photometric(image, kind, strength, seed=0) -> image` with kind in `brightness` | `gamma` | `shadow`, strength in [0, 1] with 0 meaning unchanged.

## Prepared dataset layout (`data/prepared/`)

```
data/raw/VL-CMU-CD/ ...            as downloaded (never modified)
data/raw/PSCD/ ...                 as downloaded (never modified)
data/prepared/<dataset>/           dataset is "vlcmucd" or "pscd"
    split.json                     {"<pair_id>": "train" | "dev" | "test", ...}
    split_buffer.json              PSCD only: split boundaries, buffer and revisit drops, and final counts
    pairs/<pair_id>/
        before.png  after.png      8-bit colour, written with cv2.imwrite
        gt.png                     uint8, 255 = Change, 0 = unchanged (PSCD: adapted per ADR-0001)
        valid.png                  uint8, 255 = scored pixel, 0 = excluded (sky, unannotated, privacy, sensor mask)
        instances.png              optional, uint16 instance id, 0 = none
        meta.json                  {"dataset", "pair_id", "location", ...}
    vehicles/train/*.png           PSCD only: vehicle instance crops from the train split
```

All Views of one panorama pair (PSCD) and all pairs of one sequence (VL-CMU-CD) share a split.
PSCD partitions contiguous 10-index location blocks and buffers 10 panorama indices on each side of each boundary by default.
Cross-split visual revisits with at least 40 RANSAC inliers by default drop the train panorama when train is involved.
Between dev and test, the split with more panorama pairs after buffering supplies the drop, with ties resolved in favor of keeping dev.
Boundary selection targets 60/20/20 within three percentage points per split after both kinds of drops.
The report records the selected boundary indices and final panorama-pair and View counts for each split.
When no sensor mask is supplied, PSCD estimates the sensor footprint from retained train panorama pairs only.

## Results layout (`results/`, read by Evaluate)

```
results/eval/run.json              {"created", "split": "test", "datasets": [...], "limit": null, "dataset_filter": null,
                                    "params": {"<variant>": {..., "id": "<Params.id()>"}}}
results/eval-partial/ ...          same three files for `--limit` / `--dataset` runs (limit / dataset_filter set)
results/eval/per_pair.csv          dataset,pair_id,variant,detector,precision,recall,f1,iou,hit_rate,false_alarms,
                                   runtime_s,low_confidence,inlier_count,inlier_ratio,overlap,n_regions,n_suppressed,params_id
results/eval/summary.csv           dataset,variant,detector,precision,recall,f1,iou,hit_rate,false_alarms_per_pair,
                                   mean_runtime_s,low_confidence_rate,n_pairs,params_id
results/synthetic/geometric.csv    detector,kind,magnitude,pair_id,corner_error_px,success,runtime_s
results/synthetic/geometric.json   provenance sidecar: {"created" (= run.json created), "datasets", "split": "dev", "n_pairs", "magnitudes"}; Evaluate shows a synthetic CSV only with a matching sidecar
results/synthetic/photometric.json same sidecar pattern for photometric.csv
results/synthetic-partial/ ...     synthetic output of --limit / --dataset runs
results/synthetic/photometric.csv  dataset,variant,detector,kind,strength,pair_id,precision,recall,f1,iou
results/detector/vehicle.json      {"split": "dev", "precision", "recall", "n_positive", "n_negative", "scope", "model_sha256", ...}
                                   (threshold chosen on a train calibration slice; dev measured once at it)
results/worst/<dataset>/<variant>-<detector>/<rank>_<pair_id>/
                                   before.png after.png gt.png prediction.png suppressed.png info.json
                                   info.json: {"rank", "pair_id", "f1", "created" (= run.json created),
                                   "suppressed_reasons": ["person" | "vehicle", ...], ...}
results/worst-partial/ ...         worst-case output of --limit / --dataset runs
```

- run.json also carries `vehicle_model`: {"loaded": bool, "sha256": str | null} (the vehicle model Robust used in that run). Evaluate shows vehicle precision/recall beside a run's suppression results only when `vehicle.json.model_sha256` equals `run.json.vehicle_model.sha256`; otherwise it says the report belongs to a different model, or that the run was people-only. Evaluate reads `results/` only, never `models/`.
- Synthetic CSVs are shown only when a run.json exists and the sidecar's `created` matches it. Geometric results are shown per dataset (dataset taken from the CSV's `dataset` column, or derived from `pair_id`).
- run.json also carries `worst_count` (examples kept per dataset × variant × detector). Evaluate shows a worst-case example only when its `created` matches run.json; a rerun replaces the previous examples instead of adding to them.
- Suppressed Region labels are exactly `suppressed: person` / `suppressed: vehicle` (`SuppressedRegion.label`) in Inspect and in saved overlays.

- `detector` is `"none"` for Baseline. Summary metrics are means over Image Pairs (`hit_rate` ignores pairs where it is None).
- Models: `models/vehicle_hog_svm.joblib`.
