import cv2
import numpy as np
import pandas as pd
import streamlit as st

from streetchange import FeatureDetector, Variant, analyze, default_transient_detector, load_photo, map_bbox, score
from streetchange._vehicle import MODEL_FILENAME
from streetchange.datasets import available_datasets, list_pairs, load_pair
from streetchange.paths import models_dir


DATASET_NAMES = {"pscd": "PSCD", "vlcmucd": "VL-CMU-CD"}


def _select_image_pair():
    datasets = available_datasets()
    source = "Upload photographs"
    if datasets:
        source = st.radio("Image Pair source", [source, "Dataset pair"], horizontal=True)
    if source == "Dataset pair":
        dataset = st.selectbox("Dataset", datasets, format_func=lambda name: DATASET_NAMES.get(name, name))
        try:
            pairs_by_split = {
                split: pairs for split in ("dev", "test", "train")
                if (pairs := list_pairs(dataset, split))
            }
            if not pairs_by_split:
                st.info("This dataset has no prepared Image Pairs.")
                st.stop()
            split = st.selectbox("Split", list(pairs_by_split))
            pair_id = st.selectbox("Image Pair", pairs_by_split[split], index=None)
            if pair_id is None:
                st.stop()
            pair = load_pair(dataset, pair_id)
        except (OSError, ValueError) as error:
            st.error(f"Could not load the prepared dataset. {error}")
            st.stop()
        return pair.before, pair.after, pair

    before_column, after_column = st.columns(2)
    with before_column:
        before_upload = st.file_uploader("Before photograph", type=["jpg", "jpeg", "png"], key="before_photo")
    with after_column:
        after_upload = st.file_uploader("After photograph", type=["jpg", "jpeg", "png"], key="after_photo")
    if before_upload is None or after_upload is None:
        st.stop()
    try:
        return load_photo(before_upload), load_photo(after_upload), None
    except (OSError, ValueError):
        st.error("Could not read the Image Pair. Upload valid JPEG or PNG photographs.")
        st.stop()


def _show_dataset_scores(result, pair):
    height, width = result.mask.shape
    size = (width, height)
    gt = cv2.resize(pair.gt.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) != 0
    valid = cv2.resize(pair.valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) != 0
    scores = score(result, gt, valid)
    metrics = [("Precision", scores.precision), ("Recall", scores.recall), ("F1", scores.f1), ("IoU", scores.iou)]
    for column, (label, value) in zip(st.columns(len(metrics)), metrics):
        column.metric(label, f"{value:.3f}")
    if pair.dataset == "vlcmucd":
        st.caption("VL-CMU-CD ground truth includes vehicles and people as changes.")
    elif pair.dataset == "pscd":
        st.caption("PSCD ground truth treats vehicle and person labels as unchanged.")

def _original_aligned_after(after, before_shape, result):
    height, width = before_shape[:2]
    registration = result.registration
    if registration is None or registration.inlier_count == 0:
        if after.shape[:2] == (height, width):
            return after
        return cv2.resize(after, (width, height))

    working_height, working_width = result.before.shape[:2]
    after_height, after_width = after.shape[:2]
    before_x, before_y = width / working_width, height / working_height
    after_x, after_y = working_width / after_width, working_height / after_height

    # OpenCV resize maps pixel centers between the original and working grids.
    after_to_working = np.array([
        [after_x, 0, (after_x - 1) / 2],
        [0, after_y, (after_y - 1) / 2],
        [0, 0, 1],
    ])
    working_to_before = np.array([
        [before_x, 0, (before_x - 1) / 2],
        [0, before_y, (before_y - 1) / 2],
        [0, 0, 1],
    ])
    homography = working_to_before @ registration.homography @ after_to_working
    return cv2.warpPerspective(after, homography, (width, height))


st.title("Inspect")
before, after, dataset_pair = _select_image_pair()

# Analysis controls apply to both uploaded and dataset Image Pairs.
variant_column, detector_column = st.columns(2)
with variant_column:
    variant = st.selectbox("Pipeline Variant", list(Variant), index=list(Variant).index(Variant.ROBUST),
                           format_func=lambda value: value.value.title())
with detector_column:
    detector = st.selectbox("Feature detector", list(FeatureDetector),
                            format_func=lambda value: value.value.upper(),
                            disabled=variant == Variant.BASELINE)

if variant == Variant.ROBUST and not (models_dir() / MODEL_FILENAME).is_file():
    st.info("Vehicle suppression is off. Run `uv run python scripts/train_vehicle_detector.py` to train the model.")

result = analyze(before, after, variant=variant, detector=detector,
                 transient_detector=default_transient_detector() if variant == Variant.ROBUST else None)

aligned_after = _original_aligned_after(after, before.shape, result)

# Registration results
show_regions = True
if result.low_confidence:
    if result.registration.inlier_count == 0:
        st.warning("Low Confidence: these photographs could not be aligned (no plausible Registration found).")
    else:
        st.warning("Low Confidence: Registration is too weak for the Change Regions to be trusted.")
    show_regions = st.toggle("Show Change Regions anyway", value=False)
if result.registration is not None:
    quality = result.registration
    count_column, ratio_column, overlap_column = st.columns(3)
    count_column.metric("Inlier count", quality.inlier_count)
    ratio_column.metric("Inlier ratio", f"{quality.inlier_ratio:.1%}")
    overlap_column.metric("Overlap", f"{quality.overlap:.1%}")
    before_view, after_view = st.columns(2)
    before_view.image(before, channels="BGR", caption="Before", width="stretch")
    after_view.image(aligned_after, channels="BGR", caption="Warped After", width="stretch")
st.caption(f"Analysis runtime {result.runtime_s:.3f} s")

overlay = before.copy()
height, width = before.shape[:2]
mask = cv2.resize(result.mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
if st.toggle("Show Suppressed Regions", value=False):
    for item in result.suppressed:
        x, y, w, h = map_bbox(item.region.bbox, result.scale, original_size=(width, height))
        cv2.rectangle(overlay, (x, y), (min(width - 1, x + w - 1), min(height - 1, y + h - 1)), (128, 128, 128), 2)
        label = item.label
        font, font_scale = cv2.FONT_HERSHEY_SIMPLEX, 0.5
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, 1)
        if text_width >= width or text_height + baseline >= height:
            font_scale *= min((width - 1) / text_width, (height - 1) / (text_height + baseline))
            (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, 1)
        label_x = max(0, min(x, width - text_width))
        label_y = max(text_height, min(y - 4, height - baseline - 1))
        cv2.putText(overlay, label, (label_x, label_y), font, font_scale, (128, 128, 128), 1, cv2.LINE_AA)
rows = []
for rank, region in enumerate(result.regions if show_regions else [], start=1):
    x, y, box_width, box_height = map_bbox(region.bbox, result.scale, original_size=(width, height))
    right = min(width - 1, x + max(1, box_width) - 1)
    bottom = min(height - 1, y + max(1, box_height) - 1)
    cv2.rectangle(overlay, (x, y), (right, bottom), (0, 190, 255), 2)
    rows.append({
        "Rank": rank,
        "Bounding box (x, y, w, h)": f"({x}, {y}, {box_width}, {box_height})",
        "Area (working px)": region.area,
        "Score": region.score,
        "Direction": region.direction.value.title(),
    })

columns = st.columns(2 if dataset_pair is None else 3)
overlay_column, mask_column = columns[:2]
with overlay_column:
    st.image(overlay, channels="BGR", caption="Change Regions on the Before", width="stretch")
if dataset_pair is None:
    mask_column.image(mask * 255, caption="Binary mask", width="stretch")
else:
    mask_column.image(mask * 255, caption="Prediction", width="stretch")
    columns[2].image(dataset_pair.gt.astype(np.uint8) * 255, caption="Ground truth", width="stretch")
    _show_dataset_scores(result, dataset_pair)

if not show_regions:
    st.stop()
st.subheader("Change Regions")
if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for rank, region in enumerate(result.regions, start=1):
        x, y, w, h = map_bbox(region.bbox, result.scale, original_size=(width, height))
        st.markdown(f"**{rank}. {region.direction.value.title()}**")
        before_crop, after_crop = st.columns(2)
        before_crop.image(before[y:y + h, x:x + w], channels="BGR", caption="Before", width="stretch")
        after_crop.image(aligned_after[y:y + h, x:x + w], channels="BGR", caption="Warped After", width="stretch")
else:
    st.info("No Change Regions found.")

