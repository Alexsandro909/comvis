import cv2
import numpy as np
import pandas as pd
import streamlit as st

from streetchange import FeatureDetector, Variant, analyze, load_photo, map_bbox

st.title("Inspect")
before_column, after_column = st.columns(2)
with before_column:
    before_upload = st.file_uploader("Before photograph", type=["jpg", "jpeg", "png"], key="before_photo")
with after_column:
    after_upload = st.file_uploader("After photograph", type=["jpg", "jpeg", "png"], key="after_photo")

if before_upload is None or after_upload is None:
    st.stop()

try:
    before = load_photo(before_upload)
    after = load_photo(after_upload)
except (OSError, ValueError):
    st.error("Could not read the Image Pair. Upload valid JPEG or PNG photographs.")
    st.stop()

# Analysis controls apply to both uploaded and dataset Image Pairs.
variant_column, detector_column = st.columns(2)
with variant_column:
    variant = st.selectbox("Pipeline Variant", [Variant.BASELINE, Variant.PLAIN],
                           format_func=lambda value: value.value.title())
with detector_column:
    detector = st.selectbox("Feature detector", list(FeatureDetector),
                            format_func=lambda value: value.value.upper(),
                            disabled=variant == Variant.BASELINE)

result = analyze(before, after, variant=variant, detector=detector)

# Registration results
if result.low_confidence:
    st.warning("Low Confidence: Registration is weak. Review the alignment and Change Regions.")
if result.registration is not None:
    quality = result.registration
    count_column, ratio_column, overlap_column = st.columns(3)
    count_column.metric("Inlier count", quality.inlier_count)
    ratio_column.metric("Inlier ratio", f"{quality.inlier_ratio:.1%}")
    overlap_column.metric("Overlap", f"{quality.overlap:.1%}")
    before_view, after_view = st.columns(2)
    before_view.image(result.before, channels="BGR", caption="Before", width="stretch")
    after_view.image(result.warped_after, channels="BGR", caption="Warped After", width="stretch")
st.caption(f"Analysis runtime {result.runtime_s:.3f} s")

overlay = before.copy()
height, width = before.shape[:2]
mask = cv2.resize(result.mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
rows = []
for rank, region in enumerate(result.regions, start=1):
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

overlay_column, mask_column = st.columns(2)
with overlay_column:
    st.image(overlay, channels="BGR", caption="Change Regions on the Before", width="stretch")
with mask_column:
    st.image(mask * 255, caption="Binary mask", width="stretch")

st.subheader("Change Regions")
if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for rank, region in enumerate(result.regions, start=1):
        x, y, w, h = region.bbox
        height, width = result.before.shape[:2]
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + w), min(height, y + h)
        st.markdown(f"**{rank}. {region.direction.value.title()}**")
        before_crop, after_crop = st.columns(2)
        before_crop.image(result.before[top:bottom, left:right], channels="BGR", caption="Before", width="stretch")
        after_crop.image(result.warped_after[top:bottom, left:right], channels="BGR", caption="Warped After", width="stretch")
else:
    st.info("No Change Regions found.")

