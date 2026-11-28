import cv2
import numpy as np
import pandas as pd
import streamlit as st

from streetchange import Variant, analyze, load_photo, map_bbox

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

result = analyze(before, after, variant=Variant.BASELINE)
st.caption("Baseline Pipeline Variant")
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
    })

overlay_column, mask_column = st.columns(2)
with overlay_column:
    st.image(overlay, channels="BGR", caption="Change Regions on the Before", width="stretch")
with mask_column:
    st.image(mask * 255, caption="Binary mask", width="stretch")

st.subheader("Change Regions")
if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
else:
    st.info("No Change Regions found.")
