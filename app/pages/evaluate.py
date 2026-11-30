import pandas as pd
import streamlit as st

from streetchange.paths import results_dir


LABELS = {
    "variant": "Pipeline Variant",
    "detector": "Feature detector",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "iou": "IoU",
    "hit_rate": "Change hit rate",
    "false_alarms_per_pair": "False-alarm Change Regions per Image Pair",
    "mean_runtime_s": "Mean runtime (s)",
    "low_confidence_rate": "Low Confidence rate",
    "n_pairs": "Image Pairs",
    "params_id": "Params ID",
}
DATASET_NAMES = {"vlcmucd": "VL-CMU-CD", "pscd": "PSCD"}


st.title("Evaluate")
summary_path = results_dir() / "eval" / "summary.csv"
if not summary_path.is_file():
    st.info("No saved evaluation results. Run `uv run python scripts/evaluate.py` to evaluate test Image Pairs.")
else:
    summary = pd.read_csv(summary_path, dtype={"params_id": str})
    st.caption("Test split. Metrics and runtime are averaged per Image Pair.")
    for dataset, rows in summary.groupby("dataset", sort=False):
        st.subheader(DATASET_NAMES.get(dataset, dataset))
        if dataset == "vlcmucd":
            st.caption("VL-CMU-CD ground truth counts vehicles as changes.")
        table = rows[list(LABELS)].rename(columns=LABELS)
        table["Pipeline Variant"] = table["Pipeline Variant"].str.capitalize()
        table["Feature detector"] = table["Feature detector"].replace({"sift": "SIFT", "orb": "ORB"})
        st.dataframe(table, hide_index=True, width="stretch")
