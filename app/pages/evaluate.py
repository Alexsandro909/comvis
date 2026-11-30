import json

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
root = results_dir()
saved_runs = {
    label: directory
    for label, directory in (
        ("Full evaluation", root / "eval"),
        ("Partial evaluation", root / "eval-partial"),
    )
    if (directory / "summary.csv").is_file()
}
if not saved_runs:
    st.info("No saved evaluation results. Run `uv run python scripts/evaluate.py` to evaluate test Image Pairs.")
else:
    if len(saved_runs) > 1:
        directory = saved_runs[st.selectbox("Saved run", list(saved_runs))]
    else:
        directory = next(iter(saved_runs.values()))

    manifest = directory / "run.json"
    run = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    limit = run.get("limit")
    dataset_filter = run.get("dataset_filter")
    scope = []
    if limit is not None:
        unit = "Image Pair" if limit == 1 else "Image Pairs"
        scope.append(f"{limit} {unit} per dataset")
    if dataset_filter is not None:
        scope.append(f"{DATASET_NAMES.get(dataset_filter, dataset_filter)} only")
    if scope:
        st.warning("Partial run: " + ", ".join(scope))

    summary = pd.read_csv(directory / "summary.csv", dtype={"params_id": str})
    st.caption("Test split. Metrics and runtime are averaged per Image Pair.")
    for dataset, rows in summary.groupby("dataset", sort=False):
        st.subheader(DATASET_NAMES.get(dataset, dataset))
        if dataset == "vlcmucd":
            st.caption("VL-CMU-CD ground truth counts vehicles as changes.")
        table = rows[list(LABELS)].rename(columns=LABELS)
        table["Pipeline Variant"] = table["Pipeline Variant"].str.capitalize()
        table["Feature detector"] = table["Feature detector"].replace({"sift": "SIFT", "orb": "ORB"})
        st.dataframe(table, hide_index=True, width="stretch")


st.subheader("Photometric Nuisance")
photometric_path = root / "synthetic" / "photometric.csv"
photometric_manifest = photometric_path.with_suffix(".json")
if not photometric_path.is_file() or not photometric_manifest.is_file():
    st.info("No saved photometric experiment. Run the full evaluation to generate it.")
else:
    provenance = json.loads(photometric_manifest.read_text(encoding="utf-8"))
    st.caption(f"Test split ? {provenance['n_pairs']} Image Pairs ? created {provenance['created']}")
    curves = pd.read_csv(photometric_path)
    st.caption("Mean F1 across sampled test Image Pairs; the Nuisance is applied to the After.")
    for (dataset, kind), rows in curves.groupby(["dataset", "kind"], sort=False):
        st.markdown(f"**{DATASET_NAMES.get(dataset, dataset)} ? {kind.capitalize()}**")
        rows = rows.copy()
        rows["Pipeline Variant"] = rows["variant"].str.capitalize() + " (" + rows["detector"].str.upper() + ")"
        chart = rows.groupby(["strength", "Pipeline Variant"])["f1"].mean().unstack()
        st.line_chart(chart, x_label="Strength", y_label="Mean F1")
