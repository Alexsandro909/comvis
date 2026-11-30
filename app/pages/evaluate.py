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


def show_photometric(path, run):
    st.subheader("Photometric Nuisance")
    try:
        provenance = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        matches = (
            bool(run.get("created"))
            and provenance.get("created") == run["created"]
            and provenance.get("split") == run.get("split") == "test"
            and provenance.get("datasets") == run.get("datasets")
            and provenance.get("n_pairs", 0) > 0
            and bool(provenance.get("strengths"))
        )
    except (OSError, ValueError, AttributeError, TypeError):
        matches = False
    if not matches or not path.is_file():
        st.info("No saved photometric experiment for this run. Run `uv run python scripts/evaluate.py` to generate it.")
        return

    curves = pd.read_csv(path)
    count = provenance["n_pairs"]
    st.caption(f"Mean F1 over {count} test Image Pairs. The Nuisance is applied to the After.")
    for (dataset, kind), rows in curves.groupby(["dataset", "kind"], sort=False):
        st.markdown(f"**{DATASET_NAMES.get(dataset, dataset)}: {kind.capitalize()}**")
        rows = rows.copy()
        variants = rows["variant"].str.capitalize()
        detector = rows["detector"]
        rows["Pipeline Variant"] = variants.where(detector == "none", variants + " (" + detector.str.upper() + ")")
        chart = rows.groupby(["strength", "Pipeline Variant"])["f1"].mean().unstack()
        st.line_chart(chart, x_label="Strength", y_label="Mean F1")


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
directory = None
run = {}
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


synthetic_folder = "synthetic-partial" if directory == root / "eval-partial" else "synthetic"
show_photometric(root / synthetic_folder / "photometric.csv", run)
