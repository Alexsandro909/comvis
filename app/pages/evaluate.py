import json

import pandas as pd
import numpy as np
import plotly.express as px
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
            and isinstance(provenance.get("datasets"), dict)
            and set(provenance["datasets"]) == set(run.get("datasets", []))
            and provenance.get("n_pairs", 0) > 0
            and bool(provenance.get("strengths"))
        )
    except (OSError, ValueError, AttributeError, TypeError):
        matches = False
    if not matches or not path.is_file():
        st.info("No saved photometric experiment for this run. Run `uv run python scripts/evaluate.py` to generate it.")
        return

    curves = pd.read_csv(path)
    method = "The Nuisance is applied to the After."
    if provenance.get("registration") == "fixed":
        method += " For Plain and Robust, Registration is held fixed at the unperturbed alignment."
    st.caption(method)
    for (dataset, kind), rows in curves.groupby(["dataset", "kind"], sort=False):
        st.markdown(f"**{DATASET_NAMES.get(dataset, dataset)}: {kind.capitalize()}**")
        count = provenance["datasets"][dataset]
        unit = "Image Pair" if count == 1 else "Image Pairs"
        caption = f"Mean F1 over {count} test {unit}."
        if dataset == "vlcmucd":
            caption += " VL-CMU-CD ground truth counts vehicles as changes."
        st.caption(caption)
        rows = rows.copy()
        variants = rows["variant"].str.capitalize()
        detector = rows["detector"]
        rows["Pipeline Variant"] = variants.where(detector == "none", variants + " (" + detector.str.upper() + ")")
        chart = rows.groupby(["strength", "Pipeline Variant"])["f1"].mean().unstack()
        st.line_chart(chart, x_label="Strength", y_label="Mean F1")


st.title("Evaluate")
root = results_dir()
vehicle_report = root / "detector" / "vehicle.json"
if vehicle_report.is_file():
    vehicle = json.loads(vehicle_report.read_text(encoding="utf-8"))
    st.subheader("Vehicle detector")
    precision, recall = st.columns(2)
    precision.metric("Precision", f"{vehicle['precision']:.1%}")
    recall.metric("Recall", f"{vehicle['recall']:.1%}")
    st.caption(f"PSCD {vehicle['split']} split at IoU ≥ 0.5. "
               f"{vehicle['n_positive']:,} annotated vehicle instances.")
    if vehicle.get("scope"):
        st.caption(vehicle["scope"])

selected_run = None
saved_runs = {
    label: directory
    for label, directory in (
        ("Full evaluation", root / "eval"),
        ("Partial evaluation", root / "eval-partial"),
    )
    if (directory / "summary.csv").is_file()
}
run = {}
if not saved_runs:
    st.info("No saved evaluation results. Run `uv run python scripts/evaluate.py` to evaluate test Image Pairs.")
else:
    if len(saved_runs) > 1:
        directory = saved_runs[st.selectbox("Saved run", list(saved_runs))]
    else:
        directory = next(iter(saved_runs.values()))
    selected_run = directory.name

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
    tuning = run.get("tuning", {})
    for variant in summary["variant"].unique():
        label = variant.capitalize()
        if variant not in tuning:
            st.caption(f"{label}: tuning provenance unavailable.")
            continue
        source = tuning[variant]
        if source is None:
            st.caption(f"{label}: defaults.")
            continue
        datasets = source.get("dataset")
        if isinstance(datasets, str):
            datasets = [datasets]
        if datasets and source.get("split") and source.get("created"):
            names = ", ".join(DATASET_NAMES.get(dataset, dataset) for dataset in datasets)
            st.caption(f"{label}: tuned on {names} ({source['split']} split), created {source['created']}.")
        else:
            st.caption(f"{label}: tuned, provenance unavailable.")
    for dataset, rows in summary.groupby("dataset", sort=False):
        st.subheader(DATASET_NAMES.get(dataset, dataset))
        if dataset == "vlcmucd":
            st.caption("VL-CMU-CD ground truth counts vehicles as changes.")
        table = rows[list(LABELS)].rename(columns=LABELS)
        table["Pipeline Variant"] = table["Pipeline Variant"].str.capitalize()
        table["Feature detector"] = table["Feature detector"].replace({"sift": "SIFT", "orb": "ORB"})
        st.dataframe(table, hide_index=True, width="stretch")

st.subheader("Geometric Registration robustness")
synthetic_runs = {label: path for label, path in (
    ("Full geometric experiment", root / "synthetic" / "geometric.csv"),
    ("Partial geometric experiment", root / "synthetic-partial" / "geometric.csv"),
) if path.is_file() and path.with_suffix(".json").is_file()
    and (selected_run is None or (selected_run == "eval-partial") == (label == "Partial geometric experiment"))}
if selected_run is not None:
    synthetic_runs = {label: path for label, path in synthetic_runs.items()
                      if json.loads(path.with_suffix(".json").read_text(encoding="utf-8")).get("created") == run.get("created")}
if not synthetic_runs:
    st.info("No saved geometric experiment results. Run `uv run python scripts/evaluate.py`.")
else:
    selected = (st.selectbox("Geometric results", list(synthetic_runs))
                if len(synthetic_runs) > 1 else next(iter(synthetic_runs)))
    data = pd.read_csv(synthetic_runs[selected])
    provenance = json.loads(synthetic_runs[selected].with_suffix(".json").read_text(encoding="utf-8"))
    data["success"] = data["success"].astype(str).str.lower().eq("true")
    data["corner_error_px"] = pd.to_numeric(data["corner_error_px"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    counts = ", ".join(f"{DATASET_NAMES.get(dataset, dataset)}: {count}" for dataset, count in provenance["datasets"].items())
    st.caption(f"Created {provenance['created']}; dev Image Pairs: {counts}. "
               "Perturbed at working resolution. Failed Registration counts against success rate; "
               "mean corner error excludes failures without an estimate.")
    for kind, group in data.groupby("kind", sort=False):
        st.markdown(f"**{kind.capitalize()}**")
        means = group.groupby(["detector", "magnitude"], as_index=False).agg(
            corner_error_px=("corner_error_px", "mean"), success=("success", "mean"))
        for metric, label in (("corner_error_px", "Mean corner error (px)"),
                              ("success", "Registration success rate")):
            fig = px.line(means, x="magnitude", y=metric, color="detector", markers=True,
                          labels={"magnitude": "Magnitude", metric: label, "detector": "Feature detector"})
            st.plotly_chart(fig, width="stretch")


synthetic_folder = "synthetic-partial" if selected_run == "eval-partial" else "synthetic"
show_photometric(root / synthetic_folder / "photometric.csv", run)
