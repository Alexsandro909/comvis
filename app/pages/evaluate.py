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
synthetic_folder = "synthetic-partial" if selected_run == "eval-partial" else "synthetic"
geometric_path = root / synthetic_folder / "geometric.csv"
provenance = {}
if run.get("created") and geometric_path.is_file():
    try:
        provenance = json.loads(geometric_path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
if not run.get("created") or not isinstance(provenance, dict) or provenance.get("created") != run["created"]:
    st.info("No saved geometric experiment results. Run `uv run python scripts/evaluate.py`.")
else:
    data = pd.read_csv(geometric_path)
    if "dataset" not in data.columns:
        fallback = next(iter(provenance["datasets"])) if len(provenance["datasets"]) == 1 else "Unknown dataset"
        pair_ids = data["pair_id"].str.partition("/")
        dataset, separator = pair_ids[0], pair_ids[1]
        data["dataset"] = dataset.where(separator == "/", fallback)
    data["success"] = data["success"].astype(str).str.lower().eq("true")
    data["corner_error_px"] = pd.to_numeric(data["corner_error_px"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    counts = ", ".join(f"{DATASET_NAMES.get(dataset, dataset)}: {count}" for dataset, count in provenance["datasets"].items())
    st.caption(f"Created {provenance['created']}; dev Image Pairs: {counts}. "
               "Perturbed at working resolution. Failed Registration counts against success rate; "
               "mean corner error excludes failures without an estimate.")
    for (dataset, kind), group in data.groupby(["dataset", "kind"], sort=False):
        st.markdown(f"**{DATASET_NAMES.get(dataset, dataset)}: {kind.capitalize()}**")
        means = group.groupby(["detector", "magnitude"], as_index=False).agg(
            corner_error_px=("corner_error_px", "mean"), success=("success", "mean"))
        for metric, label in (("corner_error_px", "Mean corner error (px)"),
                              ("success", "Registration success rate")):
            fig = px.line(means, x="magnitude", y=metric, color="detector", markers=True,
                          labels={"magnitude": "Magnitude", metric: label, "detector": "Feature detector"})
            st.plotly_chart(fig, width="stretch", key=f"geometric-{dataset}-{kind}-{metric}")


show_photometric(root / synthetic_folder / "photometric.csv", run)


WORST_IMAGES = {
    "before": "Before",
    "after": "After",
    "gt": "Ground truth",
    "prediction": "Prediction",
    "suppressed": "Suppressed Regions",
}


def _saved_worst_examples(directory, created):
    datasets = {}
    if not created:
        return datasets
    for info_path in sorted(directory.glob("*/*/*/info.json")):
        folder = info_path.parent
        if not all((folder / f"{name}.png").is_file() for name in WORST_IMAGES):
            continue
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if info.get("created") == created:
            dataset, combination, _ = folder.relative_to(directory).parts
            datasets.setdefault(dataset, {}).setdefault(combination, []).append((info, folder))
    return datasets


def _combination_label(combination):
    variant, detector = combination.rsplit("-", 1)
    return f"{variant.capitalize()} / {detector.upper() if detector != 'none' else 'None'}"


def _show_worst_examples(datasets):
    st.subheader("Worst-case Image Pairs")
    if not datasets:
        st.info("No saved worst-case Image Pairs. Run `uv run python scripts/evaluate.py`.")
        return
    dataset = st.selectbox("Worst-case dataset", list(datasets),
                           format_func=lambda name: DATASET_NAMES.get(name, name))
    groups = datasets[dataset]
    combination = st.selectbox("Pipeline Variant and feature detector", list(groups),
                               format_func=_combination_label)
    examples = sorted(groups[combination], key=lambda example: example[0]["rank"])
    index = st.selectbox("Worst-case rank", range(len(examples)),
                         format_func=lambda i: f"{examples[i][0]['rank']}. {examples[i][0]['pair_id']}")
    info, folder = examples[index]
    for column, key in zip(st.columns(4), ("precision", "recall", "f1", "iou")):
        column.metric(LABELS[key], f"{info[key]:.3f}")
    if info.get("low_confidence"):
        st.warning("Low Confidence in Registration for this Image Pair.")
    for keys in (("before", "after"), ("gt", "prediction", "suppressed")):
        for column, key in zip(st.columns(len(keys)), keys):
            column.image(str(folder / f"{key}.png"), caption=WORST_IMAGES[key], width="stretch")
    reasons = ", ".join(sorted(set(info.get("suppressed_reasons", []))))
    st.caption(f"Suppressed Regions: {info['n_suppressed']}" + (f" ({reasons})" if reasons else ""))


worst_directory = root / ("worst-partial" if selected_run == "eval-partial" else "worst")
_show_worst_examples(_saved_worst_examples(worst_directory, run.get("created") if selected_run else None))


def _show_detector_results(report_path, per_pair_path, vehicle_model):
    st.subheader("Vehicle detector reliability and suppression")
    reliability, suppression = st.columns(2)
    with reliability:
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
        if vehicle_model.get("loaded") is False:
            st.info("This run was people-only.")
        elif not vehicle_model.get("sha256"):
            st.info("Vehicle model provenance is unavailable for this run.")
        elif report is None:
            st.info("No vehicle detector scores saved yet.")
        elif not report.get("model_sha256"):
            st.info("The saved vehicle detector report is for an unknown model.")
        elif report["model_sha256"] != vehicle_model["sha256"]:
            st.info("The saved vehicle detector report is for a different model.")
        else:
            sample = f"PSCD {report['split']} split"
            if "n_views" in report:
                if "n_photos" in report:
                    sample += f" on {report['n_views']:,} Image Pairs ({report['n_photos']:,} photographs)"
                else:
                    sample += f" on {report['n_views']:,} photographs"
            if "iou_threshold" in report:
                sample += f" at IoU ≥ {report['iou_threshold']:g}"
            st.caption(f"{sample}. {report['n_positive']:,} annotated vehicle instances, "
                       f"{report['n_negative']:,} photographs without changed-vehicle annotations.")
            precision, recall = st.columns(2)
            precision.metric("Vehicle precision", f"{report['precision']:.2%}")
            recall.metric("Vehicle recall", f"{report['recall']:.2%}")
            if report.get("scope"):
                st.caption(report["scope"])
    with suppression:
        if per_pair_path is not None and per_pair_path.is_file():
            rows = pd.read_csv(per_pair_path)
            robust = rows.loc[rows["variant"] == "robust"]
            if not robust.empty:
                means = robust.groupby(["dataset", "detector"], as_index=False)["n_suppressed"].mean()
                means["dataset"] = means["dataset"].replace(DATASET_NAMES)
                means["detector"] = means["detector"].str.upper()
                st.caption("Robust suppression on the test split, across all Transient Objects.")
                st.dataframe(means.rename(columns={
                    "dataset": "Dataset",
                    "detector": LABELS["detector"],
                    "n_suppressed": "Mean Suppressed Regions per Image Pair",
                }), hide_index=True, width="stretch")
                return
        st.info("No saved Robust suppression results for this run.")


_show_detector_results(root / "detector" / "vehicle.json",
                       directory / "per_pair.csv" if selected_run else None,
                       run.get("vehicle_model", {}))
