
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ROBUSTNESS_DIR = PROJECT_ROOT / "report" / "figures" / "task5_robustness"
ERROR_DIR = PROJECT_ROOT / "report" / "figures" / "task5_error_analysis"

OUTPUT_DIR = PROJECT_ROOT / "report" / "figures" / "task5_final"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD RESULTS
# ============================================================

robustness = pd.read_csv(
    ROBUSTNESS_DIR / "robustness_summary.csv"
)

per_class = pd.read_csv(
    ROBUSTNESS_DIR / "robustness_per_class.csv"
)

errors = pd.read_csv(
    ERROR_DIR / "error_analysis_summary.csv"
)


# ============================================================
# ORIGINAL EVALUATION RESULTS
# Values are taken from the original model evaluation.
# ============================================================

original_overall = pd.DataFrame([
    {
        "Model": "YOLOv8n",
        "Condition": "original",
        "Precision": 0.7565,
        "Recall": 0.6908,
        "mAP50": 0.7529,
        "mAP50-95": 0.4318,
    },
    {
        "Model": "YOLOv8s",
        "Condition": "original",
        "Precision": 0.7591,
        "Recall": 0.7139,
        "mAP50": 0.7646,
        "mAP50-95": 0.4378,
    },
])

original_per_class = pd.DataFrame([
    {
        "Model": "YOLOv8n",
        "Condition": "original",
        "Class": "smoke",
        "mAP50": 0.8121,
    },
    {
        "Model": "YOLOv8n",
        "Condition": "original",
        "Class": "fire",
        "mAP50": 0.6938,
    },
    {
        "Model": "YOLOv8s",
        "Condition": "original",
        "Class": "smoke",
        "mAP50": 0.8196,
    },
    {
        "Model": "YOLOv8s",
        "Condition": "original",
        "Class": "fire",
        "mAP50": 0.7097,
    },
])


# Add original results to robustness results
overall = pd.concat(
    [original_overall, robustness],
    ignore_index=True
)

class_results = pd.concat(
    [original_per_class, per_class],
    ignore_index=True
)


# ============================================================
# PREPARE DATA
# ============================================================

model_order = ["YOLOv8n", "YOLOv8s"]

condition_order = [
    "original",
    "low_lighting",
    "blur",
    "fog",
]

condition_labels = [
    "Original",
    "Low Lighting",
    "Blur",
    "Fog",
]

overall["Condition"] = pd.Categorical(
    overall["Condition"],
    categories=condition_order,
    ordered=True
)

class_results["Condition"] = pd.Categorical(
    class_results["Condition"],
    categories=condition_order,
    ordered=True
)

# Convert metrics from decimal values to percentages
metric_columns = [
    "Precision",
    "Recall",
    "mAP50",
    "mAP50-95",
]

for column in metric_columns:
    overall[column] = overall[column] * 100

for column in metric_columns:
    if column in class_results.columns:
        class_results[column] = class_results[column] * 100


# ============================================================
# HELPER FUNCTION FOR GROUPED BAR CHARTS
# ============================================================

def create_grouped_chart(
    data,
    value_column,
    title,
    ylabel,
    filename,
    value_suffix="%",
):
    pivot = data.pivot(
        index="Condition",
        columns="Model",
        values=value_column
    )

    pivot = pivot.reindex(
        index=condition_order,
        columns=model_order
    )

    x = np.arange(len(condition_order))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, model in enumerate(model_order):
        values = pivot[model].to_numpy()

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=model
        )

        ax.bar_label(
            bars,
            fmt="{:.1f}" + value_suffix,
            padding=3,
            fontsize=9
        )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Test Condition")

    ax.set_xticks(x)
    ax.set_xticklabels(condition_labels)

    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


# ============================================================
# CHART 1: mAP50 COMPARISON
# ============================================================

create_grouped_chart(
    data=overall,
    value_column="mAP50",
    title="mAP50 Comparison Across Test Conditions",
    ylabel="mAP50 (%)",
    filename="map50_comparison.png"
)


# ============================================================
# CHART 2: RECALL COMPARISON
# ============================================================

create_grouped_chart(
    data=overall,
    value_column="Recall",
    title="Recall Comparison Across Test Conditions",
    ylabel="Recall (%)",
    filename="recall_comparison.png"
)


# ============================================================
# CHART 3: FALSE POSITIVES AND FALSE NEGATIVES
# ============================================================

error_totals = (
    errors.groupby(["Model", "Condition"])[["FP", "FN"]]
    .sum()
    .reset_index()
)

error_totals["Condition"] = pd.Categorical(
    error_totals["Condition"],
    categories=condition_order,
    ordered=True
)

error_totals = error_totals.sort_values(
    ["Condition", "Model"]
)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

for ax, metric in zip(axes, ["FP", "FN"]):
    pivot = error_totals.pivot(index="Condition", columns="Model", values=metric)
    pivot = pivot.reindex(index=condition_order, columns=model_order)
    pivot.index = condition_labels
    pivot.plot.bar(ax=ax, rot=0)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.set_title("False Positives" if metric == "FP" else "False Negatives")

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "fp_fn_comparison.png", dpi=300)
plt.close(fig)
print("Saved: fp_fn_comparison.png")


# ============================================================
# CHART 4: PER-CLASS mAP50
# ============================================================

for class_name in ["smoke", "fire"]:

    class_data = class_results[
        class_results["Class"] == class_name
    ]

    create_grouped_chart(
        data=class_data,
        value_column="mAP50",
        title=f"{class_name.capitalize()} Detection - mAP50",
        ylabel="mAP50 (%)",
        filename=f"{class_name}_map50_comparison.png"
    )


# ============================================================
# FINISHED
# ============================================================

print("\nAll Task 5 visualizations were created successfully!")
print(f"Output folder: {OUTPUT_DIR}")
