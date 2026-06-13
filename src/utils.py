import numpy as np
import json
import os
from statsmodels.stats.proportion import proportion_confint


def wilson_ci(y_true, y_pred):
    """Wilson confidence interval for accuracy."""
    n_correct = (y_pred == y_true).sum()
    n_total = len(y_true)
    acc = n_correct / n_total
    ci_low, ci_high = proportion_confint(n_correct, n_total, method='wilson')
    return acc, ci_low, ci_high


def report_percentiles(latencies_s):
    """Convert latency list to percentile stats."""
    arr = np.array(latencies_s) * 1000
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def compute_macs_mlp():
    """MAC count for MLP: 561->64->32->6"""
    return 561 * 64 + 64 * 32 + 32 * 6


def compute_macs_cnn():
    """MAC count for Feature-Vector 1D-CNN"""
    macs_conv1 = 32 * 1 * 9 * 553
    macs_conv2 = 16 * 32 * 5 * 134
    macs_dense1 = 16 * 32
    macs_dense2 = 32 * 6
    return macs_conv1 + macs_conv2 + macs_dense1 + macs_dense2


def classification_report_dict(y_true, y_pred, activity_names):
    """Per-class accuracy as dict."""
    from sklearn.metrics import accuracy_score
    report = {"overall": accuracy_score(y_true, y_pred)}
    for i, name in enumerate(activity_names):
        mask = y_true == i
        if mask.sum() > 0:
            report[name] = accuracy_score(y_true[mask], y_pred[mask])
    return report


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (int, float, bool, str)):
            return obj
        if hasattr(obj, 'dtype'):
            if np.issubdtype(obj.dtype, np.integer):
                return int(obj)
            if np.issubdtype(obj.dtype, np.floating):
                return float(obj)
            if np.issubdtype(obj.dtype, np.bool_):
                return bool(obj)
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)

def save_results_json(results, filepath):
    """Save dict as JSON."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)


def load_results_json(filepath):
    with open(filepath) as f:
        return json.load(f)


def generate_metrics_table(results_dict, filepath):
    """Generate markdown metrics table from results dict and save to file."""
    model_order = [
        "Decision Tree",
        "Random Forest (5)",
        "Random Forest (20)",
        "MLP",
        "1D-CNN",
    ]
    columns = [
        "Model",
        "Acc f32 (CV)",
        "Acc int8 PTQ",
        "Acc int8 QAT",
        "Params",
        "MACs",
        "Flash f32 (KB)",
        "Flash int8 (KB)",
        "RAM (KB)",
        "Latency p50 (ms)",
        "Latency p95 (ms)",
        "Latency p99 (ms)",
        "Energy est (uJ)",
    ]

    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "|".join(["-------" for _ in columns]) + "|")

    for model_name in model_order:
        if model_name not in results_dict:
            continue
        r = results_dict[model_name]
        row = [model_name]
        for col in columns[1:]:
            key = col.lower().replace(" ", "_").replace("(", "").replace(")", "")
            val = r.get(key, "–")
            if isinstance(val, float):
                if "acc" in key:
                    val = f"{val:.4f}"
                elif "latency" in key or "ram" in key or "flash" in key or "energy" in key:
                    val = f"{val:.2f}"
                else:
                    val = f"{val:.1f}"
            elif isinstance(val, int):
                val = f"{val:,}"
            row.append(str(val) if val is not None else "–")
        lines.append("| " + " | ".join(row) + " |")

    markdown = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        f.write(markdown)
    return markdown


def generate_perclass_table(results_dict, filepath):
    """Generate per-class accuracy markdown table and save to file."""
    model_order = [
        "Decision Tree",
        "Random Forest (5)",
        "Random Forest (20)",
        "MLP f32",
        "MLP int8",
        "1D-CNN f32",
        "1D-CNN int8",
    ]
    activities = [
        "Walking", "Walking Upstairs", "Walking Downstairs",
        "Sitting", "Standing", "Laying",
    ]

    columns = ["Activity"] + model_order
    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "|".join(["-------" for _ in columns]) + "|")

    for i, activity in enumerate(activities):
        row = [activity]
        for model_name in model_order:
            key = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            per_class = results_dict.get(key, {}).get("per_class", {})
            val = per_class.get(activity, "–")
            if isinstance(val, float):
                val = f"{val:.4f}"
            row.append(str(val) if val is not None else "–")
        lines.append("| " + " | ".join(row) + " |")

    markdown = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        f.write(markdown)
    return markdown
