#!/usr/bin/env python3
"""
Scan `runs/` for model summaries and plot:
- mean_acc vs NormalizedOverthinking
- pass@n vs NormalizedOverthinking
- mean_coverage vs NormalizedOverthinking
Points are models. Saves PNGs under `plots/`.

It prefers `*_summary.json` files. If a summary is missing for a model but a `.jsonl` exists,
this script will skip that model and print a hint to generate the summary via:
  python benchmark.py metrics --inputs runs/<model>.jsonl --tau 0.8 --eps 1e-5 --out_summary runs/<model>_summary.json

Usage:
  python plot_metrics.py [--dataset {aime,gpqa}]

Options:
  --dataset    Which dataset folder to process under runs/. Default: aime
"""

import os
import json
import argparse
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt

RUNS_DIR = os.path.join(os.path.dirname(__file__), "runs")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")

REQUIRED_KEYS = ["mean_acc", "pass@n", "NormalizedOverthinking", "mean_coverage", "OverthinkingScore"]
# Additional keys for the new scatter plot
EXTRA_KEYS = ["GlobalOverthinkingScore"]


def find_model_summaries(runs_dir: str, dataset: str = "aime") -> List[Tuple[str, str]]:
    """Return list of (model_label, summary_path). Searches subfolders under runs/<dataset>/.
    The model_label is derived from folder and filename (without suffix).
    
    Args:
        runs_dir: Base runs directory.
        dataset: Which dataset folder to process ("aime" or "gpqa"). Default: "aime"
    """
    target_dir = os.path.join(runs_dir, dataset)
    if not os.path.isdir(target_dir):
        print(f"Warning: Dataset folder '{target_dir}' does not exist.")
        return []
    
    pairs: List[Tuple[str, str]] = []
    for root, dirs, files in os.walk(target_dir):
        for f in files:
            if f.endswith("_summary.json"):
                path = os.path.join(root, f)
                # Model label: join relative path from target_dir and base without suffix
                rel_root = os.path.relpath(root, target_dir)
                base = f.replace("_summary.json", "")
                label = os.path.join(rel_root, base) if rel_root != "." else base
                pairs.append((label, path))
    return sorted(pairs)


def extract_models_from_summary(path: str) -> List[Tuple[str, Dict[str, float]]]:
    """Parse a summary JSON and return a list of (model_label, metrics).

    Supports structure with nested models -> "<model>::main" -> aggregate.
    Falls back to top-level metrics if present (legacy).
    """
    results: List[Tuple[str, Dict[str, float]]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Failed to read {path}: {e}")
        return results

    # Preferred: nested structure
    models_obj = data.get("models") if isinstance(data, dict) else None
    if isinstance(models_obj, dict):
        for key, val in models_obj.items():
            # Expect keys like "ModelName::main"; only keep ::main
            if isinstance(key, str) and key.endswith("::main"):
                base_label = key.split("::")[0]
                agg = val.get("aggregate") if isinstance(val, dict) else None
                if not isinstance(agg, dict):
                    continue
                metrics: Dict[str, float] = {}
                ok = True
                for k in REQUIRED_KEYS:
                    v = agg.get(k)
                    if v is None:
                        ok = False
                        break
                    try:
                        metrics[k] = float(v)
                    except Exception:
                        ok = False
                        break
                # Also extract extra keys if available (optional)
                for k in EXTRA_KEYS:
                    v = agg.get(k)
                    if v is not None:
                        try:
                            metrics[k] = float(v)
                        except Exception:
                            pass
                if ok:
                    results.append((base_label, metrics))

    # Fallback: top-level keys (legacy summaries)
    if not results and isinstance(data, dict):
        metrics: Dict[str, float] = {}
        ok = True
        for k in REQUIRED_KEYS:
            v = data.get(k)
            if v is None:
                ok = False
                break
            try:
                metrics[k] = float(v)
            except Exception:
                ok = False
                break
        # Also extract extra keys if available (optional)
        for k in EXTRA_KEYS:
            v = data.get(k)
            if v is not None:
                try:
                    metrics[k] = float(v)
                except Exception:
                    pass
        if ok:
            # Derive label from filename
            label = os.path.splitext(os.path.basename(path))[0].replace("_summary", "")
            results.append((label, metrics))

    return results


def collect_all(dataset: str = "aime") -> List[Tuple[str, Dict[str, float]]]:
    pairs = find_model_summaries(RUNS_DIR, dataset=dataset)
    out_map: Dict[str, Dict[str, float]] = {}
    if not pairs:
        print(f"No summary files found under runs/{dataset}/.")
    for label_guess, path in pairs:
        entries = extract_models_from_summary(path)
        if not entries:
            print(f"Skipping {label_guess}: missing required keys in {path}")
            continue
        for model_label, metrics in entries:
            # If the same label appears multiple times, last one wins.
            out_map[model_label] = metrics
    # Convert to list
    return sorted(out_map.items(), key=lambda x: x[0].lower())


def make_scatter(models: List[Tuple[str, Dict[str, float]]],
                 x_key: str,
                 y_key: str,
                 xlabel: str,
                 ylabel: str,
                 out_path: str,
                 plot_identity_line: bool = False) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    xs: List[float] = []
    ys: List[float] = []
    labels: List[str] = []
    for label, m in models:
        x = m.get(x_key)
        y = m.get(y_key)
        if x is None or y is None:
            continue
        xs.append(float(x))
        ys.append(float(y))
        labels.append(abbreviate_label(label))

    if not xs:
        print(f"No points to plot for {x_key} vs {y_key}.")
        return

    plt.figure(figsize=(8, 6))
    plt.scatter(xs, ys, s=60, alpha=0.8)
    # Annotate points
    for i, txt in enumerate(labels):
        plt.annotate(txt, (xs[i], ys[i]), textcoords="offset points", xytext=(5, 5), fontsize=8)

    # Plot y = x identity line if requested
    if plot_identity_line:
        all_vals = xs + ys
        min_val = min(all_vals)
        max_val = max(all_vals)
        margin = (max_val - min_val) * 0.05
        line_min = min_val - margin
        line_max = max_val + margin
        plt.plot([line_min, line_max], [line_min, line_max], 'r--', linewidth=1.5, label='y = x')
        plt.legend()

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"{xlabel} vs {ylabel}")
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved plot: {out_path}")


def abbreviate_label(model_label: str) -> str:
    """Convert full model id to a short label.
    Examples:
      deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B -> dsk-qwen-1.5b
      Qwen/Qwen3-8B -> qwen3-8b
    Fallback: lowercase last path component.
    """
    lab = model_label.strip()
    if "/" in lab:
        org, name = lab.split("/", 1)
    else:
        org, name = "", lab
    org_l = org.lower()
    name_l = name.lower()

    # DeepSeek models
    if org_l == "deepseek-ai":
        family = "qwen" if "qwen" in name_l else ("llama" if "llama" in name_l else "model")
        # extract size like 1.5b, 7b, 70b
        size = None
        for tok in ["70b", "32b", "14b", "8b", "7b", "4b", "1.5b", "3b", "2b", "1b"]:
            if tok in name_l:
                size = tok
                break
        if size is None:
            # generic b-extractor
            import re
            m = re.search(r"(\d+(?:\.\d+)?)b", name_l)
            size = f"{m.group(1)}b" if m else ""
        core = f"{family}-{size}".strip("-")
        return f"dsk-{core}" if core else "dsk"

    # Qwen org: use the repo name lowercased
    if org_l == "qwen":
        return name_l

    # Default: last component lowercased without ::suffix
    return name_l.split("::", 1)[0]


def main():
    parser = argparse.ArgumentParser(description="Plot metrics from model summaries.")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["aime", "gpqa"],
        default="aime",
        help="Which dataset folder to process under runs/. Default: aime"
    )
    args = parser.parse_args()
    
    dataset = args.dataset
    models = collect_all(dataset=dataset)
    if not models:
        print("No models with valid summaries to plot.")
        return

    # Create dataset-specific output directory
    dataset_plots_dir = os.path.join(PLOTS_DIR, dataset)

    # Swapped axes: X=mean_acc, Y=NormalizedOverthinking
    make_scatter(
        models,
        x_key="mean_acc",
        y_key="NormalizedOverthinking",
        xlabel="mean_acc",
        ylabel="NormalizedOverthinking",
        out_path=os.path.join(dataset_plots_dir, "normalized_overthinking_vs_mean_acc.png"),
    )

    # Swapped axes: X=pass@n, Y=NormalizedOverthinking
    make_scatter(
        models,
        x_key="pass@n",
        y_key="NormalizedOverthinking",
        xlabel="pass@n",
        ylabel="NormalizedOverthinking",
        out_path=os.path.join(dataset_plots_dir, "normalized_overthinking_vs_pass_at_n.png"),
    )

    # Swapped axes: X=mean_coverage, Y=NormalizedOverthinking
    make_scatter(
        models,
        x_key="mean_coverage",
        y_key="NormalizedOverthinking",
        xlabel="mean_coverage",
        ylabel="NormalizedOverthinking",
        out_path=os.path.join(dataset_plots_dir, "normalized_overthinking_vs_mean_coverage.png"),
    )

    # New plot: NormalizedOverthinking vs GlobalOverthinkingScore
    make_scatter(
        models,
        x_key="OverthinkingScore",
        y_key="GlobalOverthinkingScore",
        xlabel="OverthinkingScore",
        ylabel="GlobalOverthinkingScore",
        out_path=os.path.join(dataset_plots_dir, "overthinking_score_vs_global_overthinking.png"),
        plot_identity_line=True
    )

    make_scatter(
        models,
        x_key="NormalizedOverthinking",
        y_key="GlobalOverthinkingScore",
        xlabel="NormalizedOverthinking",
        ylabel="GlobalOverthinkingScore",
        out_path=os.path.join(dataset_plots_dir, "normalized_vs_global_overthinking.png"),
        plot_identity_line=False
    )

    make_scatter(
        models,
        x_key="mean_acc",
        y_key="OverthinkingScore",
        xlabel="mean_acc",
        ylabel="OverthinkingScore",
        out_path=os.path.join(dataset_plots_dir, "overthinking_score_vs_mean_acc.png"),
        plot_identity_line=False
    )




if __name__ == "__main__":
    main()
