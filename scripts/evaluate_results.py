"""
Compute full evaluation metrics and generate report figures from:
  - results/test_run.csv
  - results/baseline_run.csv
  - results/cache/*.json

Outputs:
  - results/metrics_summary.json
  - results/metrics_report.md
  - results/figures/accuracy_by_category.png
  - results/figures/confusion_matrices.png
  - results/figures/faithfulness_scores.png

Run: python scripts/evaluate_results.py
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LABELS = [
    "Supported",
    "Refuted",
    "Partially Supported / Conditional",
    "Insufficient Information",
]
SHORT_LABELS = ["Supported", "Refuted", "Conditional", "Insufficient"]

TEST_CSV = Path("results/test_run.csv")
BASELINE_CSV = Path("results/baseline_run.csv")
OUT_JSON = Path("results/metrics_summary.json")
OUT_MD = Path("results/metrics_report.md")
FIG_DIR = Path("results/figures")


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    n = len(y_true)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / n if n else 0.0
    per_class = {}
    f1s = []
    for lbl in LABELS:
        tp = sum(t == lbl and p == lbl for t, p in zip(y_true, y_pred))
        fp = sum(t != lbl and p == lbl for t, p in zip(y_true, y_pred))
        fn = sum(t == lbl and p != lbl for t, p in zip(y_true, y_pred))
        support = sum(t == lbl for t in y_true)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
            "correct": tp,
        }
        if support > 0:
            f1s.append(f1)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    idx = {lbl: i for i, lbl in enumerate(LABELS)}
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    return {
        "n": n,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "refusal_precision": per_class["Insufficient Information"]["precision"],
        "refusal_recall": per_class["Insufficient Information"]["recall"],
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def load_rows():
    test_rows = list(csv.DictReader(TEST_CSV.open(encoding="utf-8")))
    base_rows = list(csv.DictReader(BASELINE_CSV.open(encoding="utf-8")))

    base_map = {(r["doc_id"], r["claim"]): r for r in base_rows}
    merged = []
    for r in test_rows:
        key = (r["doc_id"], r["claim"])
        b = base_map.get(key)
        if b is None:
            continue
        merged.append({
            "doc_id": r["doc_id"],
            "claim": r["claim"],
            "gold_label": r["gold_label"],
            "single_llm": b["single_llm"],
            "standard_rag": b["standard_rag"],
            "rag_faithfulness": int(b["rag_faithfulness"]) if b.get("rag_faithfulness") else None,
            "debate": r["system_verdict"],
            "pro_score": int(r["pro_score"]) if r.get("pro_score") else 0,
            "con_score": int(r["con_score"]) if r.get("con_score") else 0,
            "rounds": int(r["rounds"]) if r.get("rounds") else 0,
        })
    return merged


def make_plots(summary: dict, rows: list[dict]):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Accuracy by Category + Overall
    systems = [
        ("single_llm", "Single LLM (Zero-Shot)"),
        ("standard_rag", "Standard RAG"),
        ("debate", "Adversarial Debate"),
    ]
    categories = LABELS + ["Overall"]
    x_labels = SHORT_LABELS + ["Overall"]
    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.2))
    palette = ["#8da0cb", "#fc8d62", "#66c2a5"]
    for i, (sys_key, sys_name) in enumerate(systems):
        vals = []
        for cat in LABELS:
            pc = summary["systems"][sys_key]["per_class"][cat]
            vals.append(100.0 * pc["correct"] / pc["support"] if pc["support"] else 0.0)
        vals.append(100.0 * summary["systems"][sys_key]["accuracy"])
        bars = ax.bar(x + (i - 1) * width, vals, width, label=sys_name, color=palette[i])
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 1.5,
                f"{b.get_height():.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Claim Verification Accuracy by Category (N = {})".format(len(rows)))
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0, 115)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "accuracy_by_category.png", dpi=200)
    plt.close(fig)

    # 2. Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (sys_key, sys_name) in zip(axes, systems):
        cm = np.array(summary["systems"][sys_key]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=SHORT_LABELS,
            yticklabels=SHORT_LABELS,
            ax=ax,
        )
        ax.set_title(f"{sys_name}\nAcc: {summary['systems'][sys_key]['accuracy']:.1%} | F1: {summary['systems'][sys_key]['macro_f1']:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Gold Label")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices.png", dpi=200)
    plt.close(fig)

    # 3. Faithfulness Scores (excluding short-circuited 0s for debate)
    pro_scores = [r["pro_score"] for r in rows if r["rounds"] > 0]
    con_scores = [r["con_score"] for r in rows if r["rounds"] > 0]
    rag_scores = [r["rag_faithfulness"] for r in rows if r["rag_faithfulness"] is not None]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    data = []
    labels = []
    if rag_scores:
        data.append(rag_scores)
        labels.append(f"Standard RAG\n(mean={np.mean(rag_scores):.2f})")
    if pro_scores:
        data.append(pro_scores)
        labels.append(f"Debate PRO\n(mean={np.mean(pro_scores):.2f})")
    if con_scores:
        data.append(con_scores)
        labels.append(f"Debate CON\n(mean={np.mean(con_scores):.2f})")

    if data:
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
        colors = ["#fc8d62", "#66c2a5", "#8da0cb"][:len(data)]
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        ax.set_ylim(0.5, 5.5)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.set_ylabel("Faithfulness Score (1-5)")
        ax.set_title("LLM-as-a-Judge Citation Faithfulness Scores")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "faithfulness_scores.png", dpi=200)
    plt.close(fig)


def main():
    rows = load_rows()
    y_true = [r["gold_label"] for r in rows]

    systems_summary = {}
    for sys_key in ["single_llm", "standard_rag", "debate"]:
        systems_summary[sys_key] = classification_metrics(y_true, [r[sys_key] for r in rows])

    pro_active = [r["pro_score"] for r in rows if r["rounds"] > 0]
    con_active = [r["con_score"] for r in rows if r["rounds"] > 0]
    rag_faith = [r["rag_faithfulness"] for r in rows if r["rag_faithfulness"] is not None]
    round_counts = dict(Counter(r["rounds"] for r in rows))

    summary = {
        "n_claims": len(rows),
        "systems": systems_summary,
        "faithfulness": {
            "standard_rag_mean": round(float(np.mean(rag_faith)), 3) if rag_faith else None,
            "debate_pro_mean": round(float(np.mean(pro_active)), 3) if pro_active else None,
            "debate_con_mean": round(float(np.mean(con_active)), 3) if con_active else None,
        },
        "debate_rounds_distribution": round_counts,
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write clean Markdown report
    lines = [
        f"# Evaluation Summary (N = {len(rows)} claims)\n",
        "## Overall Comparison\n",
        "| System | Accuracy | Macro-F1 | Refusal Precision | Refusal Recall | Mean Faithfulness |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    faith_map = {
        "single_llm": "N/A",
        "standard_rag": f"{summary['faithfulness']['standard_rag_mean']:.2f}" if summary["faithfulness"]["standard_rag_mean"] is not None else "N/A",
        "debate": f"PRO {summary['faithfulness']['debate_pro_mean']:.2f} / CON {summary['faithfulness']['debate_con_mean']:.2f}" if pro_active else "N/A",
    }
    name_map = {
        "single_llm": "Single LLM (Zero-Shot)",
        "standard_rag": "Standard Single-Agent RAG",
        "debate": "Adversarial Multi-Agent Debate",
    }
    for k in ["single_llm", "standard_rag", "debate"]:
        m = systems_summary[k]
        lines.append(
            f"| {name_map[k]} | {m['accuracy']:.1%} | {m['macro_f1']:.3f} | {m['refusal_precision']:.1%} | {m['refusal_recall']:.1%} | {faith_map[k]} |"
        )

    lines.append("\n## Accuracy by Claim Category\n")
    lines.append("| Category | Support | Single LLM | Standard RAG | Adversarial Debate |")
    lines.append("| --- | --- | --- | --- | --- |")
    for lbl in LABELS:
        sup = systems_summary["debate"]["per_class"][lbl]["support"]
        c_llm = systems_summary["single_llm"]["per_class"][lbl]["correct"]
        c_rag = systems_summary["standard_rag"]["per_class"][lbl]["correct"]
        c_deb = systems_summary["debate"]["per_class"][lbl]["correct"]
        lines.append(
            f"| {lbl} | {sup} | {c_llm}/{sup} ({c_llm/sup:.0%}) | {c_rag}/{sup} ({c_rag/sup:.0%}) | {c_deb}/{sup} ({c_deb/sup:.0%}) |"
        )

    lines.append(f"\nDebate rounds distribution: `{round_counts}`\n")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    make_plots(summary, rows)
    print("\n".join(lines))
    print(f"\nSaved {OUT_JSON}, {OUT_MD}, and plots in {FIG_DIR}/")


if __name__ == "__main__":
    main()
