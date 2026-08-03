"""
Evaluate model predictions from CSV results.
Extract labels, compute confusion matrix, accuracy, F1, etc.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# 修改为你的结果CSV路径
RESULT_CSV = Path(
    r"D:\3_python_project\3codex程序\MiniRAG-main3"
    r"\experiment_results\step12_batch_direct"
    r"\gemini-3.5-flash-lite"
    r"\test_predictions.csv"
)

# 标签映射
LABEL_ORDER = ["minimum", "mild", "moderate", "severe"]

# ---------------------------------------------------------------------------
# Label extraction
# ---------------------------------------------------------------------------

# 多种匹配模式，按优先级排列
LABEL_PATTERNS = [
    re.compile(r"(?im)^\s*Category\s*:\s*(minimum|mild|moderate|severe)\b"),
    re.compile(r"(?i)severity[:\s]*(minimum|mild|moderate|severe)"),
    re.compile(r"(?i)category[:\s]*(minimum|mild|moderate|severe)"),
    re.compile(r"(?i)(minimum|mild|moderate|severe)\s+depression"),
]


def extract_label(text: str) -> str:
    """从模型响应中提取预测标签"""
    if not text:
        return "unknown"

    for pattern in LABEL_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).lower()

    # 如果都没匹配，尝试找第一个出现的类别词
    text_lower = text.lower()
    for label in LABEL_ORDER:
        if label in text_lower:
            return label

    return "unknown"


def read_results(csv_path: Path) -> list[dict]:
    """读取CSV结果文件"""
    rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") == "success":
                predicted = extract_label(row.get("full_response", ""))
                row["predicted_label"] = predicted
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Metrics calculation
# ---------------------------------------------------------------------------

def compute_confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    """计算混淆矩阵"""
    matrix = {}
    for true_label in labels:
        matrix[true_label] = {}
        for pred_label in labels:
            matrix[true_label][pred_label] = 0

    for t, p in zip(y_true, y_pred):
        if t in labels and p in labels:
            matrix[t][p] += 1

    return matrix


def compute_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    """计算各项指标"""
    # 总体指标
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    total = len(y_true)
    accuracy = correct / total if total > 0 else 0

    # 每类指标
    per_class = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        per_class[label] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(1 for t in y_true if t == label),
        }

    # 宏平均
    macro_precision = sum(v["precision"] for v in per_class.values()) / len(labels)
    macro_recall = sum(v["recall"] for v in per_class.values()) / len(labels)
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(labels)

    # 加权平均
    total_support = sum(v["support"] for v in per_class.values())
    weighted_precision = sum(
        v["precision"] * v["support"] for v in per_class.values()) / total_support if total_support > 0 else 0
    weighted_recall = sum(
        v["recall"] * v["support"] for v in per_class.values()) / total_support if total_support > 0 else 0
    weighted_f1 = sum(v["f1"] * v["support"] for v in per_class.values()) / total_support if total_support > 0 else 0

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "per_class": per_class,
        "macro": {
            "precision": macro_precision,
            "recall": macro_recall,
            "f1": macro_f1,
        },
        "weighted": {
            "precision": weighted_precision,
            "recall": weighted_recall,
            "f1": weighted_f1,
        },
    }


def print_confusion_matrix(matrix: dict, labels: list[str]) -> None:
    """打印混淆矩阵"""
    # 表头
    header = "Actual \\ Predicted"
    col_width = 12

    print(f"\n{'=' * 70}")
    print("Confusion Matrix")
    print(f"{'=' * 70}")

    # 列标题
    print(f"{header:<20}", end="")
    for label in labels:
        print(f"{label:>{col_width}}", end="")
    print(f"{'Total':>{col_width}}")

    print("-" * (20 + col_width * (len(labels) + 1)))

    # 每行
    for true_label in labels:
        print(f"{true_label:<20}", end="")
        row_sum = 0
        for pred_label in labels:
            count = matrix[true_label][pred_label]
            row_sum += count
            print(f"{count:>{col_width}}", end="")
        print(f"{row_sum:>{col_width}}")

    print("-" * (20 + col_width * (len(labels) + 1)))

    # 列总计
    print(f"{'Total':<20}", end="")
    for pred_label in labels:
        col_sum = sum(matrix[t][pred_label] for t in labels)
        print(f"{col_sum:>{col_width}}", end="")
    total_all = sum(sum(row.values()) for row in matrix.values())
    print(f"{total_all:>{col_width}}")


def print_metrics(metrics: dict, labels: list[str]) -> None:
    """打印各项指标"""
    print(f"\n{'=' * 90}")
    print("Classification Report")
    print(f"{'=' * 90}")

    print(f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print("-" * 52)

    for label in labels:
        p = metrics["per_class"][label]
        print(f"{label:<12} {p['precision']:>10.4f} {p['recall']:>10.4f} {p['f1']:>10.4f} {p['support']:>10}")

    print("-" * 52)
    print(f"{'Accuracy':<12} {'':>10} {'':>10} {metrics['accuracy']:>10.4f} {metrics['total']:>10}")
    print(
        f"{'Macro Avg':<12} {metrics['macro']['precision']:>10.4f} {metrics['macro']['recall']:>10.4f} {metrics['macro']['f1']:>10.4f} {metrics['total']:>10}")
    print(
        f"{'Weighted Avg':<12} {metrics['weighted']['precision']:>10.4f} {metrics['weighted']['recall']:>10.4f} {metrics['weighted']['f1']:>10.4f} {metrics['total']:>10}")


def print_label_distribution(y_true: list[str], y_pred: list[str], labels: list[str]) -> None:
    """打印标签分布"""
    print(f"\n{'=' * 50}")
    print("Label Distribution")
    print(f"{'=' * 50}")
    print(f"{'Label':<12} {'Gold':>10} {'Predicted':>10}")
    print("-" * 32)

    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)

    for label in labels:
        print(f"{label:<12} {true_counts.get(label, 0):>10} {pred_counts.get(label, 0):>10}")

    unknown_pred = pred_counts.get("unknown", 0)
    if unknown_pred > 0:
        print(f"{'unknown':<12} {'':>10} {unknown_pred:>10}")


def main():
    print(f"Reading: {RESULT_CSV}")

    # 读取结果
    rows = read_results(RESULT_CSV)
    print(f"Total successful rows: {len(rows)}")

    # 提取标签
    y_true = [row["gold_label"].strip().lower() for row in rows]
    y_pred = [row.get("predicted_label", "unknown") for row in rows]

    # 过滤掉gold_label不在LABEL_ORDER中的
    valid_indices = [i for i, t in enumerate(y_true) if t in LABEL_ORDER]
    y_true = [y_true[i] for i in valid_indices]
    y_pred = [y_pred[i] for i in valid_indices]

    print(f"Valid rows (label in {LABEL_ORDER}): {len(y_true)}")

    if len(y_true) == 0:
        print("No valid data to evaluate!")
        return

    # 标签分布
    print_label_distribution(y_true, y_pred, LABEL_ORDER)

    # 混淆矩阵
    matrix = compute_confusion_matrix(y_true, y_pred, LABEL_ORDER)
    print_confusion_matrix(matrix, LABEL_ORDER)

    # 各项指标
    metrics = compute_metrics(y_true, y_pred, LABEL_ORDER)
    print_metrics(metrics, LABEL_ORDER)

    # 额外统计
    print(f"\n{'=' * 50}")
    print("Summary")
    print(f"{'=' * 50}")
    print(f"Total samples: {metrics['total']}")
    print(f"Correct predictions: {metrics['correct']}")
    print(f"Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(f"Macro F1: {metrics['macro']['f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted']['f1']:.4f}")

    # 未分类统计
    unknown_count = sum(1 for p in y_pred if p == "unknown")
    if unknown_count > 0:
        print(f"\n⚠ Unclassified samples: {unknown_count} ({unknown_count / len(y_pred) * 100:.1f}%)")


if __name__ == "__main__":
    main()