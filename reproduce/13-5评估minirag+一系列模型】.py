"""
Evaluate MiniRAG model predictions from CSV results.
Extract labels, compute confusion matrix, accuracy, F1, etc.
Support multiple MiniRAG models: deepseek, qwen, gemini, gpt-4o-mini
"""

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Configuration - 支持多个MiniRAG模型
# ---------------------------------------------------------------------------

# 定义要评估的模型及其结果路径
MODEL_CONFIGS = {
    "DeepSeek (MiniRAG)": {
        "path": Path(
            r"D:\3_python_project\3codex程序\MiniRAG-main3"
            r"\experiment_results\step11_batch"
            r"\deepseek-v4-flash"
            r"\test_predictions.csv"
        ),
        "label_order": ["minimum", "mild", "moderate", "severe"]
    },
    "Qwen (MiniRAG)": {
        "path": Path(
            r"D:\3_python_project\3codex程序\MiniRAG-main3"
            r"\experiment_results\step11_batch"
            r"\qwen3.5-plus"
            r"\test_predictions.csv"
        ),
        "label_order": ["minimum", "mild", "moderate", "severe"]
    },
    "Gemini (MiniRAG)": {
        "path": Path(
            r"D:\3_python_project\3codex程序\MiniRAG-main3"
            r"\experiment_results\step12_batch"
            r"\gemini-3.5-flash-lite"
            r"\test_predictions.csv"
        ),
        "label_order": ["minimum", "mild", "moderate", "severe"]
    },
    "GPT-4o-mini (MiniRAG)": {
        "path": Path(
            r"D:\3_python_project\3codex程序\MiniRAG-main3"
            r"\experiment_results\step12_batch"
            r"\gpt-4o-mini"
            r"\test_predictions.csv"
        ),
        "label_order": ["minimum", "mild", "moderate", "severe"]
    },
}

LABEL_ORDER = ["minimum", "mild", "moderate", "severe"]

# ---------------------------------------------------------------------------
# Label extraction
# ---------------------------------------------------------------------------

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
    text_lower = text.lower()
    for label in LABEL_ORDER:
        if label in text_lower:
            return label
    return "unknown"


def read_results(csv_path: Path) -> List[Dict]:
    """读取CSV结果文件"""
    rows = []
    if not csv_path.exists():
        print(f"⚠️  File not found: {csv_path}")
        return rows

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") == "success":
                # 如果已经有predicted_label列，直接使用，否则提取
                if "predicted_label" not in row:
                    predicted = extract_label(row.get("full_response", ""))
                    row["predicted_label"] = predicted
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Metrics calculation
# ---------------------------------------------------------------------------

def compute_confusion_matrix(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict:
    """计算混淆矩阵"""
    matrix = {}
    for true_label in labels:
        matrix[true_label] = {pred_label: 0 for pred_label in labels}
    for t, p in zip(y_true, y_pred):
        if t in labels and p in labels:
            matrix[t][p] += 1
    return matrix


def compute_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict:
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


def print_confusion_matrix(matrix: Dict, labels: List[str], model_name: str) -> None:
    """打印混淆矩阵"""
    col_width = 12
    header_text = "Actual vs Predicted"

    print(f"\n{'=' * 70}")
    print(f"Confusion Matrix - {model_name}")
    print(f"{'=' * 70}")
    print(f"{header_text:<20}", end="")
    for label in labels:
        print(f"{label:>{col_width}}", end="")
    print(f"{'Total':>{col_width}}")
    print("-" * (20 + col_width * (len(labels) + 1)))

    for true_label in labels:
        print(f"{true_label:<20}", end="")
        row_sum = 0
        for pred_label in labels:
            count = matrix[true_label][pred_label]
            row_sum += count
            print(f"{count:>{col_width}}", end="")
        print(f"{row_sum:>{col_width}}")

    print("-" * (20 + col_width * (len(labels) + 1)))
    print(f"{'Total':<20}", end="")
    for pred_label in labels:
        col_sum = sum(matrix[t][pred_label] for t in labels)
        print(f"{col_sum:>{col_width}}", end="")
    total_all = sum(sum(row.values()) for row in matrix.values())
    print(f"{total_all:>{col_width}}")


def print_metrics(metrics: Dict, labels: List[str], model_name: str) -> None:
    """打印各项指标"""
    print(f"\n{'=' * 90}")
    print(f"Classification Report - {model_name}")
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


def print_label_distribution(y_true: List[str], y_pred: List[str], labels: List[str], model_name: str) -> None:
    """打印标签分布"""
    print(f"\n{'=' * 50}")
    print(f"Label Distribution - {model_name}")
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


def evaluate_model(model_name: str, csv_path: Path, labels: List[str]) -> Dict:
    """评估单个模型"""
    print(f"\n{'#' * 80}")
    print(f"# Evaluating: {model_name}")
    print(f"{'#' * 80}")
    print(f"Reading: {csv_path}")

    # 读取结果
    rows = read_results(csv_path)
    print(f"Total successful rows: {len(rows)}")

    if len(rows) == 0:
        print("No successful rows found! Skipping...")
        return None

    # 提取标签
    y_true = [row["gold_label"].strip().lower() for row in rows]
    y_pred = [row.get("predicted_label", "unknown") for row in rows]

    # 过滤掉gold_label不在LABEL_ORDER中的
    valid_indices = [i for i, t in enumerate(y_true) if t in labels]
    y_true = [y_true[i] for i in valid_indices]
    y_pred = [y_pred[i] for i in valid_indices]

    print(f"Valid rows (label in {labels}): {len(y_true)}")

    if len(y_true) == 0:
        print("No valid data to evaluate! Skipping...")
        return None

    # 标签分布
    print_label_distribution(y_true, y_pred, labels, model_name)

    # 混淆矩阵
    matrix = compute_confusion_matrix(y_true, y_pred, labels)
    print_confusion_matrix(matrix, labels, model_name)

    # 各项指标
    metrics = compute_metrics(y_true, y_pred, labels)
    print_metrics(metrics, labels, model_name)

    # 总结
    print(f"\n{'=' * 50}")
    print(f"Summary - {model_name}")
    print(f"{'=' * 50}")
    print(f"Total samples: {metrics['total']}")
    print(f"Correct predictions: {metrics['correct']}")
    print(f"Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(f"Macro F1: {metrics['macro']['f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted']['f1']:.4f}")

    # 未分类统计
    unknown_count = sum(1 for p in y_pred if p == "unknown")
    if unknown_count > 0:
        print(f"⚠ Unclassified samples: {unknown_count} ({unknown_count / len(y_pred) * 100:.1f}%)")

    return metrics


def main():
    """主函数：评估所有配置的模型"""
    print("=" * 80)
    print("MiniRAG Model Evaluation Script")
    print("=" * 80)
    print(f"Total models to evaluate: {len(MODEL_CONFIGS)}")
    print("-" * 80)

    results = {}
    for model_name, config in MODEL_CONFIGS.items():
        csv_path = config["path"]
        labels = config.get("label_order", LABEL_ORDER)
        metrics = evaluate_model(model_name, csv_path, labels)
        if metrics:
            results[model_name] = metrics

    # 打印所有模型的对比总结
    if results:
        print("\n" + "=" * 80)
        print("COMPARISON SUMMARY - MiniRAG Models")
        print("=" * 80)
        print(f"{'Model':<35} {'Accuracy':>12} {'Macro F1':>12} {'Weighted F1':>12} {'Samples':>10}")
        print("-" * 81)
        for model_name, metrics in sorted(results.items()):
            print(
                f"{model_name:<35} {metrics['accuracy']:>12.4f} {metrics['macro']['f1']:>12.4f} {metrics['weighted']['f1']:>12.4f} {metrics['total']:>10}")
        print("=" * 80)


if __name__ == "__main__":
    main()