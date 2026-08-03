"""
评估 Direct vs CoT 策略的实验结果
计算准确率、混淆矩阵、各类别性能对比等
"""

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import pandas as pd
from datetime import datetime

# 配置
OUTPUT_ROOT = Path(r"D:\3_python_project\3codex程序\MiniRAG-main3\experiment_results\step15_strategy_comparison")
STRATEGIES = ["direct", "cot"]
LABEL_ORDER = ["minimum", "mild", "moderate", "severe"]


def load_predictions(strategy: str) -> Dict:
    """加载预测结果"""
    csv_path = OUTPUT_ROOT / strategy / "test_predictions.csv"
    if not csv_path.exists():
        print(f"⚠️ 未找到 {strategy} 的结果文件: {csv_path}")
        return {}

    results = {}
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row['source_index'])
            results[idx] = {
                'gold_label': row.get('gold_label', '').strip().lower(),
                'predicted_label': row.get('predicted_label', '').strip().lower(),
                'status': row.get('status', ''),
                'text': row.get('text', '')[:200] + '...' if len(row.get('text', '')) > 200 else row.get('text', ''),
                'retrieved_chunks': row.get('retrieved_chunks', '')[:100],
                'full_response': row.get('full_response', '')[:200],
                'elapsed_seconds': float(row.get('elapsed_seconds', 0))
            }
    return results


def get_valid_pairs(results: Dict) -> Tuple[List[str], List[str]]:
    """提取有效的预测对（成功且标签有效）"""
    y_true, y_pred = [], []

    for idx, data in results.items():
        if data['status'] != 'success':
            continue

        gold = data['gold_label']
        pred = data['predicted_label']

        # 只保留有效标签
        if gold in LABEL_ORDER and pred in LABEL_ORDER:
            y_true.append(gold)
            y_pred.append(pred)

    return y_true, y_pred


def evaluate_strategy(strategy: str, results: Dict) -> Dict:
    """评估单个策略"""
    y_true, y_pred = get_valid_pairs(results)

    if len(y_true) == 0:
        return {
            'strategy': strategy,
            'total_samples': len(results),
            'valid_samples': 0,
            'error': '没有有效样本'
        }

    # 计算指标
    metrics = {
        'strategy': strategy,
        'total_samples': len(results),
        'valid_samples': len(y_true),
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }

    # 各类别指标
    class_metrics = {}
    for label in LABEL_ORDER:
        y_true_binary = [1 if y == label else 0 for y in y_true]
        y_pred_binary = [1 if y == label else 0 for y in y_pred]

        # 计算精确率、召回率、F1
        tp = sum(1 for i in range(len(y_true_binary)) if y_true_binary[i] == 1 and y_pred_binary[i] == 1)
        fp = sum(1 for i in range(len(y_true_binary)) if y_true_binary[i] == 0 and y_pred_binary[i] == 1)
        fn = sum(1 for i in range(len(y_true_binary)) if y_true_binary[i] == 1 and y_pred_binary[i] == 0)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        class_metrics[label] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': sum(y_true_binary)
        }

    metrics['class_metrics'] = class_metrics

    # 混淆矩阵
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)

    return metrics


def compare_strategies(results_dict: Dict[str, Dict]) -> Dict:
    """比较两种策略"""
    comparison = {}

    for strategy in STRATEGIES:
        if strategy not in results_dict or not results_dict[strategy]:
            comparison[strategy] = None
            continue

        y_true, y_pred = get_valid_pairs(results_dict[strategy])
        if len(y_true) == 0:
            comparison[strategy] = None
            continue

        comparison[strategy] = {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }

    return comparison


def analyze_errors(results: Dict, strategy: str) -> pd.DataFrame:
    """分析错误样本"""
    errors = []

    for idx, data in results.items():
        if data['status'] != 'success':
            continue

        gold = data['gold_label']
        pred = data['predicted_label']

        if gold in LABEL_ORDER and pred in LABEL_ORDER and gold != pred:
            errors.append({
                'index': idx,
                'text': data['text'],
                'gold': gold,
                'pred': pred,
                'elapsed': data['elapsed_seconds']
            })

    return pd.DataFrame(errors)


def print_section(title: str, char: str = '='):
    """打印分节标题"""
    print(f"\n{char * 80}")
    print(f"{title.center(80)}")
    print(f"{char * 80}")


def main():
    """主评估函数"""
    print_section("📊 Direct vs CoT 策略评估报告", "=")
    print(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 加载所有策略的结果
    results_dict = {}
    for strategy in STRATEGIES:
        print(f"\n📂 加载 {strategy.upper()} 结果...")
        results = load_predictions(strategy)
        if results:
            results_dict[strategy] = results
            print(f"   ✅ 加载了 {len(results)} 条记录")
        else:
            print(f"   ⚠️ 未找到有效结果")

    if not results_dict:
        print("\n❌ 没有找到任何有效结果文件，请检查路径。")
        return

    # 1. 单个策略评估
    print_section("1️⃣ 各策略独立评估", "-")

    strategy_metrics = {}
    for strategy, results in results_dict.items():
        print(f"\n📌 {strategy.upper()} Strategy")
        metrics = evaluate_strategy(strategy, results)
        strategy_metrics[strategy] = metrics

        if 'error' in metrics:
            print(f"   ❌ {metrics['error']}")
            continue

        print(f"   📊 有效样本: {metrics['valid_samples']}/{metrics['total_samples']}")
        print(f"   🎯 准确率: {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
        print(f"   📈 F1 (Macro): {metrics['f1_macro']:.4f}")
        print(f"   📈 F1 (Weighted): {metrics['f1_weighted']:.4f}")

        # 打印各类别性能
        print(f"\n   📋 各类别性能:")
        for label, class_metric in metrics['class_metrics'].items():
            print(
                f"      {label:>10} | P: {class_metric['precision']:.4f} | R: {class_metric['recall']:.4f} | F1: {class_metric['f1']:.4f} | Support: {class_metric['support']}")

        # 打印混淆矩阵
        print(f"\n   🔢 混淆矩阵 (行=真实, 列=预测):")
        cm = metrics['confusion_matrix']
        print(f"      {'':>10}", end='')
        for label in LABEL_ORDER:
            print(f"{label:>10}", end='')
        print()
        for i, label in enumerate(LABEL_ORDER):
            print(f"      {label:>10}", end='')
            for j in range(len(LABEL_ORDER)):
                print(f"{cm[i][j]:>10}", end='')
            print()

    # 2. 策略对比
    print_section("2️⃣ Direct vs CoT 性能对比", "-")

    if len(strategy_metrics) == 2 and all('error' not in m for m in strategy_metrics.values()):
        direct_metrics = strategy_metrics['direct']
        cot_metrics = strategy_metrics['cot']

        print("\n📊 整体性能对比:")
        print(f"{'指标':<25} {'Direct':>15} {'CoT':>15} {'差异':>15}")
        print("-" * 75)

        # 准确率对比
        acc_diff = cot_metrics['accuracy'] - direct_metrics['accuracy']
        print(
            f"{'准确率 (Accuracy)':<25} {direct_metrics['accuracy']:>15.4f} {cot_metrics['accuracy']:>15.4f} {acc_diff:>+15.4f}")

        # F1对比
        f1_macro_diff = cot_metrics['f1_macro'] - direct_metrics['f1_macro']
        print(
            f"{'F1 (Macro)':<25} {direct_metrics['f1_macro']:>15.4f} {cot_metrics['f1_macro']:>15.4f} {f1_macro_diff:>+15.4f}")

        f1_weighted_diff = cot_metrics['f1_weighted'] - direct_metrics['f1_weighted']
        print(
            f"{'F1 (Weighted)':<25} {direct_metrics['f1_weighted']:>15.4f} {cot_metrics['f1_weighted']:>15.4f} {f1_weighted_diff:>+15.4f}")

        # 各类别F1对比
        print(f"\n📋 各类别 F1 对比:")
        print(f"{'类别':<15} {'Direct F1':>15} {'CoT F1':>15} {'差异':>15}")
        print("-" * 65)

        for label in LABEL_ORDER:
            direct_f1 = direct_metrics['class_metrics'][label]['f1']
            cot_f1 = cot_metrics['class_metrics'][label]['f1']
            diff = cot_f1 - direct_f1
            print(f"{label:<15} {direct_f1:>15.4f} {cot_f1:>15.4f} {diff:>+15.4f}")

        # 样本覆盖对比
        print(f"\n📊 样本覆盖对比:")
        print(f"{'指标':<25} {'Direct':>15} {'CoT':>15}")
        print("-" * 55)
        print(f"{'总样本数':<25} {direct_metrics['total_samples']:>15} {cot_metrics['total_samples']:>15}")
        print(f"{'有效样本数':<25} {direct_metrics['valid_samples']:>15} {cot_metrics['valid_samples']:>15}")

        # 判断哪个策略更优
        print_section("3️⃣ 结论", "-")

        if acc_diff > 0:
            print(f"\n✅ CoT 策略在准确率上表现更好 (+{acc_diff * 100:.2f}%)")
        elif acc_diff < 0:
            print(f"\n✅ Direct 策略在准确率上表现更好 ({acc_diff * 100:.2f}%)")
        else:
            print(f"\n⚠️ 两个策略的准确率相同")

        if f1_macro_diff > 0:
            print(f"✅ CoT 策略在 Macro F1 上表现更好 (+{f1_macro_diff:.4f})")
        elif f1_macro_diff < 0:
            print(f"✅ Direct 策略在 Macro F1 上表现更好 ({f1_macro_diff:.4f})")
        else:
            print(f"⚠️ 两个策略的 Macro F1 相同")

        # 最佳类别分析
        print(f"\n📈 各类别最佳策略:")
        for label in LABEL_ORDER:
            direct_f1 = direct_metrics['class_metrics'][label]['f1']
            cot_f1 = cot_metrics['class_metrics'][label]['f1']
            better = "CoT" if cot_f1 > direct_f1 else "Direct" if direct_f1 > cot_f1 else "平手"
            print(f"   {label}: {better} (Direct: {direct_f1:.4f}, CoT: {cot_f1:.4f})")

    # 4. 错误分析（以CoT为例，如果存在）
    print_section("4️⃣ 错误样本分析 (CoT)", "-")

    if 'cot' in results_dict:
        errors_df = analyze_errors(results_dict['cot'], 'cot')
        if len(errors_df) > 0:
            print(f"\n共发现 {len(errors_df)} 个错误样本 (CoT):")
            print(f"\n前10个错误样本:")
            for _, row in errors_df.head(10).iterrows():
                print(f"\n  [{row['index']}] Gold: {row['gold']} → Pred: {row['pred']}")
                print(f"  Text: {row['text'][:150]}...")
                print(f"  Time: {row['elapsed']:.2f}s")
        else:
            print("\n✅ 没有错误样本！")

    # 5. 保存评估报告
    print_section("💾 保存评估报告", "-")

    report_dir = OUTPUT_ROOT / "evaluation_reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    # 保存详细报告
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = report_dir / f"evaluation_report_{timestamp}.json"

    # 准备可序列化的数据
    serializable_report = {
        'timestamp': timestamp,
        'strategies': {}
    }

    for strategy, metrics in strategy_metrics.items():
        if 'error' in metrics:
            continue
        serializable_report['strategies'][strategy] = {
            'accuracy': metrics['accuracy'],
            'f1_macro': metrics['f1_macro'],
            'f1_weighted': metrics['f1_weighted'],
            'class_metrics': metrics['class_metrics'],
            'confusion_matrix': metrics['confusion_matrix'].tolist(),
            'valid_samples': metrics['valid_samples'],
            'total_samples': metrics['total_samples']
        }

    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(serializable_report, f, indent=2, ensure_ascii=False)

    print(f"✅ 评估报告已保存: {report_file}")

    # 保存为CSV方便查看
    summary_data = []
    for strategy, metrics in strategy_metrics.items():
        if 'error' in metrics:
            continue
        row = {
            'strategy': strategy,
            'accuracy': metrics['accuracy'],
            'f1_macro': metrics['f1_macro'],
            'f1_weighted': metrics['f1_weighted'],
            'valid_samples': metrics['valid_samples'],
            'total_samples': metrics['total_samples']
        }
        for label in LABEL_ORDER:
            row[f'f1_{label}'] = metrics['class_metrics'][label]['f1']
            row[f'support_{label}'] = metrics['class_metrics'][label]['support']
        summary_data.append(row)

    summary_df = pd.DataFrame(summary_data)
    summary_csv = report_dir / f"summary_{timestamp}.csv"
    summary_df.to_csv(summary_csv, index=False, encoding='utf-8-sig')
    print(f"✅ 摘要表格已保存: {summary_csv}")

    print_section("🎉 评估完成!", "=")


if __name__ == "__main__":
    main()