import pandas as pd
from pathlib import Path


def analyze_severity_label():
    """
    分析 severity_label 列的空值情况（仅统计，不拆分）
    """
    # 输入CSV文件
    CSV_FILE = Path(
        r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\Depression_RAG_Knowledge_clean.csv"
    )

    # 读取CSV
    df = pd.read_csv(CSV_FILE, encoding="utf-8")

    print("=" * 70)
    print("severity_label 空值检测报告")
    print("=" * 70)
    print(f"总行数: {len(df)}")

    # 1. 检查 severity_label 列是否存在
    if 'severity_label' not in df.columns:
        print(f"\n❌ 错误: 数据中没有 'severity_label' 列!")
        print(f"现有列: {df.columns.tolist()}")
        return

    # 2. 统计空值
    total_rows = len(df)
    null_count = df['severity_label'].isna().sum()
    empty_string_count = (df['severity_label'].astype(str).str.strip() == '').sum()
    # 排除空字符串中的NaN（因为NaN转成str是'nan'，需要特殊处理）
    empty_string_count = len(df[df['severity_label'].astype(str).str.strip() == '']) - null_count

    total_empty = null_count + empty_string_count
    non_empty_count = total_rows - total_empty

    print(f"\n📊 空值统计:")
    print(f"  - NaN (缺失值): {null_count} 行")
    print(f"  - 空字符串 (''): {empty_string_count} 行")
    print(f"  - 合计空值: {total_empty} 行 ({total_empty / total_rows * 100:.1f}%)")
    print(f"  - 非空值: {non_empty_count} 行 ({non_empty_count / total_rows * 100:.1f}%)")

    # 3. 显示 severity_label 的值分布
    print(f"\n📊 severity_label 值分布:")
    value_counts = df['severity_label'].value_counts(dropna=False)
    for val, count in value_counts.items():
        if pd.isna(val):
            val_display = "NaN (空值)"
        elif val == '':
            val_display = "空字符串"
        else:
            val_display = val
        print(f"  - {val_display}: {count} 行 ({count / total_rows * 100:.1f}%)")

    # 4. 显示空值的样例（如果有）
    if total_empty > 0:
        print(f"\n📄 空值样本 (前5行):")
        empty_rows = df[df['severity_label'].isna() | (df['severity_label'].astype(str).str.strip() == '')]
        for idx, row in empty_rows.head(5).iterrows():
            print(f"  Row {idx}: post_id={row.get('post_id', 'N/A')}, severity_label='{row['severity_label']}'")
            text_preview = str(row.get('text', ''))[:80]
            print(f"    text: {text_preview}...")
            print("-" * 40)

    # 5. 检查 severity_label 和 symptom_mapping 的关系
    if 'symptom_mapping' in df.columns:
        print(f"\n📊 交叉分析: severity_label vs symptom_mapping")

        df['_has_symptom'] = df['symptom_mapping'].notna() & (df['symptom_mapping'].astype(str).str.strip() != '')
        df['_has_severity'] = df['severity_label'].notna() & (df['severity_label'].astype(str).str.strip() != '')

        both_valid = df['_has_symptom'] & df['_has_severity']
        only_symptom = df['_has_symptom'] & ~df['_has_severity']
        only_severity = ~df['_has_symptom'] & df['_has_severity']
        neither = ~df['_has_symptom'] & ~df['_has_severity']

        print(f"  - 两者都有: {both_valid.sum()} 行")
        print(f"  - 只有 symptom_mapping: {only_symptom.sum()} 行")
        print(f"  - 只有 severity_label: {only_severity.sum()} 行")
        print(f"  - 两者都无: {neither.sum()} 行")

    # 6. 检查 label 列（如果存在）
    if 'label' in df.columns:
        print(f"\n📊 label 列分析:")
        label_null = df['label'].isna().sum()
        label_empty = len(df[df['label'].astype(str).str.strip() == '']) - label_null
        label_total_empty = label_null + label_empty
        label_valid = total_rows - label_total_empty

        print(f"  - label 空值: {label_total_empty} 行 ({label_total_empty / total_rows * 100:.1f}%)")
        print(f"  - label 非空: {label_valid} 行 ({label_valid / total_rows * 100:.1f}%)")

        # 检查 label 分布
        print(f"\n📊 label 值分布:")
        label_counts = df['label'].value_counts(dropna=False)
        for val, count in label_counts.items():
            if pd.isna(val):
                val_display = "NaN (空值)"
            elif val == '':
                val_display = "空字符串"
            else:
                val_display = val
            print(f"  - {val_display}: {count} 行 ({count / total_rows * 100:.1f}%)")

    # 7. 生成摘要
    print("\n" + "=" * 70)
    print("检测摘要")
    print("=" * 70)

    if total_empty == 0:
        print("🎉 所有数据都有 severity_label，无需处理!")
    else:
        print(f"⚠️ 有 {total_empty} 行 severity_label 为空")
        if 'label' in df.columns:
            # 检查 label 能否填充
            can_fill = (df['severity_label'].isna() | (df['severity_label'].astype(str).str.strip() == '')) & \
                       df['label'].notna() & (df['label'].astype(str).str.strip() != '')
            can_fill_count = can_fill.sum()
            if can_fill_count > 0:
                print(f"  其中 {can_fill_count} 行可以从 label 列填充")

    # 返回统计结果（不保存文件）
    return {
        'total_rows': total_rows,
        'null_count': null_count,
        'empty_string_count': empty_string_count,
        'total_empty': total_empty,
        'non_empty_count': non_empty_count
    }


if __name__ == "__main__":
    # 仅运行分析，不拆分文件
    result = analyze_severity_label()

    print("\n" + "=" * 70)
    print("完成! 仅检测空值，未拆分文件")
    print("=" * 70)