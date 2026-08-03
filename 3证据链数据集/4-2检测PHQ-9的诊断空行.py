import pandas as pd
from pathlib import Path


def clean_data_and_statistics():
    """
    清洗数据并统计 severity_label 分布
    """
    # 输入CSV文件
    CSV_FILE = Path(
        r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\Depression_RAG_Knowledge_clean.csv"
    )

    # 读取CSV
    df = pd.read_csv(CSV_FILE, encoding="utf-8")

    print("=" * 70)
    print("数据清洗与统计报告")
    print("=" * 70)
    print(f"原始总行数: {len(df)}")

    # 1. 检查列是否存在
    if 'phq9_evidence' not in df.columns:
        print("\n⚠️ 警告: 数据中没有 'phq9_evidence' 列!")
        print(f"现有列: {df.columns.tolist()}")
        return

    if 'symptom_mapping' not in df.columns:
        print("\n⚠️ 警告: 数据中没有 'symptom_mapping' 列!")
        print(f"现有列: {df.columns.tolist()}")
        return

    if 'severity_label' not in df.columns:
        print("\n⚠️ 警告: 数据中没有 'severity_label' 列!")
        print(f"现有列: {df.columns.tolist()}")
        return

    # 2. 定义需要清理的无效值
    empty_indicators = [
        "No specific PHQ-9 symptoms",
        "no specific symptoms",
        "not indicated",
        "无具体",
        "没有",
        'ERROR',
        "None of the PHQ-9 items are applicable based on the provided text.",
        "No symptoms from the PHQ-9 items are present in the text.",
        "The text does not provide any evidence of depressive symptoms as defined by the PHQ-9.",
        "The absence of any symptoms related to depression supports the classification of 'minimum'.",
        "None of the PHQ-9 items are directly supported by the text as it does not describe symptoms occurring over the past two weeks."
    ]

    def is_empty_or_invalid(value):
        """判断值是否为空或无效"""
        if pd.isna(value):
            return True
        if isinstance(value, str):
            value = value.strip()
            if not value or value == "":
                return True
            for indicator in empty_indicators:
                if indicator.lower() in value.lower():
                    return True
        return False

    # 3. 清洗 phq9_evidence
    df['phq9_evidence_cleaned'] = df['phq9_evidence'].apply(
        lambda x: "" if is_empty_or_invalid(x) else str(x).strip()
    )

    # 4. 清洗 symptom_mapping
    df['symptom_mapping_cleaned'] = df['symptom_mapping'].apply(
        lambda x: "" if is_empty_or_invalid(x) else str(x).strip()
    )

    # 5. 统计清洗后的情况
    phq9_empty = (df['phq9_evidence_cleaned'] == "").sum()
    phq9_non_empty = len(df) - phq9_empty

    symptom_empty = (df['symptom_mapping_cleaned'] == "").sum()
    symptom_non_empty = len(df) - symptom_empty

    both_non_empty = ((df['phq9_evidence_cleaned'] != "") & (df['symptom_mapping_cleaned'] != "")).sum()

    print(f"\n📊 清洗后统计:")
    print(f"  - phq9_evidence 非空: {phq9_non_empty} 行 ({phq9_non_empty / len(df) * 100:.1f}%)")
    print(f"  - phq9_evidence 空值: {phq9_empty} 行 ({phq9_empty / len(df) * 100:.1f}%)")
    print(f"  - symptom_mapping 非空: {symptom_non_empty} 行 ({symptom_non_empty / len(df) * 100:.1f}%)")
    print(f"  - symptom_mapping 空值: {symptom_empty} 行 ({symptom_empty / len(df) * 100:.1f}%)")
    print(f"  - 两者都非空: {both_non_empty} 行 ({both_non_empty / len(df) * 100:.1f}%)")

    # 6. severity_label 分布统计
    print(f"\n📊 severity_label 分布统计:")
    severity_counts = df['severity_label'].value_counts(dropna=False)
    total_valid = len(df[df['severity_label'].notna()])

    for label, count in severity_counts.items():
        if pd.isna(label):
            label_display = "NaN (空值)"
            pct = count / len(df) * 100
        else:
            label_display = label
            pct = count / len(df) * 100
        print(f"  - {label_display}: {count} 行 ({pct:.1f}%)")

    # 按 severity_label 分组统计清洗后的数据
    print(f"\n📊 按 severity_label 分组的清洗后数据:")

    # 创建分类列
    df['data_status'] = 'both_empty'
    df.loc[
        (df['phq9_evidence_cleaned'] != "") & (df['symptom_mapping_cleaned'] != ""), 'data_status'] = 'both_non_empty'
    df.loc[(df['phq9_evidence_cleaned'] != "") & (df['symptom_mapping_cleaned'] == ""), 'data_status'] = 'only_phq9'
    df.loc[(df['phq9_evidence_cleaned'] == "") & (df['symptom_mapping_cleaned'] != ""), 'data_status'] = 'only_symptom'

    # 按 severity_label 和 data_status 分组统计
    pivot = pd.crosstab(df['severity_label'], df['data_status'], dropna=False)
    print(pivot)

    # 7. 保存清洗后的数据
    OUTPUT_DIR = Path(r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\cleaned")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 保存清洗后的完整数据
    df_clean = df.drop(columns=['phq9_evidence_cleaned', 'symptom_mapping_cleaned', 'data_status'])
    output_file = OUTPUT_DIR / "Depression_RAG_Knowledge_cleaned.csv"
    df_clean.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"\n✅ 清洗后的完整数据已保存: {output_file}")

    # 8. 只保留两者都非空的数据
    df_both_non_empty = df[(df['phq9_evidence_cleaned'] != "") & (df['symptom_mapping_cleaned'] != "")].copy()
    df_both_non_empty = df_both_non_empty.drop(
        columns=['phq9_evidence_cleaned', 'symptom_mapping_cleaned', 'data_status'])

    both_file = OUTPUT_DIR / "Depression_RAG_Knowledge_both_non_empty.csv"
    df_both_non_empty.to_csv(both_file, index=False, encoding="utf-8-sig")
    print(f"✅ 两者都非空的数据已保存: {both_file} ({len(df_both_non_empty)} 行)")

    # 9. 生成清洗摘要
    print("\n" + "=" * 70)
    print("清洗摘要")
    print("=" * 70)
    print(f"原始总行数: {len(df)}")
    print(f"清洗后保留行数: {len(df_both_non_empty)}")
    print(f"移除行数: {len(df) - len(df_both_non_empty)}")
    print(f"保留比例: {len(df_both_non_empty) / len(df) * 100:.1f}%")

    # 显示保留数据的 severity_label 分布
    print(f"\n📊 保留数据的 severity_label 分布:")
    severity_keep = df_both_non_empty['severity_label'].value_counts()
    for label, count in severity_keep.items():
        print(f"  - {label}: {count} 行 ({count / len(df_both_non_empty) * 100:.1f}%)")

    return df_both_non_empty


def split_csv_by_phq9_mapping():
    """
    根据 PHQ-9 Symptom Mapping 和 Severity Label 是否为空，将CSV拆分为两个文件
    """
    # 输入CSV文件
    CSV_FILE = Path(
        r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\Depression_RAG_Knowledge_clean.csv"
    )

    # 输出目录
    OUTPUT_DIR = Path(r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\split_by_phq9")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 读取CSV
    df = pd.read_csv(CSV_FILE, encoding="utf-8")

    print("=" * 60)
    print("CSV拆分统计")
    print("=" * 60)
    print(f"总行数: {len(df)}")

    # 检查列是否存在
    print(f"\n📋 数据列: {df.columns.tolist()}")

    # 检查severity_label列是否存在
    if 'severity_label' not in df.columns:
        print("\n⚠️ 警告: 数据中没有 'severity_label' 列!")
        print(f"现有列: {df.columns.tolist()}")
        similar_cols = [col for col in df.columns if 'severity' in col.lower() or 'label' in col.lower()]
        if similar_cols:
            print(f"可能的类似列: {similar_cols}")
        return

    # 判断是否为空（同时检查 symptom_mapping 和 severity_label）
    def is_valid_entry(row):
        """
        检查一行数据是否有效：
        1. symptom_mapping 不为空
        2. severity_label 不为空
        """
        # 检查 symptom_mapping
        mapping_value = row.get('symptom_mapping')
        if pd.isna(mapping_value):
            return False
        if isinstance(mapping_value, str):
            mapping_value = mapping_value.strip()
            if not mapping_value or mapping_value == "":
                return False
            # 检查是否包含"无"或"No specific"等关键字
            empty_indicators = [
                "No specific PHQ-9 symptoms",
                "no specific symptoms",
                "not indicated",
                "无具体",
                "没有",
                "None of the PHQ-9 items are applicable"
            ]
            for indicator in empty_indicators:
                if indicator.lower() in mapping_value.lower():
                    return False

        # 检查 severity_label
        severity_value = row.get('severity_label')
        if pd.isna(severity_value):
            return False
        if isinstance(severity_value, str):
            severity_value = severity_value.strip()
            if not severity_value or severity_value == "":
                return False

        # 两个字段都非空
        return True

    # 应用判断
    df['_is_valid'] = df.apply(is_valid_entry, axis=1)

    # 拆分数据
    df_valid = df[df['_is_valid'] == True].copy()
    df_invalid = df[df['_is_valid'] == False].copy()

    # 删除临时标记列
    df_valid.drop(columns=['_is_valid'], inplace=True)
    df_invalid.drop(columns=['_is_valid'], inplace=True)

    print(f"\n📊 拆分结果:")
    print(f"  - 有效数据 (symptom_mapping 和 severity_label 都非空): {len(df_valid)} 行")
    print(f"  - 无效数据 (至少有一个为空): {len(df_invalid)} 行")

    # 统计无效数据的类型
    if len(df_invalid) > 0:
        print(f"\n📊 无效数据详细统计:")
        mapping_empty = df_invalid['symptom_mapping'].isna().sum() + df_invalid['symptom_mapping'].astype(
            str).str.strip().eq('').sum()
        severity_empty = df_invalid['severity_label'].isna().sum() + df_invalid['severity_label'].astype(
            str).str.strip().eq('').sum()
        print(f"  - symptom_mapping 为空: {mapping_empty} 行")
        print(f"  - severity_label 为空: {severity_empty} 行")

    # 保存文件
    valid_file = OUTPUT_DIR / "valid_both_non_empty.csv"
    invalid_file = OUTPUT_DIR / "invalid_has_empty.csv"

    df_valid.to_csv(valid_file, index=False, encoding="utf-8-sig")
    df_invalid.to_csv(invalid_file, index=False, encoding="utf-8-sig")

    print(f"\n✅ 文件已保存:")
    print(f"  - 有效数据文件: {valid_file}")
    print(f"  - 无效数据文件: {invalid_file}")

    # 显示有效数据的Post ID列表（前20个）
    if len(df_valid) > 0:
        print(f"\n📋 有效数据的Post IDs (共 {len(df_valid)} 个，显示前20个):")
        post_ids = df_valid['post_id'].head(20).tolist()
        print(f"  {post_ids}")
        if len(df_valid) > 20:
            print(f"  ... 还有 {len(df_valid) - 20} 个")

    # 显示有效数据的前3行示例
    if len(df_valid) > 0:
        print(f"\n📄 有效数据前3行示例:")
        print("=" * 60)
        for idx, row in df_valid.head(3).iterrows():
            print(f"Post ID: {row['post_id']}")
            print(f"Symptom Mapping: {str(row['symptom_mapping'])[:100]}...")
            print(f"Severity Label: {row['severity_label']}")
            print("-" * 40)

    # 检查原始数据中severity_label的分布
    print(f"\n📊 severity_label 分布统计:")
    severity_counts = df['severity_label'].value_counts(dropna=False)
    print(severity_counts)

    # 显示有效数据的 severity_label 分布
    print(f"\n📊 有效数据的 severity_label 分布:")
    severity_valid_counts = df_valid['severity_label'].value_counts()
    for label, count in severity_valid_counts.items():
        print(f"  - {label}: {count} 行 ({count / len(df_valid) * 100:.1f}%)")

    return df_valid


if __name__ == "__main__":
    # 先进行数据清洗和统计
    df_cleaned = clean_data_and_statistics()

    print("\n" + "=" * 70)
    print("开始拆分数据")
    print("=" * 70)

    # 然后拆分数据
    split_csv_by_phq9_mapping()