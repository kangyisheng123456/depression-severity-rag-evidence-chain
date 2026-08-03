from pathlib import Path
import pandas as pd

# ==========================
# 输入CSV
# ==========================

CSV_FILE = Path(
    r"D:\3_python_project\2new_computer\26minirag"
    r"\2自制训练数据\3证据链数据集"
    r"\split_by_phq9\sampled_2010_500_oversampled.csv"
)

# ==========================
# 输出目录
# ==========================

OUTPUT_ROOT = Path(
    r"D:\3_python_project\2new_computer\26minirag"
    r"\2自制训练数据\3证据链数据集"
    r"\Depression_RAG_txt_2"
)

GROUP_SIZE = 100


def clean_text(x):
    """清理文本，处理空值"""
    if pd.isna(x):
        return ""
    return str(x)


def main():
    # 读取CSV
    df = pd.read_csv(CSV_FILE, encoding="utf-8")

    print(f"数据量: {len(df)}")
    print(f"列名: {df.columns.tolist()}")

    # 创建输出目录
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    count = 0

    for idx, row in df.iterrows():
        # 每100条一个目录
        group = (idx // GROUP_SIZE + 1)
        group_dir = OUTPUT_ROOT / f"data_{group * 100}"
        group_dir.mkdir(parents=True, exist_ok=True)

        txt_path = group_dir / f"doc_{idx + 1:04d}.txt"

        # 构建内容 - 无分隔线，用空行分隔
        content_parts = []

        # Post ID
        post_id = clean_text(row.get('post_id', ''))
        content_parts.append(f"Post ID: {post_id}")
        content_parts.append("")

        # Label (severity_label)
        label = clean_text(row.get('severity_label', ''))
        content_parts.append(f"Label: {label}")
        content_parts.append("")

        # Original Text
        content_parts.append("Original Text:")
        content_parts.append("")
        text = clean_text(row.get('text', ''))
        content_parts.append(text)
        content_parts.append("")

        # PHQ-9 Evidence
        phq9 = clean_text(row.get('phq9_evidence', ''))
        if phq9:
            content_parts.append("PHQ-9 Evidence:")
            content_parts.append("")
            content_parts.append(phq9)
            content_parts.append("")

        # PHQ-9 Symptom Mapping
        symptom = clean_text(row.get('symptom_mapping', ''))
        if symptom:
            content_parts.append("PHQ-9 Symptom Mapping:")
            content_parts.append("")
            content_parts.append(symptom)
            content_parts.append("")

        # Severity Reasoning
        reasoning = clean_text(row.get('severity_reasoning', ''))
        if reasoning:
            content_parts.append("Severity Reasoning:")
            content_parts.append("")
            content_parts.append(reasoning)
            content_parts.append("")

        # Classification Rationale (如果有)
        rationale = clean_text(row.get('classification_rationale', ''))
        if rationale:
            content_parts.append("Classification Rationale:")
            content_parts.append("")
            content_parts.append(rationale)
            content_parts.append("")

        # Intervention Strategy (如果有)
        intervention = clean_text(row.get('intervention_strategy', ''))
        if intervention:
            content_parts.append("Intervention Strategy:")
            content_parts.append("")
            content_parts.append(intervention)
            content_parts.append("")

        # 组合所有内容，移除末尾多余空行
        content = "\n".join(content_parts).strip()

        # 写入文件
        txt_path.write_text(content, encoding="utf-8")
        count += 1

        # 进度显示
        if (idx + 1) % 500 == 0:
            print(f"  已处理: {idx + 1} 行")

    print(f"\n✅ 生成TXT数量: {count}")
    print(f"✅ 保存路径: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()