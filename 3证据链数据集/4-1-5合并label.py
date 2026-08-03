import pandas as pd
from pathlib import Path


def fill_and_clean():
    """
    填充 severity_label 并删除 label 列
    """
    CSV_FILE = Path(
        r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\Depression_RAG_Knowledge.csv"
    )

    OUTPUT_FILE = Path(
        r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\Depression_RAG_Knowledge_clean.csv"
    )

    # 读取CSV
    df = pd.read_csv(CSV_FILE, encoding="utf-8")

    print("=" * 70)
    print("填充 severity_label 并清理")
    print("=" * 70)
    print(f"总行数: {len(df)}")

    # 检查列是否存在
    if 'severity_label' not in df.columns or 'label' not in df.columns:
        print("❌ 缺少必要列!")
        return

    # 统计当前空值
    severity_empty = df['severity_label'].isna() | (df['severity_label'].astype(str).str.strip() == '')
    severity_empty_count = severity_empty.sum()

    label_valid = df['label'].notna() & (df['label'].astype(str).str.strip() != '')

    print(f"\n📊 当前状态:")
    print(f"  severity_label 空值: {severity_empty_count} 行")
    print(f"  label 非空: {label_valid.sum()} 行")

    # 填充
    fill_mask = severity_empty & label_valid
    fill_count = fill_mask.sum()

    if fill_count > 0:
        df.loc[fill_mask, 'severity_label'] = df.loc[fill_mask, 'label']
        print(f"\n✅ 已填充 {fill_count} 行")

    # 删除 label 列
    df = df.drop(columns=['label'])
    print(f"\n✅ 已删除 label 列")

    # 统计最终状态
    print(f"\n📊 最终 severity_label 分布:")
    print(df['severity_label'].value_counts(dropna=False))

    # 保存
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n✅ 文件已保存: {OUTPUT_FILE}")


if __name__ == "__main__":
    fill_and_clean()