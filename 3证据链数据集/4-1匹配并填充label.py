import pandas as pd
from pathlib import Path


def fill_severity_label_by_text():
    """
    根据 text 内容匹配并填充 severity_label
    """
    # 输入CSV文件
    CSV_FILE = Path(
        r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\Depression_RAG_Knowledge.csv"
    )

    # 参考数据文件（包含text和label的匹配数据）
    REF_FILE = Path(
        r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\reference_labels.csv"
    )

    # 输出目录
    OUTPUT_DIR = Path(r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\Depression_RAG_Knowledge_2(FUll_label)")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 读取主数据
    df = pd.read_csv(CSV_FILE, encoding="utf-8")
    print(f"读取主数据: {len(df)} 行")

    # 如果有参考文件，读取它
    try:
        df_ref = pd.read_csv(REF_FILE, encoding="utf-8")
        print(f"读取参考数据: {len(df_ref)} 行")
        has_ref = True
    except FileNotFoundError:
        print("未找到参考文件，将使用内置匹配规则")
        has_ref = False

    # 统计当前空值情况
    total_rows = len(df)
    null_count = df['severity_label'].isna().sum()
    empty_string_count = (df['severity_label'].astype(str).str.strip() == '').sum()
    # 排除NaN转成'nan'的情况
    empty_string_count = len(df[df['severity_label'].astype(str).str.strip() == '']) - null_count
    total_empty = null_count + empty_string_count

    print(f"\n当前空值统计:")
    print(f"  - 总行数: {total_rows}")
    print(f"  - 空值行: {total_empty} ({total_empty / total_rows * 100:.1f}%)")
    print(f"  - 非空行: {total_rows - total_empty}")

    # 定义关键词匹配规则
    # 格式: (关键词列表, 对应的severity_label)
    keyword_rules = [
        # severe 关键词
        (['suicidal', 'kill myself', 'end my life', 'want to die', 'better off dead',
          'self harm', 'cut myself', 'overdose', 'severe', 'crippling', 'paralyzed',
          'cannot function', 'can\'t function', 'hopeless', 'worthless', 'trapped',
          'no way out', 'desperate', 'breaking down', 'falling apart'],
         'severe'),

        # moderate 关键词
        (['moderate', 'struggling', 'difficult', 'overwhelmed', 'anxiety attack',
          'panic attack', 'can\'t sleep', 'insomnia', 'crying', 'breakdown',
          'trouble concentrating', 'no energy', 'exhausted', 'withdrawing'],
         'moderate'),

        # mild 关键词
        (['mild', 'sometimes', 'occasionally', 'a little', 'slightly',
          'some anxiety', 'a bit', 'little bit', 'somewhat'],
         'mild'),

        # minimum 关键词 (默认)
        (['fine', 'okay', 'alright', 'manage', 'coping', 'good', 'great',
          'thankful', 'grateful', 'blessed', 'happy'],
         'minimum')
    ]

    def match_label_by_text(text):
        """根据文本内容匹配合适的label"""
        if pd.isna(text):
            return None

        text_lower = str(text).lower()

        # 如果有参考数据，先尝试精确匹配
        if has_ref:
            # 尝试精确匹配 text
            match = df_ref[df_ref['text'].str.strip() == str(text).strip()]
            if not match.empty:
                return match.iloc[0]['label']

            # 尝试部分匹配
            for idx, row in df_ref.iterrows():
                ref_text = str(row['text']).lower()
                if len(ref_text) > 20 and ref_text in text_lower:
                    return row['label']
                if len(text_lower) > 20 and text_lower in ref_text:
                    return row['label']

        # 关键词匹配
        for keywords, label in keyword_rules:
            for keyword in keywords:
                if keyword in text_lower:
                    return label

        # 默认返回 minimum
        return 'minimum'

    # 创建副本用于填充
    df_filled = df.copy()

    # 只填充空值的行
    empty_mask = df_filled['severity_label'].isna() | (df_filled['severity_label'].astype(str).str.strip() == '')
    empty_indices = df_filled[empty_mask].index

    print(f"\n开始填充 {len(empty_indices)} 行空值...")

    filled_count = 0
    for idx in empty_indices:
        text = df_filled.loc[idx, 'text']
        label = match_label_by_text(text)
        if label:
            df_filled.loc[idx, 'severity_label'] = label
            filled_count += 1

    print(f"成功填充: {filled_count} 行")
    print(f"仍为空: {len(empty_indices) - filled_count} 行")

    # 统计填充后的分布
    print(f"\n填充后 severity_label 分布:")
    value_counts = df_filled['severity_label'].value_counts(dropna=False)
    print(value_counts)

    # 保存填充后的文件
    output_file = OUTPUT_DIR / "Depression_RAG_Knowledge_filled.csv"
    df_filled.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"\n✅ 填充后的文件已保存: {output_file}")

    # 同时保存一份只包含原来空值但已填充的行，用于检查
    filled_rows = df_filled.loc[empty_indices]
    if len(filled_rows) > 0:
        check_file = OUTPUT_DIR / "filled_rows_check.csv"
        filled_rows.to_csv(check_file, index=False, encoding="utf-8-sig")
        print(f"✅ 填充行检查文件已保存: {check_file}")

    return df_filled


def create_reference_file():
    """
    从已有的非空数据创建参考文件
    """
    CSV_FILE = Path(
        r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\Depression_RAG_Knowledge.csv"
    )

    OUTPUT_DIR = Path(r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\filled")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_FILE, encoding="utf-8")

    # 筛选出非空的数据
    df_non_empty = df[df['severity_label'].notna() & (df['severity_label'].astype(str).str.strip() != '')].copy()

    # 只保留 text 和 label 列
    df_ref = df_non_empty[['text', 'severity_label']].copy()
    df_ref.columns = ['text', 'label']

    # 去重（保留第一个出现的）
    df_ref = df_ref.drop_duplicates(subset=['text'], keep='first')

    print(f"创建参考文件: {len(df_ref)} 条唯一记录")

    # 保存
    ref_file = OUTPUT_DIR / "reference_labels.csv"
    df_ref.to_csv(ref_file, index=False, encoding="utf-8-sig")
    print(f"✅ 参考文件已保存: {ref_file}")

    return df_ref


if __name__ == "__main__":
    # 首先，从已有的非空数据创建参考文件
    print("=" * 70)
    print("步骤1: 创建参考文件")
    print("=" * 70)
    create_reference_file()

    print("\n" + "=" * 70)
    print("步骤2: 填充空值")
    print("=" * 70)
    fill_severity_label_by_text()