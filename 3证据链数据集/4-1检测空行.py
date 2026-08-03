import pandas as pd
from pathlib import Path

# 读取CSV文件
CSV_FILE = Path(r"D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\Depression_RAG_Knowledge_2(FUll_label)\Depression_RAG_Knowledge_filled.csv")

df = pd.read_csv(CSV_FILE, encoding="utf-8")

# 1. 检查text列是否有空值
print("=" * 60)
print("检查 text 列是否为空")
print("=" * 60)

null_count = df['text'].isnull().sum()
empty_count = (df['text'].astype(str).str.strip() == "").sum()

print(f"总行数: {len(df)}")
print(f"空值 (NaN/None): {null_count}")
print(f"空字符串 (''): {empty_count}")
print(f"有效文本行数: {len(df) - null_count - empty_count}")

# 2. 如果有空行，显示它们的post_id
if null_count > 0 or empty_count > 0:
    print("\n" + "=" * 60)
    print("空行详情")
    print("=" * 60)

    if null_count > 0:
        null_rows = df[df['text'].isnull()][['post_id', 'text']]
        print(f"\n空值 (NaN/None) 行: {null_count}")
        print(null_rows.to_string(index=False))

    if empty_count > 0:
        empty_rows = df[df['text'].astype(str).str.strip() == ""][['post_id', 'text']]
        print(f"\n空字符串行: {empty_count}")
        print(empty_rows.to_string(index=False))

# 3. 显示前5行作为示例
print("\n" + "=" * 60)
print("前5行数据示例 (只显示 post_id 和 text 前100个字符)")
print("=" * 60)

for idx, row in df.head(5).iterrows():
    text_preview = str(row['text'])[:100] + "..." if len(str(row['text'])) > 100 else str(row['text'])
    print(f"post_id: {row['post_id']} | text: {text_preview}")

# 4. 统计text列的长度分布
print("\n" + "=" * 60)
print("text 列长度统计")
print("=" * 60)

text_lengths = df['text'].astype(str).str.len()
print(f"最短文本: {text_lengths.min()} 字符")
print(f"最长文本: {text_lengths.max()} 字符")
print(f"平均长度: {text_lengths.mean():.0f} 字符")
print(f"中位数长度: {text_lengths.median():.0f} 字符")