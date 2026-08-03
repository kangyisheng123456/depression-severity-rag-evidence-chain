import os
import pandas as pd
from sklearn.model_selection import train_test_split

# =========================
# 参数配置
# =========================
input_csv = "Reddit_depression_dataset.csv"          # 原始 CSV 文件路径
output_dir = "1-1dataset_split"    # 输出文件夹
random_seed = 42                # 固定随机种子，保证结果可复现

# =========================
# 读取数据
# =========================
df = pd.read_csv(input_csv)

print(f"原始数据数量：{len(df)}")
print(f"列名：{df.columns.tolist()}")

# =========================
# 按 8:1:1 划分
# =========================

# 第一次划分：80% 训练集，20% 临时集
train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=random_seed,
    shuffle=True
)

# 第二次划分：临时集平均分成验证集和测试集
validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=random_seed,
    shuffle=True
)

# =========================
# 创建输出文件夹
# =========================
os.makedirs(output_dir, exist_ok=True)

# =========================
# 保存 CSV
# =========================
train_path = os.path.join(output_dir, "train.csv")
validation_path = os.path.join(output_dir, "validation.csv")
test_path = os.path.join(output_dir, "test.csv")

train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
validation_df.to_csv(validation_path, index=False, encoding="utf-8-sig")
test_df.to_csv(test_path, index=False, encoding="utf-8-sig")

# =========================
# 输出划分结果
# =========================
total = len(df)

print("\n数据集划分完成：")
print(
    f"训练集：{len(train_df)} 条，"
    f"占比 {len(train_df) / total:.2%}"
)
print(
    f"验证集：{len(validation_df)} 条，"
    f"占比 {len(validation_df) / total:.2%}"
)
print(
    f"测试集：{len(test_df)} 条，"
    f"占比 {len(test_df) / total:.2%}"
)

print(f"\n文件已保存到：{output_dir}")
print(train_path)
print(validation_path)
print(test_path)