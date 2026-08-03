import pandas as pd

df = pd.read_csv(r'D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\cleaned\Depression_RAG_Knowledge_both_non_empty.csv')

valid_labels = ['minimum', 'moderate', 'mild', 'severe']
df_valid = df[df['severity_label'].isin(valid_labels)]

print(f"有效数据量: {len(df_valid)}")
print("原始分布:")
print(df_valid['severity_label'].value_counts())

TARGET = 125
sampled_dfs = []
remaining_dfs = []

for label, group in df_valid.groupby('severity_label'):
    if len(group) >= TARGET:
        sampled = group.sample(n=TARGET, random_state=42)
        remaining = group.drop(sampled.index)
    else:
        # 不足125条，进行过采样
        sampled = group.sample(n=TARGET, replace=True, random_state=42)
        remaining = pd.DataFrame()

    sampled_dfs.append(sampled)
    remaining_dfs.append(remaining)

sampled_df = pd.concat(sampled_dfs)
remaining_df = pd.concat(remaining_dfs)

sampled_df = sampled_df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n抽样数据量: {len(sampled_df)}")
print("抽样分布:")
print(sampled_df['severity_label'].value_counts())

sampled_df.to_csv(r'D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\split_by_phq9\sampled_2010_500_oversampled.csv', index=False)
remaining_df.to_csv(r'D:\3_python_project\2new_computer\26minirag\2自制训练数据\3证据链数据集\split_by_phq9\remaining_2010_data_oversampled.csv', index=False)