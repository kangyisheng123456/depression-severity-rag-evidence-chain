import pandas as pd
import json

# 读取CSV文件
df = pd.read_csv('test_predictions.csv')

print("="*60)
print("有效回复统计")
print("="*60)

# 1. 总体统计
total = len(df)
print(f"\n总样本数: {total}")

# 2. 按状态统计
status_counts = df['status'].value_counts()
print(f"\n状态分布:")
for status, count in status_counts.items():
    print(f"  {status}: {count} ({count/total*100:.1f}%)")

# 3. 是否有回复内容（full_response是否为空）
has_response = df['full_response'].notna() & (df['full_response'] != '')
valid_response = df[df['status'] == 'success'].shape[0]

print(f"\n有效回复数 (status=success): {valid_response}")
print(f"有效回复率: {valid_response/total*100:.1f}%")

# 4. 按模型统计
print(f"\n按模型统计:")
model_stats = df.groupby('model').agg({
    'status': lambda x: (x == 'success').sum(),
    'source_index': 'count'
}).rename(columns={'status': 'success_count', 'source_index': 'total_count'})
model_stats['success_rate'] = (model_stats['success_count'] / model_stats['total_count'] * 100).round(1)
print(model_stats)

# 5. 按rag_mode统计
print(f"\n按rag_mode统计:")
rag_stats = df.groupby('rag_mode').agg({
    'status': lambda x: (x == 'success').sum(),
    'source_index': 'count'
}).rename(columns={'status': 'success_count', 'source_index': 'total_count'})
rag_stats['success_rate'] = (rag_stats['success_count'] / rag_stats['total_count'] * 100).round(1)
print(rag_stats)

# 6. 失败原因分析
failed = df[df['status'] != 'success']
if len(failed) > 0:
    print(f"\n失败样本数: {len(failed)}")
    print(f"失败原因:")
    error_counts = failed['error'].value_counts()
    for error, count in error_counts.items():
        print(f"  {error}: {count}")
else:
    print("\n没有失败样本")

# 7. 查看失败样本详情
print(f"\n失败样本详情:")
for idx, row in failed.iterrows():
    print(f"  Index: {row['source_index']}, Error: {row['error'][:100] if pd.notna(row['error']) else 'N/A'}...")

# 8. 检查full_response长度分布
print(f"\n回复长度统计 (仅成功样本):")
success_df = df[df['status'] == 'success']
print(f"  平均长度: {success_df['full_response'].str.len().mean():.0f} 字符")
print(f"  最短: {success_df['full_response'].str.len().min():.0f} 字符")
print(f"  最长: {success_df['full_response'].str.len().max():.0f} 字符")