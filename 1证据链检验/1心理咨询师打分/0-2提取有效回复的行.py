import pandas as pd

# 读取CSV文件
df = pd.read_csv('test_predictions.csv')

# 筛选有效回复（status == 'success'）
valid_df = df[df['status'] == 'success']

# 提取前100条
top_100_valid = valid_df.head(100)

print(f"有效回复总数: {len(valid_df)}")
print(f"提取前100条: {len(top_100_valid)}")
print("="*60)

# 显示前10条预览
print("\n前10条预览:")
print(top_100_valid[['source_index', 'model', 'rag_mode', 'gold_label', 'status']].head(10))

# 显示列名
print(f"\n所有列: {list(top_100_valid.columns)}")

# 保存为CSV文件
top_100_valid.to_csv('top_100_valid_responses.csv', index=False, encoding='utf-8-sig')
print("\n已保存至 top_100_valid_responses.csv")

# 保存为JSON格式（包含完整内容）
top_100_valid.to_json('top_100_valid_responses.json', orient='records', force_ascii=False, indent=2)
print("已保存至 top_100_valid_responses.json")

# 查看gold_label分布
print("\ngold_label分布:")
print(top_100_valid['gold_label'].value_counts())