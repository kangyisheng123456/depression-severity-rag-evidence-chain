import pandas as pd

# ==================================================
# 读取已有评分结果
# ==================================================
print("=" * 60)
print("📊 重新统计专家评分（无需重新调用LLM）")
print("=" * 60)

df = pd.read_csv('expert_evaluation_checkpoint_v2.csv', encoding='utf-8-sig')

# 只保留成功的样本
valid = df[df['status'] == 'success']
print(f"\n✅ 有效样本数: {len(valid)}")

# ==================================================
# 定义评估维度
# ==================================================
dimensions = {
    '文本证据提取准确性': 'evidence_score',
    '症状识别合理性': 'symptom_score',
    'PHQ-9条目映射准确性': 'phq9_score',
    '整体判断一致性': 'severity_score'
}

# ==================================================
# 计算两种指标
# ==================================================
print("\n" + "=" * 60)
print("📊 各维度评分统计")
print("=" * 60)

results = []

for name, col in dimensions.items():
    scores = valid[col].dropna()

    if len(scores) == 0:
        continue

    # 基础统计
    avg_score = scores.mean()
    std_score = scores.std()

    # 严格正确率（≥4分）
    strict_correct = (scores >= 4).mean() * 100

    # 可接受率（≥3分）
    acceptable = (scores >= 3).mean() * 100

    # 各分数占比
    pct_1 = (scores == 1).mean() * 100
    pct_2 = (scores == 2).mean() * 100
    pct_3 = (scores == 3).mean() * 100
    pct_4 = (scores == 4).mean() * 100
    pct_5 = (scores == 5).mean() * 100

    results.append({
        '评估维度': name,
        '样本数': len(scores),
        '平均分': f"{avg_score:.2f}",
        '标准差': f"{std_score:.2f}",
        '1分占比': f"{pct_1:.1f}%",
        '2分占比': f"{pct_2:.1f}%",
        '3分占比': f"{pct_3:.1f}%",
        '4分占比': f"{pct_4:.1f}%",
        '5分占比': f"{pct_5:.1f}%",
        '可接受率(≥3分)': f"{acceptable:.1f}%",
        '严格正确率(≥4分)': f"{strict_correct:.1f}%"
    })

df_stats = pd.DataFrame(results)
print(df_stats.to_string(index=False))

# ==================================================
# 生成论文用表格：可接受率
# ==================================================
print("\n" + "=" * 60)
print("📊 表：各环节可接受率（≥3分）和正确率（≥4分）")
print("=" * 60)

paper_table = []
for name, col in dimensions.items():
    scores = valid[col].dropna()
    if len(scores) == 0:
        continue
    acceptable = (scores >= 3).mean() * 100
    strict = (scores >= 4).mean() * 100
    paper_table.append({
        '推理环节': name.replace('准确性', '').replace('合理性', '').replace('一致性', ''),
        '可接受率(≥3分)': f"{acceptable:.1f}%",
        '正确率(≥4分)': f"{strict:.1f}%"
    })

df_paper = pd.DataFrame(paper_table)
print(df_paper.to_string(index=False))

# ==================================================
# 保存结果
# ==================================================
df_stats.to_csv('统计结果_各维度详细.csv', index=False, encoding='utf-8-sig')
df_paper.to_csv('统计结果_论文表格.csv', index=False, encoding='utf-8-sig')

print("\n" + "=" * 60)
print("✅ 分析完成！")
print("=" * 60)
print("\n输出文件:")
print("  - 统计结果_各维度详细.csv")
print("  - 统计结果_论文表格.csv")