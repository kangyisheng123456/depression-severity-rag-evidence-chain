import matplotlib.pyplot as plt
import numpy as np

# 数据（模拟数据，请替换为实际数据）
stages = ['Initial', 'Evidence Extraction', 'Symptom Recognition', 'PHQ-9 Mapping', 'Severity Judgment']
# 假设各环节正确率：证据提取92%，症状识别85%，PHQ-9映射78%，综合判断63%
extraction_acc = 90.0  # 证据提取正确率
symptom_acc = 78.0     # 症状识别正确率（在证据提取正确的基础上）
mapping_acc = 72.0     # PHQ-9映射正确率（在症状识别正确的基础上）
final_acc = 63.35      # 最终判断正确率

# 计算各环节损失
loss_extraction = 100 - extraction_acc
loss_symptom = extraction_acc - symptom_acc
loss_mapping = symptom_acc - mapping_acc
loss_judgment = mapping_acc - final_acc

fig, ax = plt.subplots(figsize=(12, 6))

# 累积正确率
correct_rates = [100, extraction_acc, symptom_acc, mapping_acc, final_acc]
losses = [0, loss_extraction, loss_symptom, loss_mapping, loss_judgment]
colors = ['#4ECDC4', '#4ECDC4', '#FFB347', '#FF6B6B', '#A23B72']

# 绘制瀑布图
bars = ax.bar(stages, correct_rates, color=colors, edgecolor='black', linewidth=0.8)

# 标注数值
for i, (bar, rate) in enumerate(zip(bars, correct_rates)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 1, f'{rate:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    # 标注损失
    if i > 0 and losses[i] > 0:
        ax.text(bar.get_x() + bar.get_width()/2., height/2, f'-{losses[i]:.1f}%', ha='center', va='center', fontsize=9, color='white', fontweight='bold')

# 添加箭头表示下降
for i in range(len(stages)-1):
    ax.annotate('', xy=(i+1, correct_rates[i+1]), xytext=(i, correct_rates[i]),
                arrowprops=dict(arrowstyle='->', color='gray', lw=1.5, alpha=0.5))

ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
ax.set_title('Evidence Chain Stage-wise Accuracy (Cumulative)', fontsize=16, fontweight='bold')
ax.set_ylim(0, 110)
ax.grid(axis='y', linestyle='--', alpha=0.2)

plt.tight_layout()
plt.savefig('figure_4_4_waterfall.pdf', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_4_waterfall.png', dpi=300, bbox_inches='tight')
plt.show()