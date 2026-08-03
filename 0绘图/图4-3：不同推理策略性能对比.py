import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 19
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['legend.fontsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
# 数据
strategies = ['Direct', 'Chain-of-Thought', 'Evidence Chain']
accuracy = [46.89, 59.00, 63.35]
weighted_f1 = [0.5346, 0.6242, 0.6483]
traceability = ['N/A', 0.52, 0.89]

x = np.arange(len(strategies))
width = 0.35

fig, ax1 = plt.subplots(figsize=(10, 6))

# 准确率柱状图
bars = ax1.bar(x - width/2, accuracy, width, label='Accuracy', color='#4ECDC4', edgecolor='black', linewidth=0.8)
ax1.set_xlabel('Strategy', fontsize=14, fontweight='bold')
ax1.set_ylabel('value', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(strategies, fontsize=12)
ax1.set_ylim(0, 75)
ax1.grid(axis='y', linestyle='--', alpha=0.3)

for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 1, f'{height:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

# Weighted F1
ax2 = ax1.twinx()
bars2 = ax2.bar(x + width/2, weighted_f1, width, label='Weighted F1', color='#FF6B6B', edgecolor='black', linewidth=0.8)
ax2.set_ylabel('Weighted F1', fontsize=14, fontweight='bold')
ax2.set_ylim(0, 0.8)

for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02, f'{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 可追溯性标注
for i, (s, t) in enumerate(zip(strategies, traceability)):
    if t != 'N/A':
        ax1.text(i, 68, f'Traceability: {t}', ha='center', va='bottom', fontsize=10, color='#A23B72', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF3E0', edgecolor='#A23B72'))

# 图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=12)

ax1.set_title('Performance Comparison of Different Reasoning Strategies', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig('figure_4_3_strategy_comparison.pdf', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_3_strategy_comparison.png', dpi=300, bbox_inches='tight')
# plt.show()