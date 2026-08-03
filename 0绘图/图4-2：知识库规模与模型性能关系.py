import matplotlib.pyplot as plt
import numpy as np
# 全局字体设置
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['legend.fontsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
# 数据
sizes = [100, 200, 300, 400, 500]
accuracy = [48.31, 51.97, 55.62, 58.15, 63.35]
weighted_f1 = [0.4915, 0.5412, 0.5758, 0.6024, 0.6483]

fig, ax1 = plt.subplots(figsize=(10, 6))

# 准确率曲线
color1 = '#2E86AB'
ax1.plot(sizes, accuracy, marker='o', linewidth=2.5, markersize=10, color=color1, label='Accuracy')
ax1.set_xlabel('Knowledge Base Size', fontsize=14, fontweight='bold')
ax1.set_ylabel('Accuracy (%)', color=color1, fontsize=14, fontweight='bold')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.set_ylim(40, 70)
ax1.grid(axis='y', linestyle='--', alpha=0.3)

# 对每个点标注数值
for i, v in enumerate(accuracy):
    ax1.text(sizes[i], v + 1.2, f'{v:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold', color=color1)

# Weighted F1曲线
ax2 = ax1.twinx()
color2 = '#A23B72'
ax2.plot(sizes, weighted_f1, marker='s', linewidth=2.5, markersize=10, color=color2, label='Weighted F1')
ax2.set_ylabel('Weighted F1', color=color2, fontsize=14, fontweight='bold')
ax2.tick_params(axis='y', labelcolor=color2)
ax2.set_ylim(0.4, 0.7)

for i, v in enumerate(weighted_f1):
    ax2.text(sizes[i], v + 0.015, f'{v:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color=color2)

# 图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=12)

ax1.set_title('Impact of Knowledge Base Size on RAG Performance', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig('figure_4_2_kb_size.pdf', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_2_kb_size.png', dpi=300, bbox_inches='tight')
plt.show()