import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 数据（请替换为实际的混淆矩阵）
# 格式：行=真实，列=预测
cm = np.array([
    [200, 22, 14, 7],    # minimum
    [10, 7, 7, 2],       # mild
    [20, 7, 9, 7],       # moderate
    [9, 3, 8, 7]         # severe
])

labels = ['minimum', 'mild', 'moderate', 'severe']

fig, ax = plt.subplots(figsize=(8, 6))

# 绘制热力图
sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
            xticklabels=labels, yticklabels=labels,
            linewidths=0.5, linecolor='white',
            cbar_kws={'label': 'Number of Samples'},
            ax=ax)

ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold')
ax.set_ylabel('Actual Label', fontsize=14, fontweight='bold')
ax.set_title('Confusion Matrix - Evidence Chain Strategy (DeepSeek-v4-flash)', fontsize=14, fontweight='bold')

# 调整字体
ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig('figure_4_6_confusion_matrix.pdf', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_6_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()