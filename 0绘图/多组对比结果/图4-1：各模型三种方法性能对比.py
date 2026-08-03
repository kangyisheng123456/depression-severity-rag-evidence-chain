import matplotlib.pyplot as plt
import numpy as np

# 全局字体设置
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# 数据
models = ['DeepSeek-v4-flash', 'Gemini-3.5-flash-lite', 'Qwen3.5-plus', 'GPT-4o-mini']
direct = [8.78, 62.64, 20.91, 25.84]
rag = [63.35, 58.71, 53.24, 26.12]
minirag = [8.78, 5.67, 20.27, 1.69]

x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 7))
bars1 = ax.bar(x - width, direct, width, label='Direct', color='#B0BEC5', edgecolor='black', linewidth=0.8)
bars2 = ax.bar(x, rag, width, label='RAG', color='#4ECDC4', edgecolor='black', linewidth=0.8)
bars3 = ax.bar(x + width, minirag, width, label='MiniRAG', color='#FFB347', edgecolor='black', linewidth=0.8)

ax.set_xlabel('Model', fontsize=13, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=13, fontweight='bold')
ax.set_title('Performance Comparison of Three Methods Across Different Models', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.legend(loc='upper right', fontsize=11)
ax.set_ylim(0, 75)
ax.grid(axis='y', linestyle='--', alpha=0.3)

# 标注数值
for bar in bars1:
    height = bar.get_height()
    if height > 1:
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.8, f'{height:.2f}%', ha='center', va='bottom', fontsize=8)
for bar in bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.8, f'{height:.2f}%', ha='center', va='bottom', fontsize=8)
for bar in bars3:
    height = bar.get_height()
    if height > 1:
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.8, f'{height:.2f}%', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('figure_4_1_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_1_comparison.pdf', dpi=300, bbox_inches='tight')
plt.show()