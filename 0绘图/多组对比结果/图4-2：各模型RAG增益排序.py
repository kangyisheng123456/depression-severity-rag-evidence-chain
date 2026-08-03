import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# 按Direct准确率从低到高排列
models = ['DeepSeek-v4-flash', 'Qwen3.5-plus', 'GPT-4o-mini', 'Gemini-3.5-flash-lite']
direct_acc = [8.78, 20.91, 25.84, 62.64]
rag_acc = [63.35, 53.24, 26.12, 58.71]
gain = [54.57, 32.33, 0.28, -3.93]

x = np.arange(len(models))
width = 0.6

fig, ax = plt.subplots(figsize=(10, 6))

# Direct准确率（灰色背景柱）
bars_direct = ax.bar(x - width/2, direct_acc, width, label='Direct Accuracy', color='#D3D3D3', alpha=0.6, edgecolor='gray', linewidth=0.8)

# RAG增益（彩色柱）
colors_gain = ['#4ECDC4' if g > 0 else '#FF6B6B' for g in gain]
bars_gain = ax.bar(x + width/2, gain, width, label='RAG Gain', color=colors_gain, edgecolor='black', linewidth=0.8)

# 零基线
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

ax.set_xlabel('Model (sorted by Direct accuracy)', fontsize=13, fontweight='bold')
ax.set_ylabel('Accuracy / Gain (percentage points)', fontsize=13, fontweight='bold')
ax.set_title('RAG Gain vs Model Base Capability', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.legend(loc='upper right', fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.3)

# 标注数值
for i, (d, g) in enumerate(zip(direct_acc, gain)):
    # Direct标注在柱子上方
    ax.text(i - width/2, d + 1.2, f'{d:.2f}%', ha='center', va='bottom', fontsize=9, color='#555555')
    # Gain标注在柱子内部或上方
    if g > 0:
        ax.text(i + width/2, g + 1.2, f'+{g:.2f}%', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#4ECDC4')
    else:
        ax.text(i + width/2, g - 2.5, f'{g:.2f}%', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#FF6B6B')

# 添加从左到右的箭头表示能力增强
ax.annotate('', xy=(3, -8), xytext=(0, -8),
            arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))
ax.text(1.5, -9.5, 'Increasing base capability', ha='center', va='top', fontsize=10, color='gray', fontstyle='italic')

plt.tight_layout()
plt.savefig('figure_4_2_gain_vs_capability.png', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_2_gain_vs_capability.pdf', dpi=300, bbox_inches='tight')
plt.show()