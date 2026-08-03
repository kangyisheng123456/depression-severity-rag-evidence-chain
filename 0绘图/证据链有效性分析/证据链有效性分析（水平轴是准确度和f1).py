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

# ==================================================
# 数据（使用正确的DeepSeek-v4-flash数据）
# ==================================================
metrics = ['Accuracy', 'Weighted F1']

# 正确的DeepSeek-v4-flash数据（RAG策略下）
direct = [8.78, 13.05]           # 8.78%, 0.1305 → 13.05%
cot = [59.00, 62.42]             # Chain-of-Thought
evidence = [63.35, 64.83]        # Evidence Chain (RAG)

# Traceability数据
traceability = {
    'Direct': 'N/A',
    'CoT': 0.52,
    'Evidence Chain': 0.89
}

x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 8))

# ==================================================
# 柱状图
# ==================================================
bars1 = ax.bar(x - width, direct, width, label='Direct Prediction',
               color='#95A5A6', edgecolor='black', linewidth=0.8)
bars2 = ax.bar(x, cot, width, label='Chain-of-Thought',
               color='#3498DB', edgecolor='black', linewidth=0.8)
bars3 = ax.bar(x + width, evidence, width, label='Evidence Chain (RAG)',
               color='#E74C3C', edgecolor='black', linewidth=0.8)

# ==================================================
# 数值标注
# ==================================================
def add_labels(bars):
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1.5,
                f'{height:.2f}%', ha='center', va='bottom',
                fontsize=10, fontweight='bold')

add_labels(bars1)
add_labels(bars2)
add_labels(bars3)

# ==================================================
# Traceability标注
# ==================================================
# CoT的Traceability
ax.text(x[0] - 0.05, 65, 'Trace: 0.52',
        ha='center', va='bottom', fontsize=10,
        color='#3498DB', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#E3F2FD', edgecolor='#3498DB'))

# Evidence Chain的Traceability
ax.text(x[0] + 0.35, 69, 'Trace: 0.89',
        ha='center', va='bottom', fontsize=10,
        color='#E74C3C', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFEBEE', edgecolor='#E74C3C'))

# ==================================================
# 图表格式
# ==================================================
ax.set_xlabel('Evaluation Metric', fontsize=14, fontweight='bold')
ax.set_ylabel('Score (%)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(['Accuracy', 'Weighted F1'], fontsize=13, fontweight='bold')
ax.set_ylim(0, 75)
ax.legend(loc='upper right', fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.3)
ax.set_axisbelow(True)

ax.set_title('Performance Comparison of Different Reasoning Strategies\n(DeepSeek-v4-flash)',
             fontsize=15, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('figure_4_7_strategy_comparison_corrected.pdf', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_7_strategy_comparison_corrected.png', dpi=300, bbox_inches='tight')
plt.show()

# ==================================================
# 打印验证
# ==================================================
print('='*60)
print('修正后的数据验证（DeepSeek-v4-flash）')
print('='*60)
print(f'{"Strategy":<20} {"Accuracy":<15} {"Weighted F1":<15} {"Traceability":<12}')
print('-'*60)
print(f'{"Direct Prediction":<20} {8.78:>6.2f}%      {13.05:>6.2f}%      {"N/A":<12}')
print(f'{"Chain-of-Thought":<20} {59.00:>6.2f}%      {62.42:>6.2f}%      {0.52:<12}')
print(f'{"Evidence Chain":<20} {63.35:>6.2f}%      {64.83:>6.2f}%      {0.89:<12}')