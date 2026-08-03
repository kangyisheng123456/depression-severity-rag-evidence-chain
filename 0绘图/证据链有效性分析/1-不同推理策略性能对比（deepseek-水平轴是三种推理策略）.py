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
# 数据（DeepSeek-v4-flash，F1转换为百分比）
# ==================================================
strategies = ['Direct', 'Chain-of-Thought', 'Evidence Chain']
accuracy = [8.78, 59.00, 63.35]           # %
weighted_f1 = [13.05, 62.42, 64.83]       # 0.1305→13.05%, 0.6242→62.42%, 0.6483→64.83%
traceability = ['N/A', 0.52, 0.89]

x = np.arange(len(strategies))
width = 0.35

fig, ax1 = plt.subplots(figsize=(12, 7))

# ==================================================
# 准确率柱状图（左轴）
# ==================================================
bars = ax1.bar(x - width/2, accuracy, width, label='Accuracy',
               color='#4ECDC4', edgecolor='black', linewidth=0.8)
ax1.set_xlabel('Reasoning Strategy', fontsize=14, fontweight='bold')
ax1.set_ylabel('Score (%)', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(strategies, fontsize=12)
ax1.set_ylim(0, 75)
ax1.grid(axis='y', linestyle='--', alpha=0.3)

# Accuracy数值标注
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 1.5,
             f'{height:.2f}%', ha='center', va='bottom',
             fontsize=11, fontweight='bold', color='#1a7a6e')

# ==================================================
# Weighted F1柱状图（右轴，百分比）
# ==================================================
ax2 = ax1.twinx()
bars2 = ax2.bar(x + width/2, weighted_f1, width, label='Weighted F1',
                color='#FF6B6B', edgecolor='black', linewidth=0.8)
ax2.set_ylabel('Weighted F1 (%)', fontsize=14, fontweight='bold', color='#FF6B6B')
ax2.set_ylim(0, 75)
ax2.tick_params(axis='y', labelcolor='#FF6B6B')

# Weighted F1数值标注（百分比）
for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 1.5,
             f'{height:.2f}%', ha='center', va='bottom',
             fontsize=11, fontweight='bold', color='#b33a3a')

# ==================================================
# Traceability标注
# ==================================================
for i, (s, t) in enumerate(zip(strategies, traceability)):
    if t != 'N/A':
        ax1.text(i, 70, f'Traceability: {t}',
                 ha='center', va='bottom',
                 fontsize=10, color='#A23B72', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3',
                          facecolor='#FFF3E0',
                          edgecolor='#A23B72',
                          linewidth=1.5))

# ==================================================
# 图例
# ==================================================
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2,
           loc='upper left', fontsize=12,
           bbox_to_anchor=(0.02, 0.98))

# ==================================================
# 标题
# ==================================================
ax1.set_title('Performance Comparison of Different Reasoning Strategies\n(DeepSeek-v4-flash, RAG)',
              fontsize=15, fontweight='bold', pad=20)

plt.tight_layout()

# ==================================================
# 保存图片
# ==================================================
plt.savefig('figure_4_7_strategy_comparison_percent.pdf', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_7_strategy_comparison_percent.png', dpi=300, bbox_inches='tight')
plt.show()

# ==================================================
# 打印验证数据
# ==================================================
print('='*60)
print('数据验证（DeepSeek-v4-flash，F1已转换为百分比）')
print('='*60)
print(f'{"Strategy":<20} {"Accuracy":<15} {"Weighted F1":<15} {"Traceability":<12}')
print('-'*60)
print(f'{"Direct":<20} {accuracy[0]:>6.2f}%      {weighted_f1[0]:>6.2f}%      {traceability[0]:<12}')
print(f'{"Chain-of-Thought":<20} {accuracy[1]:>6.2f}%      {weighted_f1[1]:>6.2f}%      {traceability[1]:<12}')
print(f'{"Evidence Chain":<20} {accuracy[2]:>6.2f}%      {weighted_f1[2]:>6.2f}%      {traceability[2]:<12}')
print('='*60)
print('\n性能提升（百分点）：')
print(f'CoT vs Direct: Accuracy +{accuracy[1]-accuracy[0]:.2f} pp, F1 +{weighted_f1[1]-weighted_f1[0]:.2f} pp')
print(f'Evidence Chain vs Direct: Accuracy +{accuracy[2]-accuracy[0]:.2f} pp, F1 +{weighted_f1[2]-weighted_f1[0]:.2f} pp')