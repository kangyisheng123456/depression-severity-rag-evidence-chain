import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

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
models = ['DeepSeek-v4-flash', 'Gemini-3.5-flash-lite', 'Qwen3.5-plus', 'GPT-4o-mini']
direct = [8.78, 62.64, 20.91, 25.84]
rag = [63.35, 58.71, 53.24, 26.12]
minirag = [8.78, 5.67, 20.27, 1.69]

x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 7))
bars1 = ax.bar(x - width, direct, width, label='Direct', color='#FF6B6B', edgecolor='black', linewidth=0.8)
bars2 = ax.bar(x, rag, width, label='RAG', color='#4ECDC4', edgecolor='black', linewidth=0.8)
bars3 = ax.bar(x + width, minirag, width, label='MiniRAG', color='#FFB347', edgecolor='black', linewidth=0.8)

# 标记最佳性能（RAG on DeepSeek-v4-flash）
best_idx = 0  # DeepSeek-v4-flash
best_bar = bars2[best_idx]
best_height = best_bar.get_height()
# 添加星标或高亮
ax.text(best_bar.get_x() + best_bar.get_width()/2., best_height + 3, '★ Best',
        ha='center', va='bottom', fontsize=13, color='red', fontweight='bold')

# 可选：改变最佳柱子的颜色或添加边框
best_bar.set_color('#2ECC71')  # 亮绿色突出显示
best_bar.set_edgecolor('red')
best_bar.set_linewidth(2)

ax.set_xlabel('Model', fontsize=14, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
ax.set_title('Performance Comparison: RAG Outperforms on DeepSeek-v4-flash', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.legend(loc='upper right', fontsize=12)
ax.set_ylim(0, 75)
ax.grid(axis='y', linestyle='--', alpha=0.3)

# 在柱子上标注数值
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:  # 避免负值或零值标注位置问题
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('figure_4_1_comparison_highlighted.pdf', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_1_comparison_highlighted.png', dpi=300, bbox_inches='tight')
plt.show()

# 打印统计信息
print("="*50)
print("性能统计:")
print("="*50)
print(f"最佳性能: RAG on DeepSeek-v4-flash = 63.35%")
print(f"次佳性能: Direct on Gemini-3.5-flash-lite = 62.64%")
print(f"RAG平均提升: {np.mean([63.35-8.78, 58.71-62.64, 53.24-20.91, 26.12-25.84]):.2f}%")
print(f"RAG vs Direct 平均: {np.mean(rag) - np.mean(direct):.2f}%")