import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')

# 全局字体设置
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# 数据准备
data = {
    'Model': ['Gemini-3.5-flash-lite']*3 + ['DeepSeek-v4-flash']*3 + ['Qwen3.5-plus']*3 + ['GPT-4o-mini']*3,
    'Method': ['MiniRAG', 'Direct', 'RAG']*4,
    'Accuracy': [5.67, 62.64, 58.71, 8.78, 8.78, 63.35, 20.27, 20.91, 53.24, 1.69, 25.84, 26.12],
    'Macro F1': [0.0714, 0.4036, 0.3857, 0.1133, 0.1133, 0.3792, 0.1885, 0.1935, 0.3650, 0.0594, 0.2511, 0.2467]
}
df = pd.DataFrame(data)

colors = {'MiniRAG': '#FFB347', 'Direct': '#FF6B6B', 'RAG': '#2ECC71'}
models = df['Model'].unique()
x = np.arange(len(models))
width = 0.25

# ========== 并排子图 ==========
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# 子图1: Accuracy
for i, method in enumerate(['MiniRAG', 'Direct', 'RAG']):
    acc_values = df[df['Method'] == method]['Accuracy'].values
    bars = ax1.bar(x + (i-1)*width, acc_values, width,
                   label=method, color=colors[method],
                   edgecolor='black', linewidth=0.8)
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.8,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=7)

ax1.set_xlabel('Model', fontsize=12, fontweight='bold')
ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax1.set_title('(a) Accuracy Comparison', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=9)
ax1.legend(loc='upper right', fontsize=10)
ax1.set_ylim(0, 75)
ax1.grid(axis='y', linestyle='--', alpha=0.3)

# 子图2: Macro F1
for i, method in enumerate(['MiniRAG', 'Direct', 'RAG']):
    f1_values = df[df['Method'] == method]['Macro F1'].values
    bars = ax2.bar(x + (i-1)*width, f1_values, width,
                   label=method, color=colors[method],
                   edgecolor='black', linewidth=0.8)
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.015,
                f'{height:.4f}', ha='center', va='bottom', fontsize=7)

ax2.set_xlabel('Model', fontsize=12, fontweight='bold')
ax2.set_ylabel('Macro F1 Score', fontsize=12, fontweight='bold')
ax2.set_title('(b) Macro F1 Comparison', fontsize=13, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(models, fontsize=9)
ax2.legend(loc='upper right', fontsize=10)
ax2.set_ylim(0, 0.45)
ax2.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig('accuracy_f1_combined.pdf', bbox_inches='tight')
plt.savefig('accuracy_f1_combined.png', bbox_inches='tight')
# plt.show()