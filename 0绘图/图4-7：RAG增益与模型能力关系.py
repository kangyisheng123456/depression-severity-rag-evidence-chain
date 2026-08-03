import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

models = ['DeepSeek-v4-flash', 'Qwen3.5-plus', 'GPT-4o-mini', 'Gemini-3.5-flash-lite']
direct_acc = [8.78, 20.91, 25.84, 62.64]
gain = [54.57, 32.33, 0.28, -3.93]

sorted_indices = np.argsort(direct_acc)
models_sorted = [models[i] for i in sorted_indices]
direct_sorted = [direct_acc[i] for i in sorted_indices]
gain_sorted = [gain[i] for i in sorted_indices]

x = np.arange(len(models_sorted))
width = 0.6

fig, ax = plt.subplots(figsize=(10, 6))

bars_direct = ax.bar(x - width/2, direct_sorted, width, label='Direct Accuracy', color='#D3D3D3', alpha=0.5, edgecolor='gray')

colors_gain = ['#4ECDC4' if g > 0 else '#FF6B6B' for g in gain_sorted]
bars_gain = ax.bar(x + width/2, gain_sorted, width, label='RAG Gain', color=colors_gain, edgecolor='black', linewidth=0.8)

ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

ax.set_xlabel('Model (sorted by Direct accuracy)', fontsize=13, fontweight='bold')
ax.set_ylabel('Accuracy / Gain (percentage points)', fontsize=13, fontweight='bold')
ax.set_title('RAG Gain vs Model Base Capability', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models_sorted, fontsize=11)
ax.legend(loc='upper right', fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.3)

for i, (d, g) in enumerate(zip(direct_sorted, gain_sorted)):
    ax.text(i - width/2, d + 1, f'{d:.1f}%', ha='center', va='bottom', fontsize=9, color='gray')
    y_pos = g + 1 if g > 0 else g - 3
    va_pos = 'bottom' if g > 0 else 'top'
    ax.text(i + width/2, y_pos, f'{g:+.2f}%', ha='center', va=va_pos, fontsize=10, fontweight='bold', color=colors_gain[i])

plt.tight_layout()
plt.savefig('figure_4_7_gain_vs_capability.png', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_7_gain_vs_capability.pdf', dpi=300, bbox_inches='tight')
plt.show()