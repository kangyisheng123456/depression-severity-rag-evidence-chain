import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# 使用平均值
categories = ['DeepSeek', 'Gemini', 'Qwen', 'GPT-4o-mini']
direct = [8.78, 62.64, 20.91, 25.84]
rag = [63.35, 58.71, 53.24, 26.12]
minirag = [8.78, 5.67, 20.27, 1.69]

# 归一化到0-100
max_val = 70
direct_norm = [d / max_val * 100 for d in direct]
rag_norm = [r / max_val * 100 for r in rag]
minirag_norm = [m / max_val * 100 for m in minirag]

angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
direct_norm += direct_norm[:1]
rag_norm += rag_norm[:1]
minirag_norm += minirag_norm[:1]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

ax.plot(angles, direct_norm, 'o-', linewidth=2, label='Direct', color='#B0BEC5')
ax.fill(angles, direct_norm, alpha=0.1, color='#B0BEC5')
ax.plot(angles, rag_norm, 'o-', linewidth=2, label='RAG', color='#4ECDC4')
ax.fill(angles, rag_norm, alpha=0.1, color='#4ECDC4')
ax.plot(angles, minirag_norm, 'o-', linewidth=2, label='MiniRAG', color='#FFB347')
ax.fill(angles, minirag_norm, alpha=0.1, color='#FFB347')

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11)
ax.set_ylim(0, 100)
ax.set_yticks([20, 40, 60, 80, 100])
ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'], fontsize=9)
ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0), fontsize=11)
ax.set_title('Radar Chart of Three Methods Across Models', fontsize=14, fontweight='bold', pad=20)
ax.grid(True)

plt.tight_layout()
plt.savefig('figure_4_5_radar.png', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_5_radar.pdf', dpi=300, bbox_inches='tight')
plt.show()