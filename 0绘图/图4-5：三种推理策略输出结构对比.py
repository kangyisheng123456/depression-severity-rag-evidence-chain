import matplotlib.pyplot as plt
import numpy as np

# 数据
strategies = ['Direct', 'Chain-of-Thought', 'Evidence Chain']
output_structure = [
    'Category Only',
    'Reasoning + Category',
    'Evidence → Symptoms → PHQ-9 → Category'
]
citation = ['No', 'Partial', 'Explicit']
phq9_mapping = ['No', 'Occasional', 'Yes']
traceability = ['None', 'Low', 'High']

# 创建表格风格的可视化
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')

# 创建表格数据
table_data = [
    ['Strategy', 'Direct', 'Chain-of-Thought', 'Evidence Chain'],
    ['Output Structure', 'Category Only', 'Reasoning + Category', 'Evidence→Symptoms→PHQ-9→Category'],
    ['Cite Original Text', 'No', 'Partial', 'Explicit'],
    ['PHQ-9 Mapping', 'No', 'Occasional', 'Yes'],
    ['Traceability', 'None', 'Low', 'High']
]

# 颜色标记
colors = [['#F5F5F5']*4 for _ in range(5)]
colors[0] = ['#2C3E50', '#2C3E50', '#2C3E50', '#2C3E50']  # 标题行
colors[1][1] = '#FF6B6B'
colors[1][2] = '#FFB347'
colors[1][3] = '#4ECDC4'
colors[2][1] = '#FF6B6B'
colors[2][2] = '#FFB347'
colors[2][3] = '#4ECDC4'
colors[3][1] = '#FF6B6B'
colors[3][2] = '#FFB347'
colors[3][3] = '#4ECDC4'
colors[4][1] = '#FF6B6B'
colors[4][2] = '#FFB347'
colors[4][3] = '#4ECDC4'

table = ax.table(cellText=table_data, cellLoc='center', loc='center', cellColours=colors)

# 设置表格样式
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.5)

# 设置标题行字体颜色为白色
for i in range(4):
    table[(0, i)].set_text_props(color='white', fontweight='bold')

plt.title('Comparison of Output Structures Across Three Reasoning Strategies', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('figure_4_5_structure_comparison.pdf', dpi=300, bbox_inches='tight')
plt.savefig('figure_4_5_structure_comparison.png', dpi=300, bbox_inches='tight')
plt.show()