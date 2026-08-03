import matplotlib

# 必须放在 import matplotlib.pyplot 之前
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ==================================================
# 一键调整全部字体大小
# 只修改这里即可
# ==================================================
BASE_FONT_SIZE = 19

plt.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': BASE_FONT_SIZE,

    # 图标题
    'axes.titlesize': BASE_FONT_SIZE + 3,
    'axes.titleweight': 'bold',

    # 坐标轴标题
    'axes.labelsize': BASE_FONT_SIZE + 2,
    'axes.labelweight': 'bold',

    # 坐标刻度
    'xtick.labelsize': BASE_FONT_SIZE - 1,
    'ytick.labelsize': BASE_FONT_SIZE - 1,

    # 图例
    'legend.fontsize': BASE_FONT_SIZE,

    # 图片清晰度
    'figure.dpi': 300,
    'savefig.dpi': 300,

    # PDF中嵌入TrueType字体
    'pdf.fonttype': 42,
    'ps.fonttype': 42
})

# 柱顶数据字号
VALUE_FONT_SIZE = BASE_FONT_SIZE - 2


# ==================================================
# 数据准备
# 每个模型内部顺序：MiniRAG、Direct、RAG
# ==================================================
data = {
    'Model': (
        ['Gemini-3.5-flash-lite'] * 3
        + ['DeepSeek-v4-flash'] * 3
        + ['Qwen3.5-plus'] * 3
        + ['GPT-4o-mini'] * 3
    ),

    'Method': [
        'MiniRAG', 'Direct', 'RAG'
    ] * 4,

    'Accuracy': [
        # Gemini
        5.67, 62.64, 58.71,

        # DeepSeek
        8.78, 8.78, 63.35,

        # Qwen
        20.27, 20.91, 53.24,

        # GPT-4o-mini
        1.69, 25.84, 26.12
    ],

    'Weighted F1': [
        # Gemini
        0.0512, 0.6468, 0.6230,

        # DeepSeek
        0.1305, 0.1305, 0.6483,

        # Qwen
        0.2976, 0.3081, 0.5853,

        # GPT-4o-mini
        0.0209, 0.3075, 0.3078
    ]
}

df = pd.DataFrame(data)


# ==================================================
# 绘图参数
# ==================================================
colors = {
    'MiniRAG': '#FFB347',
    'Direct': '#FF6B6B',
    'RAG': '#2ECC71'
}

# 柱状图从左到右排列顺序
methods = [
    'MiniRAG',
    'Direct',
    'RAG'
]

models = df['Model'].unique()

# 显示时换行，避免模型名称重叠
display_models = [
    'Gemini-3.5-\nflash-lite',
    'DeepSeek-\nv4-flash',
    'Qwen3.5-\nplus',
    'GPT-4o-\nmini'
]

x = np.arange(len(models))
width = 0.25


# ==================================================
# 图1：Accuracy
# ==================================================
fig1, ax1 = plt.subplots(figsize=(14, 8))

for i, method in enumerate(methods):

    acc_values = df[
        df['Method'] == method
    ]['Accuracy'].values

    bars = ax1.bar(
        x + (i - 1) * width,
        acc_values,
        width,
        label=method,
        color=colors[method],
        edgecolor='black',
        linewidth=0.8
    )

    # 柱顶数值
    for bar in bars:
        height = bar.get_height()

        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.8,
            f'{height:.2f}%',
            ha='center',
            va='bottom',
            fontsize=VALUE_FONT_SIZE,
            fontweight='bold'
        )

ax1.set_xlabel('Model')
ax1.set_ylabel('Accuracy (%)')

# 如需标题，取消下面一行注释
# ax1.set_title('(a) Accuracy Comparison')

ax1.set_xticks(x)
ax1.set_xticklabels(display_models)

ax1.set_ylim(0, 75)

ax1.legend(
    loc='upper right'
)

ax1.grid(
    axis='y',
    linestyle='--',
    alpha=0.3
)

ax1.set_axisbelow(True)

fig1.tight_layout()

fig1.savefig(
    'accuracy_comparison.pdf',
    bbox_inches='tight'
)

fig1.savefig(
    'accuracy_comparison.png',
    bbox_inches='tight'
)


# ==================================================
# 图2：Weighted F1
# ==================================================
fig2, ax2 = plt.subplots(figsize=(14, 8))

for i, method in enumerate(methods):

    f1_values = df[
        df['Method'] == method
    ]['Weighted F1'].values

    bars = ax2.bar(
        x + (i - 1) * width,
        f1_values,
        width,
        label=method,
        color=colors[method],
        edgecolor='black',
        linewidth=0.8
    )

    # 柱顶数值
    for bar in bars:
        height = bar.get_height()

        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.015,
            f'{height:.4f}',
            ha='center',
            va='bottom',
            fontsize=VALUE_FONT_SIZE,
            fontweight='bold'
        )

ax2.set_xlabel('Model')
ax2.set_ylabel('Weighted F1 Score')

# 如需标题，取消下面一行注释
# ax2.set_title('(b) Weighted F1 Comparison')

ax2.set_xticks(x)
ax2.set_xticklabels(display_models)

ax2.set_ylim(0, 0.75)

ax2.legend(
    loc='upper right'
)

ax2.grid(
    axis='y',
    linestyle='--',
    alpha=0.3
)

ax2.set_axisbelow(True)

fig2.tight_layout()

fig2.savefig(
    'weighted_f1_comparison.pdf',
    bbox_inches='tight'
)

fig2.savefig(
    'weighted_f1_comparison.png',
    bbox_inches='tight'
)


# ==================================================
# ==================================================
# 图3：Δ Weighted F1（相对于Direct）
# ==================================================

# 转换为透视表，自动计算差值
f1_pivot = df.pivot(
    index='Model',
    columns='Method',
    values='Weighted F1'
)

# 保证模型顺序与前两张图一致
f1_pivot = f1_pivot.reindex(models)

# RAG和MiniRAG相对于Direct的差值
delta_rag_f1 = (
    f1_pivot['RAG']
    - f1_pivot['Direct']
).values

delta_minirag_f1 = (
    f1_pivot['MiniRAG']
    - f1_pivot['Direct']
).values

fig3, ax3 = plt.subplots(figsize=(14, 8))

delta_width = 0.30

# ==================================================
# 第三图单独设置颜色（蓝红组合）
# ==================================================
delta_colors = {
    'RAG vs Direct': '#3498DB',        # 蓝色
    'MiniRAG vs Direct': '#E74C3C'     # 红色
}

bars_rag_delta = ax3.bar(
    x - delta_width / 2,
    delta_rag_f1,
    delta_width,
    label='RAG vs Direct',
    color=delta_colors['RAG vs Direct'],
    edgecolor='black',
    linewidth=0.8
)

bars_minirag_delta = ax3.bar(
    x + delta_width / 2,
    delta_minirag_f1,
    delta_width,
    label='MiniRAG vs Direct',
    color=delta_colors['MiniRAG vs Direct'],
    edgecolor='black',
    linewidth=0.8
)

# ==================================================
# 差值柱状图数值标注
# 正值标在上方，负值标在下方
# ==================================================
def add_delta_labels(ax, bars):
    for bar in bars:
        height = bar.get_height()

        if height > 0:
            y_position = height + 0.018
            vertical_alignment = 'bottom'

        elif height < 0:
            y_position = height - 0.018
            vertical_alignment = 'top'

        else:
            y_position = 0.018
            vertical_alignment = 'bottom'

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_position,
            f'{height:+.4f}',
            ha='center',
            va=vertical_alignment,
            fontsize=VALUE_FONT_SIZE,
            fontweight='bold'
        )


add_delta_labels(ax3, bars_rag_delta)
add_delta_labels(ax3, bars_minirag_delta)

ax3.set_xlabel('Model')
ax3.set_ylabel(r'$\Delta$ Weighted F1 vs Direct')

# 如需标题，取消下面一行注释
# ax3.set_title(r'(c) $\Delta$ Weighted F1 Compared with Direct')

ax3.set_xticks(x)
ax3.set_xticklabels(display_models)

# 零基准线
ax3.axhline(
    y=0,
    color='black',
    linewidth=1.2
)

ax3.set_ylim(-0.68, 0.60)

ax3.legend(
    loc='upper right'
)

ax3.grid(
    axis='y',
    linestyle='--',
    alpha=0.3
)

ax3.set_axisbelow(True)

fig3.tight_layout()

fig3.savefig(
    'delta_weighted_f1_comparison.pdf',
    bbox_inches='tight'
)

fig3.savefig(
    'delta_weighted_f1_comparison.png',
    bbox_inches='tight'
)

# ==================================================
# 显示全部图像
# ==================================================
plt.show()


# ==================================================
# 打印原始数据验证
# ==================================================
print('\n原始数据顺序验证（MiniRAG在最左侧）：')

print(
    df[
        [
            'Model',
            'Method',
            'Accuracy',
            'Weighted F1'
        ]
    ].to_string(index=False)
)


# ==================================================
# 打印Δ Weighted F1验证
# ==================================================
delta_df = pd.DataFrame({
    'Model': models,
    'RAG Δ F1 vs Direct': delta_rag_f1,
    'MiniRAG Δ F1 vs Direct': delta_minirag_f1
})

print('\nΔ Weighted F1 数据验证：')

print(
    delta_df.to_string(
        index=False,
        float_format=lambda value: f'{value:+.4f}'
    )
)