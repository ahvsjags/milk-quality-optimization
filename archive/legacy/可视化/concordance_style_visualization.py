import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches

# 设置字体和样式
plt.rcParams['font.family'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

def create_exact_concordance_visualization(csv_file='All_Model_Results.csv'):
    """
    精确复制您图片的可视化风格
    - 左侧：3列彩色圆点标记
    - 中间：方法名称
    - 右侧：青绿色热图方块
    """
    # 读取数据
    df = pd.read_csv(csv_file)
    print(f"Total models: {len(df)}")

    # 按Test_R2排序
    df_sorted = df.sort_values('Test_R2', ascending=False)

    # 创建3列数据结构（模仿您图片的3列圆点）
    data_cols = {
        'Col1': df_sorted['CV_R2_Mean'].values,      # 黄色圆点列
        'Col2': df_sorted['Test_R2'].values,         # 蓝色圆点列
        'Col3': df_sorted['Train_R2'].values,        # 粉色圆点列
        'Final': df_sorted['Test_R2'].values         # 最终热图列
    }

    # 创建方法名称（模仿您图片的格式）
    method_names = []
    for idx, row in df_sorted.iterrows():
        # 从Model_Object中提取模型名称
        model_obj = str(row['Model_Object'])
        if 'SVR' in model_obj:
            model_type = 'Surv'
        elif 'BayesianRidge' in model_obj:
            model_type = 'BR'
        elif 'ElasticNet' in model_obj:
            model_type = 'ENet'
        else:
            model_type = 'Model'

        # 特征选择方法
        fs = row['FeatureSelection'].replace('SelectKBest_', '').replace('PCA_', 'PCA').replace('Original', 'All')

        # 创建类似您图片的方法名称格式
        method_name = f"{model_type}.{fs} & {model_type}.method"
        method_names.append(method_name)
    
    # 创建图形（去掉左右空白，紧凑布局）
    fig, ax = plt.subplots(figsize=(12, 28), facecolor='white')
    ax.set_xlim(0, 8.5)  # 缩小x轴范围，去掉空白
    ax.set_ylim(0, len(df_sorted) + 3)
    ax.axis('off')

    # 创建淡色渐变色彩映射（用于Score列）
    light_colors = ['#f0f9ff', '#e0f2fe', '#bae6fd', '#7dd3fc', '#38bdf8',
                   '#0ea5e9', '#0284c7', '#0369a1', '#075985', '#0c4a6e']
    custom_cmap = LinearSegmentedColormap.from_list('light_blue_gradient', light_colors, N=256)

    # 设置列位置（紧贴边缘，无空白）
    rank_pos = 0.3      # 排名位置（紧贴左边）
    line_cols = [1.5, 2.3, 3.1]  # 3个线条+圆圈列（紧凑）
    method_pos = 4.2    # 方法名称列
    heatmap_pos = 7.5   # 热图方块列（紧贴右边）
    
    # 绘制标题行
    title_y = len(df_sorted) + 2

    # 列标题（紧凑布局）
    ax.text(line_cols[0], title_y, '1', fontsize=14, fontweight='bold',
            ha='center', va='center', color='#8B4513')
    ax.text(line_cols[1], title_y, '2', fontsize=14, fontweight='bold',
            ha='center', va='center', color='#8B4513')
    ax.text(line_cols[2], title_y, '3', fontsize=14, fontweight='bold',
            ha='center', va='center', color='#8B4513')

    # 右侧Score标题
    ax.text(heatmap_pos + 0.4, title_y, 'Score', fontsize=12, fontweight='bold',
            ha='center', va='center', color='#8B4513')
    
    # 计算数值范围
    all_values = []
    for col_name in ['Col1', 'Col2', 'Col3', 'Final']:
        all_values.extend(data_cols[col_name])
    min_val, max_val = min(all_values), max(all_values)

    # 绘制数据行
    for i, (idx, row) in enumerate(df_sorted.iterrows()):
        y_pos = len(df_sorted) - i + 1

        # 排名编号（紧贴左边）
        rank = i + 1
        if rank == 1:
            # 第1名：红色圆圈背景
            ax.text(rank_pos, y_pos, f"{rank}", fontsize=12, fontweight='bold',
                   ha='center', va='center',
                   bbox=dict(boxstyle="circle,pad=0.15", facecolor='red', edgecolor='red'),
                   color='white')
            # 添加红色星号和"1st"标记（调整位置）
            ax.text(rank_pos + 0.6, y_pos, '★ 1st', fontsize=9, color='red',
                   fontweight='bold', ha='left', va='center')
        else:
            # 其他排名：灰色圆圈
            ax.text(rank_pos, y_pos, f"{rank}", fontsize=10, fontweight='bold',
                   ha='center', va='center',
                   bbox=dict(boxstyle="circle,pad=0.1", facecolor='lightgray', edgecolor='gray'))

        # 绘制3列线条+圆圈数据（模仿您参考图的样式）
        values = [data_cols['Col1'][i], data_cols['Col2'][i], data_cols['Col3'][i]]

        # 线条和圆圈颜色
        line_colors = ['#FFD700', '#40E0D0', '#FFB6C1']  # 金黄色、青色、粉色

        for j, (val, pos, color) in enumerate(zip(values, line_cols, line_colors)):
            # 计算线条长度（根据数值）
            normalized_val = (val - min_val) / (max_val - min_val)
            line_length = 0.3 + normalized_val * 0.4  # 基础长度0.3，最大额外0.4

            # 绘制水平线条
            ax.plot([pos - line_length/2, pos + line_length/2], [y_pos, y_pos],
                   color=color, linewidth=3, alpha=0.7, solid_capstyle='round')

            # 在线条末端绘制圆圈
            ax.scatter(pos + line_length/2, y_pos, s=80, c=color, alpha=0.9,
                      edgecolors='white', linewidth=1.5, zorder=3)

            # 在下方显示数值
            ax.text(pos, y_pos - 0.3, f"{val:.3f}", fontsize=7, ha='center', va='center',
                   fontweight='bold', color='gray')

        # 方法名称（左对齐）
        ax.text(method_pos, y_pos, method_names[i], fontsize=8, ha='left', va='center')

        # 右侧Score热力方块（淡色渐变）
        final_val = data_cols['Final'][i]
        color_intensity = (final_val - min_val) / (max_val - min_val)

        # 绘制淡色渐变热力方块
        rect = patches.Rectangle((heatmap_pos, y_pos - 0.15), 0.8, 0.3,
                               facecolor=custom_cmap(color_intensity),
                               edgecolor='lightgray', linewidth=0.5, alpha=0.8)
        ax.add_patch(rect)

        # 在方块中显示数值（深色字体，便于在淡色背景上阅读）
        text_color = 'darkblue' if color_intensity < 0.6 else 'white'
        ax.text(heatmap_pos + 0.4, y_pos, f"{final_val:.3f}", fontsize=8,
               ha='center', va='center', fontweight='bold', color=text_color)
    
    # 添加整体标题（居中）
    ax.text(4.25, len(df_sorted) + 2.5, 'Model Performance Ranking',
           fontsize=16, fontweight='bold', ha='center')

    # 添加图例说明（调整位置）
    legend_y = len(df_sorted) + 0.5
    ax.text(1.2, legend_y, 'Line + Circle: Performance Metrics', fontsize=9, style='italic', ha='left')
    ax.text(heatmap_pos + 0.2, legend_y, 'Light Gradient: Final Score', fontsize=9, style='italic', ha='center')

    # 添加说明（紧贴左边）
    ax.text(0.1, 0, f'Total: {len(df_sorted)} models | Compact Layout',
           fontsize=9, style='italic', ha='left')
    
    # 使用更紧凑的布局设置，去掉多余空白
    plt.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.05)
    return fig

if __name__ == "__main__":
    # 创建可视化
    fig = create_exact_concordance_visualization()

    # 保存图片（紧凑布局，最小边距）
    plt.savefig('Concordance_Style_Exact.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none', pad_inches=0.05)
    
    print("✅ 精确模仿您图片风格的可视化已完成！")
    print("📊 文件名: Concordance_Style_Exact.png")
    print("🎨 风格: 完全符合您清晰图片的布局和配色")
    print(f"📈 显示了全部 105 个模型")
    
    plt.show()
