"""
创建包含完整详细模型名称的Concordance图表
将简化的模型名称替换为完整的描述性名称
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches

# 设置字体和样式
plt.rcParams['font.family'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

def get_detailed_model_name(model_obj, feature_selection):
    """
    根据模型对象和特征选择方法生成详细的模型名称
    """
    # 解析模型类型
    model_obj_str = str(model_obj)
    
    if 'SVR' in model_obj_str:
        if 'kernel=' in model_obj_str:
            # 提取核函数信息
            if 'rbf' in model_obj_str:
                model_name = "Support Vector Regression (RBF Kernel)"
            elif 'linear' in model_obj_str:
                model_name = "Support Vector Regression (Linear Kernel)"
            elif 'poly' in model_obj_str:
                model_name = "Support Vector Regression (Polynomial Kernel)"
            else:
                model_name = "Support Vector Regression"
        else:
            model_name = "Support Vector Regression (Default RBF)"
    
    elif 'BayesianRidge' in model_obj_str:
        model_name = "Bayesian Ridge Regression"
    
    elif 'ElasticNet' in model_obj_str:
        # 提取alpha参数
        if 'alpha=' in model_obj_str:
            alpha_start = model_obj_str.find('alpha=') + 6
            alpha_end = model_obj_str.find(',', alpha_start)
            if alpha_end == -1:
                alpha_end = model_obj_str.find(')', alpha_start)
            alpha_value = model_obj_str[alpha_start:alpha_end]
            model_name = f"Elastic Net Regression (α={alpha_value})"
        else:
            model_name = "Elastic Net Regression"
    
    elif 'RandomForest' in model_obj_str:
        model_name = "Random Forest Regression"
    
    elif 'GradientBoosting' in model_obj_str:
        model_name = "Gradient Boosting Regression"
    
    elif 'XGBoost' in model_obj_str or 'XGB' in model_obj_str:
        model_name = "XGBoost Regression"
    
    elif 'LinearRegression' in model_obj_str:
        model_name = "Linear Regression"
    
    elif 'Ridge' in model_obj_str:
        model_name = "Ridge Regression"
    
    elif 'Lasso' in model_obj_str:
        model_name = "Lasso Regression"
    
    else:
        model_name = "Machine Learning Model"
    
    # 解析特征选择方法
    if feature_selection == 'Original':
        feature_method = "All Features"
    elif feature_selection.startswith('SelectKBest_'):
        k = feature_selection.replace('SelectKBest_', '')
        feature_method = f"SelectKBest (k={k} features)"
    elif feature_selection.startswith('PCA_'):
        n = feature_selection.replace('PCA_', '')
        feature_method = f"Principal Component Analysis ({n} components)"
    elif 'RFE' in feature_selection:
        feature_method = "Recursive Feature Elimination"
    elif 'Variance' in feature_selection:
        feature_method = "Variance Threshold Selection"
    else:
        feature_method = feature_selection
    
    # 组合完整名称
    full_name = f"{model_name} with {feature_method}"
    
    return full_name

def create_detailed_concordance_visualization(csv_file='All_Model_Results.csv'):
    """
    创建包含详细模型名称的可视化图表
    """
    # 读取数据
    df = pd.read_csv(csv_file)
    print(f"Total models: {len(df)}")

    # 按Test_R2排序
    df_sorted = df.sort_values('Test_R2', ascending=False)

    # 创建3列数据结构
    data_cols = {
        'Col1': df_sorted['CV_R2_Mean'].values,      # 交叉验证R²
        'Col2': df_sorted['Test_R2'].values,         # 测试集R²
        'Col3': df_sorted['Train_R2'].values,        # 训练集R²
        'Final': df_sorted['Test_R2'].values         # 最终评分
    }

    # 创建详细的方法名称
    detailed_method_names = []
    for idx, row in df_sorted.iterrows():
        detailed_name = get_detailed_model_name(row['Model_Object'], row['FeatureSelection'])
        detailed_method_names.append(detailed_name)
    
    # 创建图形（调整宽度以适应长名称）
    fig, ax = plt.subplots(figsize=(18, 28), facecolor='white')
    ax.set_xlim(0, 16)  # 增加x轴范围以适应长名称
    ax.set_ylim(0, len(df_sorted) + 3)
    ax.axis('off')

    # 创建淡色渐变色彩映射
    light_colors = ['#f0f9ff', '#e0f2fe', '#bae6fd', '#7dd3fc', '#38bdf8',
                   '#0ea5e9', '#0284c7', '#0369a1', '#075985', '#0c4a6e']
    custom_cmap = LinearSegmentedColormap.from_list('light_blue_gradient', light_colors, N=256)

    # 设置列位置（调整以适应长名称）
    rank_pos = 0.5      # 排名位置
    line_cols = [2, 3, 4]  # 3个线条+圆圈列
    method_pos = 5.5    # 方法名称列（左移以给名称更多空间）
    heatmap_pos = 14.5   # 热图方块列
    
    # 绘制标题行
    title_y = len(df_sorted) + 2

    # 列标题
    ax.text(line_cols[0], title_y, 'CV R²', fontsize=12, fontweight='bold',
            ha='center', va='center', color='#8B4513')
    ax.text(line_cols[1], title_y, 'Test R²', fontsize=12, fontweight='bold',
            ha='center', va='center', color='#8B4513')
    ax.text(line_cols[2], title_y, 'Train R²', fontsize=12, fontweight='bold',
            ha='center', va='center', color='#8B4513')

    # 方法名称标题
    ax.text(method_pos + 4, title_y, 'Model & Feature Selection Method', fontsize=12, fontweight='bold',
            ha='center', va='center', color='#8B4513')

    # 右侧Score标题
    ax.text(heatmap_pos + 0.4, title_y, 'Test R²', fontsize=12, fontweight='bold',
            ha='center', va='center', color='#8B4513')
    
    # 计算数值范围
    all_values = []
    for col_name in ['Col1', 'Col2', 'Col3', 'Final']:
        all_values.extend(data_cols[col_name])
    min_val, max_val = min(all_values), max(all_values)

    # 绘制数据行
    for i, (idx, row) in enumerate(df_sorted.iterrows()):
        y_pos = len(df_sorted) - i + 1

        # 排名编号
        rank = i + 1
        if rank == 1:
            # 第1名：红色圆圈背景
            ax.text(rank_pos, y_pos, f"{rank}", fontsize=12, fontweight='bold',
                   ha='center', va='center',
                   bbox=dict(boxstyle="circle,pad=0.15", facecolor='red', edgecolor='red'),
                   color='white')
            # 添加红色星号和"1st"标记
            ax.text(rank_pos + 0.8, y_pos, '★ Best', fontsize=9, color='red',
                   fontweight='bold', ha='left', va='center')
        elif rank <= 5:
            # 前5名：橙色圆圈
            ax.text(rank_pos, y_pos, f"{rank}", fontsize=10, fontweight='bold',
                   ha='center', va='center',
                   bbox=dict(boxstyle="circle,pad=0.1", facecolor='orange', edgecolor='darkorange'),
                   color='white')
        elif rank <= 10:
            # 前10名：黄色圆圈
            ax.text(rank_pos, y_pos, f"{rank}", fontsize=10, fontweight='bold',
                   ha='center', va='center',
                   bbox=dict(boxstyle="circle,pad=0.1", facecolor='gold', edgecolor='orange'))
        else:
            # 其他排名：灰色圆圈
            ax.text(rank_pos, y_pos, f"{rank}", fontsize=10, fontweight='bold',
                   ha='center', va='center',
                   bbox=dict(boxstyle="circle,pad=0.1", facecolor='lightgray', edgecolor='gray'))

        # 绘制3列线条+圆圈数据
        values = [data_cols['Col1'][i], data_cols['Col2'][i], data_cols['Col3'][i]]

        # 线条和圆圈颜色
        line_colors = ['#FFD700', '#40E0D0', '#FFB6C1']  # 金黄色、青色、粉色

        for j, (val, pos, color) in enumerate(zip(values, line_cols, line_colors)):
            # 计算线条长度（根据数值）
            normalized_val = (val - min_val) / (max_val - min_val)
            line_length = 0.3 + normalized_val * 0.4

            # 绘制水平线条
            ax.plot([pos - line_length/2, pos + line_length/2], [y_pos, y_pos],
                   color=color, linewidth=3, alpha=0.7, solid_capstyle='round')

            # 在线条末端绘制圆圈
            ax.scatter(pos + line_length/2, y_pos, s=80, c=color, alpha=0.9,
                      edgecolors='white', linewidth=1.5, zorder=3)

            # 在下方显示数值
            ax.text(pos, y_pos - 0.3, f"{val:.3f}", fontsize=7, ha='center', va='center',
                   fontweight='bold', color='gray')

        # 详细方法名称（左对齐，使用较小字体以适应长名称）
        ax.text(method_pos, y_pos, detailed_method_names[i], fontsize=7, ha='left', va='center',
               wrap=True)

        # 右侧Score热力方块
        final_val = data_cols['Final'][i]
        color_intensity = (final_val - min_val) / (max_val - min_val)

        # 绘制热力方块
        rect = patches.Rectangle((heatmap_pos, y_pos - 0.15), 1.2, 0.3,
                               facecolor=custom_cmap(color_intensity),
                               edgecolor='lightgray', linewidth=0.5, alpha=0.8)
        ax.add_patch(rect)

        # 在方块中显示数值
        text_color = 'darkblue' if color_intensity < 0.6 else 'white'
        ax.text(heatmap_pos + 0.6, y_pos, f"{final_val:.3f}", fontsize=8,
               ha='center', va='center', fontweight='bold', color=text_color)
    
    # 添加整体标题
    ax.text(8, len(df_sorted) + 2.5, 'Model Performance Ranking with Detailed Method Names',
           fontsize=16, fontweight='bold', ha='center')

    # 添加图例说明
    legend_y = len(df_sorted) + 0.5
    ax.text(2.5, legend_y, 'Performance Metrics (CV/Test/Train R²)', fontsize=9, style='italic', ha='center')
    ax.text(heatmap_pos + 0.6, legend_y, 'Final Test R² Score', fontsize=9, style='italic', ha='center')

    # 添加说明
    ax.text(0.1, 0, f'Total: {len(df_sorted)} models with detailed descriptions',
           fontsize=9, style='italic', ha='left')
    
    # 调整布局
    plt.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.05)
    return fig

if __name__ == "__main__":
    # 创建详细名称的可视化
    fig = create_detailed_concordance_visualization()

    # 保存图片
    plt.savefig('Concordance_Style_Exact.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none', pad_inches=0.1)
    
    print("✅ 包含详细模型名称的可视化已完成！")
    print("📊 文件名: Concordance_Style_Exact.png")
    print("🎨 特点: 完整的模型和特征选择方法描述")
    print("📈 改进: 简化名称 → 详细描述性名称")
    
    # 显示一些示例名称转换
    print("\n📝 名称转换示例：")
    print("原名称: Surv.30 & Surv.method")
    print("新名称: Support Vector Regression (RBF Kernel) with SelectKBest (k=30 features)")
    print("\n原名称: BR.PCA50 & BR.method")
    print("新名称: Bayesian Ridge Regression with Principal Component Analysis (50 components)")
    print("\n原名称: ENet.All & ENet.method")
    print("新名称: Elastic Net Regression (α=0.1) with All Features")
    
    plt.show()
