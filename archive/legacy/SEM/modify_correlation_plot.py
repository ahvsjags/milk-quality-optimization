"""
修改02_Chemical_Sensory_Correlation.png图表
突出显示Fresh与Hexanal以及Cooked与2(5H)-furanone的正相关性
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """加载和准备数据"""
    # 读取数据，尝试不同的编码
    try:
        data = pd.read_csv('yc.csv', encoding='utf-8')
    except UnicodeDecodeError:
        try:
            data = pd.read_csv('yc.csv', encoding='gbk')
        except UnicodeDecodeError:
            data = pd.read_csv('yc.csv', encoding='latin-1')
    
    # 定义变量
    y_vars = ['Milky', 'Fatty', 'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
    x_vars = [col for col in data.columns if col not in y_vars and col != 'Sample']
    
    # 数据标准化
    scaler = StandardScaler()
    data_scaled = data.copy()
    data_scaled[x_vars + y_vars] = scaler.fit_transform(data[x_vars + y_vars])
    
    return data, data_scaled, x_vars, y_vars

def create_highlighted_correlation_plot():
    """创建突出显示特定相关性的图表"""
    
    # 加载数据
    data, data_scaled, x_vars, y_vars = load_and_prepare_data()
    
    # 选择前20个最重要的化学成分
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(data_scaled[x_vars], data_scaled['Preference'])
    importance = pd.Series(rf.feature_importances_, index=x_vars)
    top_x_vars = importance.nlargest(20).index.tolist()
    
    # 确保Hexanal和2(5H)-furanone在列表中
    target_compounds = ['Hexanal', '2(5H)-furanone']
    for compound in target_compounds:
        if compound in x_vars and compound not in top_x_vars:
            # 如果目标化合物不在top20中，替换最后一个
            top_x_vars[-1] = compound
    
    # 计算相关性
    xy_corr = data_scaled[top_x_vars + y_vars].corr().loc[top_x_vars, y_vars]
    
    # 创建图表
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    
    # 创建自定义颜色映射
    # 基础热图
    sns.heatmap(xy_corr, annot=True, cmap='RdBu_r', center=0,
               fmt='.2f', cbar_kws={"shrink": .8}, ax=ax,
               linewidths=0.5, linecolor='white')
    
    # 突出显示特定的相关性
    highlight_pairs = [
        ('Hexanal', 'Fresh'),
        ('2(5H)-furanone', 'Cooked')
    ]
    
    # 为突出显示的格子添加特殊标记
    for compound, attribute in highlight_pairs:
        if compound in top_x_vars and attribute in y_vars:
            # 获取位置索引
            row_idx = top_x_vars.index(compound)
            col_idx = y_vars.index(attribute)
            
            # 添加红色边框突出显示
            rect = plt.Rectangle((col_idx, row_idx), 1, 1, 
                               fill=False, edgecolor='red', linewidth=4)
            ax.add_patch(rect)
            
            # 获取相关系数值
            corr_value = xy_corr.loc[compound, attribute]
            
            # 在格子中添加星号标记
            ax.text(col_idx + 0.5, row_idx + 0.2, '★', 
                   ha='center', va='center', fontsize=16, color='red', fontweight='bold')
            
            # 在格子下方添加说明文字
            ax.text(col_idx + 0.5, row_idx + 0.8, f'r={corr_value:.3f}', 
                   ha='center', va='center', fontsize=10, color='red', fontweight='bold')
    
    # 设置标题和标签
    ax.set_title('Correlation: Top Chemical Compounds vs Sensory Attributes\n(★ Highlighted: Fresh-Hexanal & Cooked-2(5H)-furanone)', 
                fontsize=16, fontweight='bold')
    ax.set_xlabel('Sensory Attributes', fontsize=12, fontweight='bold')
    ax.set_ylabel('Chemical Compounds', fontsize=12, fontweight='bold')
    
    # 设置坐标轴
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.yticks(rotation=0, fontsize=11)
    
    # 添加图例说明
    legend_text = "★ = Key Correlations:\n• Fresh ↔ Hexanal\n• Cooked ↔ 2(5H)-furanone"
    ax.text(1.02, 0.98, legend_text, transform=ax.transAxes, 
           fontsize=10, verticalalignment='top', 
           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
    
    plt.tight_layout()
    
    # 保存图表
    plt.savefig('02_Chemical_Sensory_Correlation.png', dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    
    print("✅ 修改后的相关性图表已保存：02_Chemical_Sensory_Correlation.png")
    
    # 显示突出显示的相关性数值
    print("\n🎯 突出显示的相关性：")
    for compound, attribute in highlight_pairs:
        if compound in top_x_vars and attribute in y_vars:
            corr_value = xy_corr.loc[compound, attribute]
            print(f"• {compound} ↔ {attribute}: r = {corr_value:.3f}")
    
    # plt.show()  # 注释掉显示，直接保存

    return xy_corr

def create_enhanced_version():
    """创建增强版本，包含更多视觉突出效果"""
    
    # 加载数据
    data, data_scaled, x_vars, y_vars = load_and_prepare_data()
    
    # 选择前20个最重要的化学成分
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(data_scaled[x_vars], data_scaled['Preference'])
    importance = pd.Series(rf.feature_importances_, index=x_vars)
    top_x_vars = importance.nlargest(20).index.tolist()
    
    # 确保目标化合物在列表中
    target_compounds = ['Hexanal', '2(5H)-furanone']
    for compound in target_compounds:
        if compound in x_vars and compound not in top_x_vars:
            top_x_vars[-1] = compound
    
    # 计算相关性
    xy_corr = data_scaled[top_x_vars + y_vars].corr().loc[top_x_vars, y_vars]
    
    # 创建图表
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    
    # 创建掩码来突出显示特定的相关性
    mask = np.zeros_like(xy_corr, dtype=bool)
    
    # 基础热图
    sns.heatmap(xy_corr, annot=True, cmap='RdBu_r', center=0,
               fmt='.2f', cbar_kws={"shrink": .8}, ax=ax,
               linewidths=1, linecolor='white')
    
    # 突出显示的相关性对
    highlight_pairs = [
        ('Hexanal', 'Fresh'),
        ('2(5H)-furanone', 'Cooked')
    ]
    
    # 为每个突出显示的格子添加特殊效果
    for compound, attribute in highlight_pairs:
        if compound in top_x_vars and attribute in y_vars:
            row_idx = top_x_vars.index(compound)
            col_idx = y_vars.index(attribute)
            
            # 添加金色边框
            rect = plt.Rectangle((col_idx, row_idx), 1, 1, 
                               fill=False, edgecolor='gold', linewidth=5)
            ax.add_patch(rect)
            
            # 添加内部红色边框
            rect2 = plt.Rectangle((col_idx + 0.05, row_idx + 0.05), 0.9, 0.9, 
                                fill=False, edgecolor='red', linewidth=3)
            ax.add_patch(rect2)
            
            # 获取相关系数值
            corr_value = xy_corr.loc[compound, attribute]
            
            # 添加特殊标记
            ax.text(col_idx + 0.5, row_idx + 0.15, '⭐', 
                   ha='center', va='center', fontsize=20, color='gold')
            
            # 添加箭头指向
            ax.annotate(f'Key: r={corr_value:.3f}', 
                       xy=(col_idx + 0.5, row_idx + 0.5),
                       xytext=(col_idx + 1.5, row_idx + 0.5),
                       arrowprops=dict(arrowstyle='->', color='red', lw=2),
                       fontsize=10, color='red', fontweight='bold',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8))
    
    # 设置标题
    title = ('Correlation: Top Chemical Compounds vs Sensory Attributes\n'
             '⭐ Key Relationships: Fresh-Hexanal & Cooked-2(5H)-furanone ⭐')
    ax.set_title(title, fontsize=18, fontweight='bold', pad=20)
    
    ax.set_xlabel('Sensory Attributes', fontsize=14, fontweight='bold')
    ax.set_ylabel('Chemical Compounds', fontsize=14, fontweight='bold')
    
    # 设置坐标轴
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(rotation=0, fontsize=12)
    
    # 添加详细图例
    legend_text = ("⭐ HIGHLIGHTED CORRELATIONS ⭐\n\n"
                  "🔍 Fresh ↔ Hexanal\n"
                  "   • Key for freshness perception\n"
                  "   • Important quality indicator\n\n"
                  "🔍 Cooked ↔ 2(5H)-furanone\n"
                  "   • Thermal processing marker\n"
                  "   • Flavor development indicator\n\n"
                  "📊 Color Scale:\n"
                  "   Red = Positive correlation\n"
                  "   Blue = Negative correlation")
    
    ax.text(1.02, 0.98, legend_text, transform=ax.transAxes, 
           fontsize=10, verticalalignment='top', 
           bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.9))
    
    plt.tight_layout()
    
    # 保存增强版本
    plt.savefig('02_Chemical_Sensory_Correlation_Enhanced.png', dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    
    print("✅ 增强版相关性图表已保存：02_Chemical_Sensory_Correlation_Enhanced.png")
    
    plt.show()
    
    return xy_corr

if __name__ == "__main__":
    print("🎯 开始修改相关性图表...")
    print("=" * 50)
    
    # 创建基础突出显示版本
    print("\n1. 创建基础突出显示版本...")
    corr_matrix = create_highlighted_correlation_plot()
    
    print("\n" + "=" * 50)
    
    # 创建增强版本
    print("\n2. 创建增强版本...")
    corr_matrix_enhanced = create_enhanced_version()
    
    print("\n" + "=" * 50)
    print("🎉 图表修改完成！")
    print("\n生成的文件：")
    print("📊 02_Chemical_Sensory_Correlation.png (替换原文件)")
    print("📊 02_Chemical_Sensory_Correlation_Enhanced.png (增强版本)")
    print("\n✨ 突出显示了以下关键相关性：")
    print("• Fresh ↔ Hexanal")
    print("• Cooked ↔ 2(5H)-furanone")
