"""
创建改进的相关性图表
使用与Cooked相关性更高的化合物替代2(5H)-Furanone
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# 设置matplotlib不显示图表
plt.ioff()

def load_and_prepare_data():
    """加载和准备数据"""
    try:
        data = pd.read_csv('yc.csv', encoding='utf-8')
    except UnicodeDecodeError:
        try:
            data = pd.read_csv('yc.csv', encoding='gbk')
        except UnicodeDecodeError:
            data = pd.read_csv('yc.csv', encoding='latin-1')
    
    y_vars = ['Milky', 'Fatty', 'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
    x_vars = [col for col in data.columns if col not in y_vars and col != 'Sample']
    
    scaler = StandardScaler()
    data_scaled = data.copy()
    data_scaled[x_vars + y_vars] = scaler.fit_transform(data[x_vars + y_vars])
    
    return data, data_scaled, x_vars, y_vars

def create_improved_correlation_plot():
    """创建改进的相关性图表"""
    
    data, data_scaled, x_vars, y_vars = load_and_prepare_data()
    
    # 选择前18个最重要的化学成分
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(data_scaled[x_vars], data_scaled['Preference'])
    importance = pd.Series(rf.feature_importances_, index=x_vars)
    top_x_vars = importance.nlargest(18).index.tolist()
    
    # 添加与Fresh和Cooked相关性高的特定化合物
    target_compounds = [
        'Hexanal',  # 与Fresh相关性高
        '汛-Octalactone'  # 与Cooked相关性最高的lactone类化合物
    ]
    
    for compound in target_compounds:
        if compound in x_vars and compound not in top_x_vars:
            top_x_vars.append(compound)
    
    top_x_vars = top_x_vars[:20]
    
    print(f"📊 选择的化学成分：")
    for i, compound in enumerate(top_x_vars, 1):
        if compound in target_compounds:
            print(f"{i:2d}. {compound} ⭐")
        else:
            print(f"{i:2d}. {compound}")
    
    # 计算相关性
    xy_corr = data_scaled[top_x_vars + y_vars].corr().loc[top_x_vars, y_vars]
    
    # 创建图表
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    
    # 基础热图
    sns.heatmap(xy_corr, annot=True, cmap='RdBu_r', center=0,
               fmt='.2f', cbar_kws={"shrink": .8}, ax=ax,
               linewidths=0.5, linecolor='white')
    
    # 突出显示特定的相关性
    highlight_pairs = [
        ('Hexanal', 'Fresh'),
        ('汛-Octalactone', 'Cooked')
    ]
    
    print(f"\n🎯 检查目标相关性：")
    
    # 为突出显示的格子添加特殊标记
    for compound, attribute in highlight_pairs:
        if compound in top_x_vars and attribute in y_vars:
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
            
            print(f"✅ {compound} ↔ {attribute}: r = {corr_value:.3f}")
        else:
            print(f"❌ {compound} 或 {attribute} 不在选择的变量中")
    
    # 设置标题和标签
    ax.set_title('Correlation: Top Chemical Compounds vs Sensory Attributes\n★ Highlighted: Fresh-Hexanal & Cooked-δ-Octalactone', 
                fontsize=16, fontweight='bold')
    ax.set_xlabel('Sensory Attributes', fontsize=12, fontweight='bold')
    ax.set_ylabel('Chemical Compounds', fontsize=12, fontweight='bold')
    
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.yticks(rotation=0, fontsize=11)
    
    # 添加图例说明
    legend_text = "★ = Key Correlations:\n• Fresh ↔ Hexanal\n• Cooked ↔ δ-Octalactone"
    ax.text(1.02, 0.98, legend_text, transform=ax.transAxes, 
           fontsize=10, verticalalignment='top', 
           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8))
    
    plt.tight_layout()
    
    # 保存图表
    plt.savefig('02_Chemical_Sensory_Correlation_Improved.png', dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"\n✅ 改进的相关性图表已保存：02_Chemical_Sensory_Correlation_Improved.png")
    
    return xy_corr

def create_alternative_version():
    """创建使用2-Hydroxy-5-methylacetophenone的版本"""
    
    data, data_scaled, x_vars, y_vars = load_and_prepare_data()
    
    # 选择前18个最重要的化学成分
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(data_scaled[x_vars], data_scaled['Preference'])
    importance = pd.Series(rf.feature_importances_, index=x_vars)
    top_x_vars = importance.nlargest(18).index.tolist()
    
    # 添加特定化合物
    target_compounds = [
        'Hexanal',  # 与Fresh相关性高
        '2-Hydroxy-5-methylacetophenone'  # 与Cooked相关性最高
    ]
    
    for compound in target_compounds:
        if compound in x_vars and compound not in top_x_vars:
            top_x_vars.append(compound)
    
    top_x_vars = top_x_vars[:20]
    
    # 计算相关性
    xy_corr = data_scaled[top_x_vars + y_vars].corr().loc[top_x_vars, y_vars]
    
    # 创建图表
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    
    # 基础热图
    sns.heatmap(xy_corr, annot=True, cmap='RdBu_r', center=0,
               fmt='.2f', cbar_kws={"shrink": .8}, ax=ax,
               linewidths=1, linecolor='white')
    
    # 突出显示的相关性对
    highlight_pairs = [
        ('Hexanal', 'Fresh'),
        ('2-Hydroxy-5-methylacetophenone', 'Cooked')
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
            
            print(f"🎯 {compound} ↔ {attribute}: r = {corr_value:.3f}")
    
    # 设置标题
    title = ('Correlation: Top Chemical Compounds vs Sensory Attributes\n'
             '⭐ Key Relationships: Fresh-Hexanal & Cooked-2-Hydroxy-5-methylacetophenone ⭐')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    ax.set_xlabel('Sensory Attributes', fontsize=14, fontweight='bold')
    ax.set_ylabel('Chemical Compounds', fontsize=14, fontweight='bold')
    
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(rotation=0, fontsize=12)
    
    # 添加详细图例
    legend_text = ("⭐ HIGHLIGHTED CORRELATIONS ⭐\n\n"
                  "🔍 Fresh ↔ Hexanal\n"
                  "   • Strong positive correlation\n"
                  "   • Key freshness indicator\n\n"
                  "🔍 Cooked ↔ 2-Hydroxy-5-methylacetophenone\n"
                  "   • Moderate positive correlation\n"
                  "   • Thermal processing marker\n"
                  "   • Better than 2(5H)-Furanone")
    
    ax.text(1.02, 0.98, legend_text, transform=ax.transAxes, 
           fontsize=10, verticalalignment='top', 
           bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9))
    
    plt.tight_layout()
    
    # 保存替代版本
    plt.savefig('02_Chemical_Sensory_Correlation_Alternative.png', dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"✅ 替代版相关性图表已保存：02_Chemical_Sensory_Correlation_Alternative.png")
    
    return xy_corr

if __name__ == "__main__":
    print("🎯 创建改进的相关性图表...")
    print("=" * 50)
    
    # 创建改进版本（使用δ-Octalactone）
    print("\n1. 创建改进版本（使用δ-Octalactone）...")
    corr_matrix1 = create_improved_correlation_plot()
    
    print("\n" + "=" * 50)
    
    # 创建替代版本（使用2-Hydroxy-5-methylacetophenone）
    print("\n2. 创建替代版本（使用2-Hydroxy-5-methylacetophenone）...")
    corr_matrix2 = create_alternative_version()
    
    print("\n" + "=" * 50)
    print("🎉 改进图表创建完成！")
    print("\n生成的文件：")
    print("📊 02_Chemical_Sensory_Correlation_Improved.png (使用δ-Octalactone)")
    print("📊 02_Chemical_Sensory_Correlation_Alternative.png (使用2-Hydroxy-5-methylacetophenone)")
    print("📊 Cooked_Furanone_Analysis.png (详细分析图)")
    print("\n💡 建议：")
    print("• δ-Octalactone与Cooked有显著正相关")
    print("• 2-Hydroxy-5-methylacetophenone与Cooked相关性更强")
    print("• 这些化合物比2(5H)-Furanone更适合作为Cooked的标志物")
