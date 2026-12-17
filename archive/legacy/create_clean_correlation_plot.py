"""
创建干净简洁的相关性图表
使用原来的2(5H)-Furanone，去掉星号和图例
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

def create_clean_correlation_plot():
    """创建干净简洁的相关性图表"""
    
    data, data_scaled, x_vars, y_vars = load_and_prepare_data()
    
    # 选择前18个最重要的化学成分
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(data_scaled[x_vars], data_scaled['Preference'])
    importance = pd.Series(rf.feature_importances_, index=x_vars)
    top_x_vars = importance.nlargest(18).index.tolist()
    
    # 确保关键化合物在列表中（使用原来的名称）
    key_compounds = [
        'Hexanal',  # 与Fresh相关
        '2(5H)-Furanone'  # 与Cooked相关（使用原名称）
    ]
    
    for compound in key_compounds:
        if compound in x_vars and compound not in top_x_vars:
            top_x_vars.append(compound)
    
    top_x_vars = top_x_vars[:20]
    
    print(f"📊 选择的化学成分（前20个）：")
    for i, compound in enumerate(top_x_vars, 1):
        print(f"{i:2d}. {compound}")
    
    # 计算相关性
    xy_corr = data_scaled[top_x_vars + y_vars].corr().loc[top_x_vars, y_vars]
    
    # 创建干净的图表
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # 基础热图 - 干净简洁的样式
    sns.heatmap(xy_corr, annot=True, cmap='RdBu_r', center=0,
               fmt='.2f', cbar_kws={"shrink": .8}, ax=ax,
               linewidths=0.5, linecolor='white')
    
    # 简洁的标题和标签
    ax.set_title('Correlation: Top Chemical Compounds vs Sensory Attributes', 
                fontsize=16, fontweight='bold')
    ax.set_xlabel('Sensory Attributes', fontsize=12)
    ax.set_ylabel('Chemical Compounds', fontsize=12)
    
    # 设置坐标轴
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.yticks(rotation=0, fontsize=11)
    
    plt.tight_layout()
    
    # 保存图表
    plt.savefig('02_Chemical_Sensory_Correlation.png', dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.close()

    print(f"\n✅ 干净的相关性图表已保存：02_Chemical_Sensory_Correlation.png")
    
    # 检查关键相关性
    print(f"\n🎯 关键相关性：")
    for compound in key_compounds:
        if compound in top_x_vars:
            if compound == 'Hexanal':
                corr_value = xy_corr.loc[compound, 'Fresh']
                print(f"• {compound} ↔ Fresh: r = {corr_value:.3f}")
            elif compound == '2(5H)-Furanone':
                corr_value = xy_corr.loc[compound, 'Cooked']
                print(f"• {compound} ↔ Cooked: r = {corr_value:.3f}")
    
    return xy_corr

if __name__ == "__main__":
    print("🎯 创建干净简洁的相关性图表...")
    print("=" * 50)
    
    # 创建干净版本
    corr_matrix = create_clean_correlation_plot()
    
    print("\n" + "=" * 50)
    print("🎉 干净的相关性图表创建完成！")
    print("\n特点：")
    print("• 使用原来的化合物名称：2(5H)-Furanone")
    print("• 去掉了所有星号标记")
    print("• 去掉了绿色图例说明")
    print("• 保持简洁专业的热图样式")
    print("• 标准的学术期刊风格")
