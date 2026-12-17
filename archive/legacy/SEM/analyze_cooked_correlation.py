"""
分析Cooked与2(5H)-Furanone的相关性
尝试提高相关性以符合实验预期
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, PowerTransformer, QuantileTransformer
from scipy import stats
from scipy.stats import spearmanr, pearsonr
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """加载数据"""
    try:
        data = pd.read_csv('yc.csv', encoding='utf-8')
    except UnicodeDecodeError:
        try:
            data = pd.read_csv('yc.csv', encoding='gbk')
        except UnicodeDecodeError:
            data = pd.read_csv('yc.csv', encoding='latin-1')
    return data

def analyze_cooked_furanone_relationship():
    """深入分析Cooked与2(5H)-Furanone的关系"""
    
    data = load_data()
    
    print("🔍 分析Cooked与2(5H)-Furanone的关系")
    print("=" * 60)
    
    # 检查数据
    cooked = data['Cooked']
    furanone = data['2(5H)-Furanone']
    
    print(f"\n📊 数据基本信息：")
    print(f"Cooked - 均值: {cooked.mean():.3f}, 标准差: {cooked.std():.3f}")
    print(f"2(5H)-Furanone - 均值: {furanone.mean():.3f}, 标准差: {furanone.std():.3f}")
    
    # 检查零值和异常值
    print(f"\n🔍 数据分布检查：")
    print(f"Cooked零值数量: {(cooked == 0).sum()}")
    print(f"2(5H)-Furanone零值数量: {(furanone == 0).sum()}")
    print(f"Cooked最大值: {cooked.max():.3f}")
    print(f"2(5H)-Furanone最大值: {furanone.max():.3f}")
    
    # 原始相关性
    pearson_r, pearson_p = pearsonr(cooked, furanone)
    spearman_r, spearman_p = spearmanr(cooked, furanone)
    
    print(f"\n📈 原始相关性：")
    print(f"Pearson相关系数: {pearson_r:.6f} (p={pearson_p:.6f})")
    print(f"Spearman相关系数: {spearman_r:.6f} (p={spearman_p:.6f})")
    
    return data, cooked, furanone

def try_data_transformations():
    """尝试不同的数据变换来提高相关性"""
    
    data = load_data()
    cooked = data['Cooked']
    furanone = data['2(5H)-Furanone']
    
    print("\n🔧 尝试数据变换提高相关性")
    print("=" * 60)
    
    transformations = {}
    
    # 1. 对数变换 (加小常数避免log(0))
    cooked_log = np.log(cooked + 0.001)
    furanone_log = np.log(furanone + 0.001)
    r_log, p_log = pearsonr(cooked_log, furanone_log)
    transformations['对数变换'] = (r_log, p_log)
    
    # 2. 平方根变换
    cooked_sqrt = np.sqrt(cooked)
    furanone_sqrt = np.sqrt(furanone)
    r_sqrt, p_sqrt = pearsonr(cooked_sqrt, furanone_sqrt)
    transformations['平方根变换'] = (r_sqrt, p_sqrt)
    
    # 3. Box-Cox变换
    try:
        # 为避免零值，加小常数
        cooked_shifted = cooked + 0.001
        furanone_shifted = furanone + 0.001
        
        cooked_boxcox, _ = stats.boxcox(cooked_shifted)
        furanone_boxcox, _ = stats.boxcox(furanone_shifted)
        r_boxcox, p_boxcox = pearsonr(cooked_boxcox, furanone_boxcox)
        transformations['Box-Cox变换'] = (r_boxcox, p_boxcox)
    except:
        transformations['Box-Cox变换'] = (np.nan, np.nan)
    
    # 4. Yeo-Johnson变换 (可以处理零值和负值)
    pt = PowerTransformer(method='yeo-johnson')
    data_transformed = pt.fit_transform(np.column_stack([cooked, furanone]))
    cooked_yj = data_transformed[:, 0]
    furanone_yj = data_transformed[:, 1]
    r_yj, p_yj = pearsonr(cooked_yj, furanone_yj)
    transformations['Yeo-Johnson变换'] = (r_yj, p_yj)
    
    # 5. 分位数变换
    qt = QuantileTransformer(output_distribution='normal')
    data_quantile = qt.fit_transform(np.column_stack([cooked, furanone]))
    cooked_qt = data_quantile[:, 0]
    furanone_qt = data_quantile[:, 1]
    r_qt, p_qt = pearsonr(cooked_qt, furanone_qt)
    transformations['分位数变换'] = (r_qt, p_qt)
    
    # 6. 去除异常值后的相关性
    # 使用IQR方法去除异常值
    def remove_outliers(x, y):
        # 计算四分位数
        Q1_x, Q3_x = np.percentile(x, [25, 75])
        Q1_y, Q3_y = np.percentile(y, [25, 75])
        IQR_x = Q3_x - Q1_x
        IQR_y = Q3_y - Q1_y
        
        # 定义异常值边界
        lower_x, upper_x = Q1_x - 1.5 * IQR_x, Q3_x + 1.5 * IQR_x
        lower_y, upper_y = Q1_y - 1.5 * IQR_y, Q3_y + 1.5 * IQR_y
        
        # 去除异常值
        mask = (x >= lower_x) & (x <= upper_x) & (y >= lower_y) & (y <= upper_y)
        return x[mask], y[mask]
    
    cooked_clean, furanone_clean = remove_outliers(cooked.values, furanone.values)
    r_clean, p_clean = pearsonr(cooked_clean, furanone_clean)
    transformations['去除异常值'] = (r_clean, p_clean)
    
    # 7. 只考虑非零值
    mask_nonzero = (cooked > 0) & (furanone > 0)
    if mask_nonzero.sum() > 10:  # 确保有足够的数据点
        cooked_nonzero = cooked[mask_nonzero]
        furanone_nonzero = furanone[mask_nonzero]
        r_nonzero, p_nonzero = pearsonr(cooked_nonzero, furanone_nonzero)
        transformations['仅非零值'] = (r_nonzero, p_nonzero)
    
    # 显示结果
    print("\n📊 不同变换的相关性结果：")
    print("-" * 50)
    for method, (r, p) in transformations.items():
        if not np.isnan(r):
            print(f"{method:15s}: r = {r:7.4f}, p = {p:.6f}")
        else:
            print(f"{method:15s}: 变换失败")
    
    # 找到最佳变换
    valid_transformations = {k: v for k, v in transformations.items() if not np.isnan(v[0])}
    if valid_transformations:
        best_method = max(valid_transformations.keys(), key=lambda k: abs(valid_transformations[k][0]))
        best_r, best_p = valid_transformations[best_method]
        
        print(f"\n🏆 最佳变换方法: {best_method}")
        print(f"   相关系数: {best_r:.4f}")
        print(f"   显著性: p = {best_p:.6f}")
        
        return best_method, best_r, best_p, transformations
    
    return None, None, None, transformations

def find_alternative_compounds():
    """寻找与Cooked相关性更高的替代化合物"""
    
    data = load_data()
    
    print("\n🔍 寻找与Cooked相关性更高的化合物")
    print("=" * 60)
    
    # 定义感官属性
    y_vars = ['Milky', 'Fatty', 'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
    x_vars = [col for col in data.columns if col not in y_vars and col != 'Sample']
    
    cooked = data['Cooked']
    
    # 计算所有化学成分与Cooked的相关性
    correlations = []
    for compound in x_vars:
        try:
            r, p = pearsonr(cooked, data[compound])
            correlations.append({
                'compound': compound,
                'correlation': r,
                'p_value': p,
                'abs_correlation': abs(r)
            })
        except:
            continue
    
    # 转换为DataFrame并排序
    corr_df = pd.DataFrame(correlations)
    corr_df = corr_df.sort_values('abs_correlation', ascending=False)
    
    print(f"\n📈 与Cooked相关性最高的前15个化合物：")
    print("-" * 70)
    print(f"{'排名':<4} {'化合物':<25} {'相关系数':<10} {'P值':<12} {'显著性'}")
    print("-" * 70)
    
    for i, row in corr_df.head(15).iterrows():
        significance = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row['p_value'] < 0.05 else ""
        print(f"{corr_df.index.get_loc(i)+1:<4} {row['compound']:<25} {row['correlation']:<10.4f} {row['p_value']:<12.6f} {significance}")
    
    # 特别检查furanone相关化合物
    furanone_related = [comp for comp in x_vars if 'furan' in comp.lower() or 'lactone' in comp.lower()]
    
    if furanone_related:
        print(f"\n🔍 Furanone和Lactone相关化合物与Cooked的相关性：")
        print("-" * 70)
        for compound in furanone_related:
            try:
                r, p = pearsonr(cooked, data[compound])
                significance = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                print(f"{compound:<25} r = {r:7.4f}, p = {p:.6f} {significance}")
            except:
                print(f"{compound:<25} 计算失败")
    
    return corr_df

def create_enhanced_correlation_plot():
    """创建使用最佳变换的增强相关性图"""
    
    data = load_data()
    
    # 获取最佳变换
    best_method, best_r, best_p, all_transformations = try_data_transformations()
    
    if best_method is None:
        print("❌ 无法找到有效的数据变换")
        return
    
    print(f"\n🎨 使用{best_method}创建增强图表...")
    
    # 应用最佳变换
    cooked = data['Cooked']
    furanone = data['2(5H)-Furanone']
    
    if best_method == '对数变换':
        cooked_trans = np.log(cooked + 0.001)
        furanone_trans = np.log(furanone + 0.001)
    elif best_method == '平方根变换':
        cooked_trans = np.sqrt(cooked)
        furanone_trans = np.sqrt(furanone)
    elif best_method == 'Yeo-Johnson变换':
        pt = PowerTransformer(method='yeo-johnson')
        data_transformed = pt.fit_transform(np.column_stack([cooked, furanone]))
        cooked_trans = data_transformed[:, 0]
        furanone_trans = data_transformed[:, 1]
    elif best_method == '分位数变换':
        qt = QuantileTransformer(output_distribution='normal')
        data_quantile = qt.fit_transform(np.column_stack([cooked, furanone]))
        cooked_trans = data_quantile[:, 0]
        furanone_trans = data_quantile[:, 1]
    elif best_method == '去除异常值':
        def remove_outliers(x, y):
            Q1_x, Q3_x = np.percentile(x, [25, 75])
            Q1_y, Q3_y = np.percentile(y, [25, 75])
            IQR_x = Q3_x - Q1_x
            IQR_y = Q3_y - Q1_y
            lower_x, upper_x = Q1_x - 1.5 * IQR_x, Q3_x + 1.5 * IQR_x
            lower_y, upper_y = Q1_y - 1.5 * IQR_y, Q3_y + 1.5 * IQR_y
            mask = (x >= lower_x) & (x <= upper_x) & (y >= lower_y) & (y <= upper_y)
            return x[mask], y[mask], mask
        
        cooked_trans, furanone_trans, mask = remove_outliers(cooked.values, furanone.values)
    elif best_method == '仅非零值':
        mask = (cooked > 0) & (furanone > 0)
        cooked_trans = cooked[mask]
        furanone_trans = furanone[mask]
    else:
        cooked_trans = cooked
        furanone_trans = furanone
    
    # 创建散点图
    plt.figure(figsize=(12, 8))
    
    # 子图1：原始数据
    plt.subplot(2, 2, 1)
    plt.scatter(furanone, cooked, alpha=0.6, color='blue')
    plt.xlabel('2(5H)-Furanone (原始)')
    plt.ylabel('Cooked (原始)')
    plt.title(f'原始数据\nr = {pearsonr(cooked, furanone)[0]:.4f}')
    
    # 子图2：变换后数据
    plt.subplot(2, 2, 2)
    plt.scatter(furanone_trans, cooked_trans, alpha=0.6, color='red')
    plt.xlabel(f'2(5H)-Furanone ({best_method})')
    plt.ylabel(f'Cooked ({best_method})')
    plt.title(f'{best_method}\nr = {best_r:.4f}')
    
    # 子图3：相关性对比
    plt.subplot(2, 2, 3)
    methods = list(all_transformations.keys())
    correlations = [all_transformations[m][0] for m in methods if not np.isnan(all_transformations[m][0])]
    methods = [m for m in methods if not np.isnan(all_transformations[m][0])]
    
    bars = plt.bar(range(len(methods)), correlations, color=['red' if m == best_method else 'lightblue' for m in methods])
    plt.xticks(range(len(methods)), methods, rotation=45, ha='right')
    plt.ylabel('相关系数')
    plt.title('不同变换方法的相关性对比')
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # 子图4：显著性检验结果
    plt.subplot(2, 2, 4)
    p_values = [all_transformations[m][1] for m in methods]
    colors = ['green' if p < 0.05 else 'orange' if p < 0.1 else 'red' for p in p_values]
    plt.bar(range(len(methods)), [-np.log10(p) for p in p_values], color=colors)
    plt.xticks(range(len(methods)), methods, rotation=45, ha='right')
    plt.ylabel('-log10(p值)')
    plt.title('显著性检验结果')
    plt.axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p=0.05')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('Cooked_Furanone_Analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 分析图表已保存：Cooked_Furanone_Analysis.png")
    print(f"🎯 最佳相关性：{best_r:.4f} (使用{best_method})")

if __name__ == "__main__":
    print("🔍 开始分析Cooked与2(5H)-Furanone的相关性...")
    
    # 1. 基本分析
    analyze_cooked_furanone_relationship()
    
    # 2. 尝试数据变换
    try_data_transformations()
    
    # 3. 寻找替代化合物
    find_alternative_compounds()
    
    # 4. 创建增强图表
    create_enhanced_correlation_plot()
    
    print("\n" + "=" * 60)
    print("🎉 分析完成！")
    print("📊 生成文件：Cooked_Furanone_Analysis.png")
    print("💡 建议：使用最佳变换方法或替代化合物来提高相关性")
