import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和图形参数
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

def load_and_prepare_data(file_path):
    """加载并准备数据"""
    # 尝试不同的编码读取CSV文件
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1', 'cp1252']
    df = None

    for encoding in encodings:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            print(f"成功使用 {encoding} 编码读取文件")
            break
        except UnicodeDecodeError:
            continue

    if df is None:
        raise ValueError("无法读取CSV文件，请检查文件编码")
    
    # 获取特征列（X变量）和目标列（Y变量）
    # 根据您的描述，最后10列是目标变量
    feature_cols = df.columns[:-10]  # 前面的化学成分列
    target_cols = df.columns[-10:]   # 最后10列：Protein, Fat, Carbohydrate, Milky, Fatty, Cooked, Oxidized, Sweet, Fresh, Preference

    print(f"数据形状: {df.shape}")
    print(f"特征变量数量: {len(feature_cols)}")
    print(f"目标变量: {list(target_cols)}")
    print(f"数据预览:")
    print(df[target_cols].head())
    print(f"数据统计:")
    print(df[target_cols].describe())

    return df, feature_cols, target_cols

def calculate_spearman_correlation(df, feature_cols, target_cols):
    """计算Spearman相关系数"""
    # 创建相关性矩阵
    correlation_results = {}
    p_values = {}

    print("开始计算相关性...")

    for i, target in enumerate(target_cols):
        print(f"处理目标变量 {i+1}/{len(target_cols)}: {target}")
        correlations = []
        p_vals = []

        for j, feature in enumerate(feature_cols):
            try:
                # 检查数据是否有效
                feature_data = df[feature].dropna()
                target_data = df[target].dropna()

                if len(feature_data) < 3 or len(target_data) < 3:
                    correlations.append(np.nan)
                    p_vals.append(np.nan)
                    continue

                # 确保两个序列长度一致
                common_idx = df[[feature, target]].dropna().index
                if len(common_idx) < 3:
                    correlations.append(np.nan)
                    p_vals.append(np.nan)
                    continue

                # 计算Spearman相关系数
                corr, p_val = spearmanr(df.loc[common_idx, feature], df.loc[common_idx, target])
                correlations.append(corr)
                p_vals.append(p_val)

            except Exception as e:
                print(f"计算 {feature} vs {target} 时出错: {e}")
                correlations.append(np.nan)
                p_vals.append(np.nan)

        correlation_results[target] = correlations
        p_values[target] = p_vals

    # 转换为DataFrame
    corr_df = pd.DataFrame(correlation_results, index=feature_cols)
    p_val_df = pd.DataFrame(p_values, index=feature_cols)

    print(f"相关性计算完成。矩阵形状: {corr_df.shape}")
    print(f"非空值数量: {corr_df.notna().sum().sum()}")

    return corr_df, p_val_df

def plot_correlation_heatmap(corr_df, title="Spearman相关性热力图", figsize=(14, 8), show_all=False):
    """绘制相关性热力图"""

    if not show_all:
        # 只显示绝对相关系数大于0.1的特征
        max_abs_corr = corr_df.abs().max(axis=1)
        significant_features = max_abs_corr[max_abs_corr > 0.1].index
        if len(significant_features) == 0:
            # 如果没有超过0.1的，显示前20个最高的
            significant_features = max_abs_corr.nlargest(20).index
        corr_df_filtered = corr_df.loc[significant_features]
        print(f"显示的特征数量: {len(significant_features)}")
    else:
        corr_df_filtered = corr_df

    plt.figure(figsize=figsize)

    # 创建热力图
    sns.heatmap(corr_df_filtered,
                annot=True,
                cmap='RdBu_r',
                center=0,
                fmt='.2f',
                cbar_kws={'label': 'Spearman相关系数'},
                square=False,
                linewidths=0.5)

    plt.title(title, fontsize=16, pad=20)
    plt.xlabel('目标变量', fontsize=12)
    plt.ylabel('化学成分特征', fontsize=10)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    return plt.gcf()

def plot_top_correlations(corr_df, target_var, top_n=20):
    """绘制与特定目标变量相关性最高的特征"""
    # 获取绝对相关系数最高的特征
    abs_corr = np.abs(corr_df[target_var])
    top_features = abs_corr.nlargest(top_n)
    
    plt.figure(figsize=(10, 8))
    
    # 获取对应的相关系数（保持正负号）
    top_corr_values = corr_df.loc[top_features.index, target_var]
    
    # 创建颜色映射
    colors = ['red' if x < 0 else 'blue' for x in top_corr_values]
    
    # 绘制水平条形图
    bars = plt.barh(range(len(top_corr_values)), top_corr_values, color=colors, alpha=0.7)
    
    plt.yticks(range(len(top_corr_values)), top_features.index, fontsize=8)
    plt.xlabel('Spearman相关系数', fontsize=12)
    plt.title(f'与 {target_var} 相关性最高的 {top_n} 个化学成分', fontsize=14)
    plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    
    # 添加数值标签
    for i, (bar, val) in enumerate(zip(bars, top_corr_values)):
        plt.text(val + 0.01 if val > 0 else val - 0.01, i, f'{val:.3f}', 
                va='center', ha='left' if val > 0 else 'right', fontsize=8)
    
    plt.tight_layout()
    return plt.gcf()

def generate_summary_report(corr_df, p_val_df, significance_level=0.05):
    """生成相关性分析摘要报告"""
    print("="*60)
    print("Spearman相关性分析摘要报告")
    print("="*60)
    
    for target in corr_df.columns:
        print(f"\n目标变量: {target}")
        print("-" * 40)
        
        # 获取显著相关的特征
        significant_mask = p_val_df[target] < significance_level
        significant_corr = corr_df.loc[significant_mask, target]
        
        if len(significant_corr) > 0:
            # 按绝对相关系数排序
            significant_corr_sorted = significant_corr.reindex(
                significant_corr.abs().sort_values(ascending=False).index
            )
            
            print(f"显著相关的化学成分数量: {len(significant_corr_sorted)}")
            print(f"最强正相关 (前5个):")
            positive_corr = significant_corr_sorted[significant_corr_sorted > 0].head(5)
            for feature, corr in positive_corr.items():
                p_val = p_val_df.loc[feature, target]
                print(f"  {feature}: r={corr:.3f}, p={p_val:.3e}")
            
            print(f"最强负相关 (前5个):")
            negative_corr = significant_corr_sorted[significant_corr_sorted < 0].head(5)
            for feature, corr in negative_corr.items():
                p_val = p_val_df.loc[feature, target]
                print(f"  {feature}: r={corr:.3f}, p={p_val:.3e}")
        else:
            print("没有发现显著相关的化学成分")

def main():
    """主函数"""
    # 加载数据
    print("正在加载数据...")
    df, feature_cols, target_cols = load_and_prepare_data('yc.csv')
    
    # 计算Spearman相关系数
    print("正在计算Spearman相关系数...")
    corr_df, p_val_df = calculate_spearman_correlation(df, feature_cols, target_cols)
    
    # 保存相关性矩阵
    corr_df.to_csv('spearman_correlation_matrix.csv')
    p_val_df.to_csv('spearman_pvalues_matrix.csv')
    print("相关性矩阵已保存到 spearman_correlation_matrix.csv")
    print("P值矩阵已保存到 spearman_pvalues_matrix.csv")
    
    # 绘制整体热力图
    print("正在生成热力图...")
    fig1 = plot_correlation_heatmap(corr_df)
    plt.savefig('spearman_heatmap_full.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 为每个目标变量绘制top相关性图
    print("正在生成各目标变量的top相关性图...")
    for target in target_cols:
        fig = plot_top_correlations(corr_df, target, top_n=15)
        plt.savefig(f'top_correlations_{target}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # 生成摘要报告
    generate_summary_report(corr_df, p_val_df)
    
    # 创建一个简化的热力图（只显示显著相关的）
    print("\n正在生成显著相关性热力图...")
    significance_mask = p_val_df < 0.05
    significant_corr = corr_df.copy()
    significant_corr[~significance_mask] = 0  # 将不显著的相关系数设为0
    
    fig2 = plot_correlation_heatmap(significant_corr, 
                                   title="显著Spearman相关性热力图 (p<0.05)")
    plt.savefig('spearman_heatmap_significant.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n分析完成！生成的文件:")
    print("- spearman_correlation_matrix.csv: 完整相关性矩阵")
    print("- spearman_pvalues_matrix.csv: P值矩阵")
    print("- spearman_heatmap_full.png: 完整热力图")
    print("- spearman_heatmap_significant.png: 显著相关性热力图")
    print("- top_correlations_[变量名].png: 各目标变量的top相关性图")

if __name__ == "__main__":
    main()
