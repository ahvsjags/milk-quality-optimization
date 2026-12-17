import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """加载数据"""
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
    for encoding in encodings:
        try:
            df = pd.read_csv('yc.csv', encoding=encoding)
            print(f"成功使用 {encoding} 编码读取文件")
            break
        except UnicodeDecodeError:
            continue
    
    # 获取目标变量（最后10列）
    target_cols = df.columns[-10:].tolist()
    feature_cols = df.columns[:-10].tolist()
    
    print(f"数据形状: {df.shape}")
    print(f"目标变量: {target_cols}")
    
    return df, feature_cols, target_cols

def calculate_correlations(df, feature_cols, target_cols):
    """计算相关性"""
    results = []
    
    for target in target_cols:
        for feature in feature_cols:
            try:
                # 获取有效数据
                data = df[[feature, target]].dropna()
                if len(data) < 3:
                    continue
                
                # 计算Spearman相关系数
                corr, p_val = spearmanr(data[feature], data[target])
                
                results.append({
                    'Feature': feature,
                    'Target': target,
                    'Correlation': corr,
                    'P_value': p_val,
                    'Abs_Correlation': abs(corr)
                })
            except:
                continue
    
    return pd.DataFrame(results)

def create_correlation_matrix(results_df, target_cols):
    """创建相关性矩阵"""
    # 创建透视表
    corr_matrix = results_df.pivot(index='Feature', columns='Target', values='Correlation')
    p_matrix = results_df.pivot(index='Feature', columns='Target', values='P_value')
    
    return corr_matrix, p_matrix

def plot_heatmap(corr_matrix, title="Spearman相关性热力图"):
    """绘制热力图"""
    # 只显示有显著相关性的特征
    max_abs_corr = corr_matrix.abs().max(axis=1)
    significant_features = max_abs_corr[max_abs_corr > 0.15].index
    
    if len(significant_features) == 0:
        significant_features = max_abs_corr.nlargest(30).index
    
    filtered_matrix = corr_matrix.loc[significant_features]
    
    plt.figure(figsize=(12, max(8, len(significant_features) * 0.3)))
    
    sns.heatmap(filtered_matrix, 
                annot=True, 
                cmap='RdBu_r', 
                center=0,
                fmt='.3f',
                cbar_kws={'label': 'Spearman相关系数'},
                linewidths=0.5)
    
    plt.title(title, fontsize=16, pad=20)
    plt.xlabel('目标变量', fontsize=12)
    plt.ylabel('化学成分特征', fontsize=10)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    
    return plt.gcf()

def generate_summary_table(results_df, min_abs_corr=0.2):
    """生成摘要表"""
    # 筛选显著相关的结果
    significant = results_df[
        (results_df['Abs_Correlation'] >= min_abs_corr) & 
        (results_df['P_value'] < 0.05)
    ].copy()
    
    # 按目标变量和相关系数排序
    significant = significant.sort_values(['Target', 'Abs_Correlation'], ascending=[True, False])
    
    return significant

def plot_top_correlations_by_target(results_df, target_var, top_n=15):
    """为特定目标变量绘制top相关性"""
    target_data = results_df[results_df['Target'] == target_var].copy()
    target_data = target_data.sort_values('Abs_Correlation', ascending=False).head(top_n)
    
    plt.figure(figsize=(10, 8))
    
    colors = ['red' if x < 0 else 'blue' for x in target_data['Correlation']]
    
    bars = plt.barh(range(len(target_data)), target_data['Correlation'], color=colors, alpha=0.7)
    
    plt.yticks(range(len(target_data)), target_data['Feature'], fontsize=8)
    plt.xlabel('Spearman相关系数', fontsize=12)
    plt.title(f'与 {target_var} 相关性最高的 {top_n} 个化学成分', fontsize=14)
    plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    
    # 添加数值标签
    for i, (bar, val) in enumerate(zip(bars, target_data['Correlation'])):
        plt.text(val + 0.01 if val > 0 else val - 0.01, i, f'{val:.3f}', 
                va='center', ha='left' if val > 0 else 'right', fontsize=8)
    
    plt.tight_layout()
    return plt.gcf()

def main():
    """主函数"""
    print("开始Spearman相关性分析...")
    
    # 加载数据
    df, feature_cols, target_cols = load_data()
    
    # 计算相关性
    print("计算相关性...")
    results_df = calculate_correlations(df, feature_cols, target_cols)
    
    # 创建相关性矩阵
    corr_matrix, p_matrix = create_correlation_matrix(results_df, target_cols)
    
    # 保存结果
    corr_matrix.to_csv('correlation_matrix_clean.csv')
    p_matrix.to_csv('p_values_matrix_clean.csv')
    results_df.to_csv('all_correlations.csv', index=False)
    
    # 生成摘要表
    summary = generate_summary_table(results_df, min_abs_corr=0.15)
    summary.to_csv('significant_correlations.csv', index=False)
    
    print(f"发现 {len(summary)} 个显著相关关系 (|r| >= 0.15, p < 0.05)")
    
    # 绘制整体热力图
    fig1 = plot_heatmap(corr_matrix, "Spearman相关性热力图")
    plt.savefig('correlation_heatmap_clean.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 为每个目标变量绘制top相关性图
    for target in target_cols:
        fig = plot_top_correlations_by_target(results_df, target, top_n=15)
        plt.savefig(f'top_correlations_{target}_clean.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # 打印摘要
    print("\n=== 主要发现 ===")
    for target in target_cols:
        target_summary = summary[summary['Target'] == target]
        if len(target_summary) > 0:
            print(f"\n{target}:")
            print(f"  显著相关特征数: {len(target_summary)}")
            top_positive = target_summary[target_summary['Correlation'] > 0].head(3)
            top_negative = target_summary[target_summary['Correlation'] < 0].head(3)
            
            if len(top_positive) > 0:
                print("  最强正相关:")
                for _, row in top_positive.iterrows():
                    print(f"    {row['Feature']}: r={row['Correlation']:.3f}, p={row['P_value']:.3e}")
            
            if len(top_negative) > 0:
                print("  最强负相关:")
                for _, row in top_negative.iterrows():
                    print(f"    {row['Feature']}: r={row['Correlation']:.3f}, p={row['P_value']:.3e}")
    
    print("\n分析完成！生成的文件:")
    print("- correlation_matrix_clean.csv: 相关性矩阵")
    print("- p_values_matrix_clean.csv: P值矩阵")
    print("- all_correlations.csv: 所有相关性结果")
    print("- significant_correlations.csv: 显著相关性摘要")
    print("- correlation_heatmap_clean.png: 相关性热力图")
    print("- top_correlations_[变量名]_clean.png: 各目标变量的top相关性图")

if __name__ == "__main__":
    main()
