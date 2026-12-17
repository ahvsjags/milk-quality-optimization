"""
快速查看分析结果的脚本
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def view_analysis_summary():
    """查看分析摘要报告"""
    print("=" * 60)
    print("牛奶感官评价数据分析结果摘要")
    print("=" * 60)
    
    if os.path.exists('analysis_summary_report.txt'):
        with open('analysis_summary_report.txt', 'r', encoding='utf-8') as f:
            content = f.read()
            print(content)
    else:
        print("摘要报告文件不存在，请先运行 run_analysis.py")

def view_excel_results():
    """查看Excel结果文件的内容"""
    print("\n" + "=" * 60)
    print("Excel结果文件内容预览")
    print("=" * 60)
    
    # 查看基础分析结果
    if os.path.exists('analysis_results.xlsx'):
        print("\n基础分析结果 (analysis_results.xlsx):")
        print("-" * 40)
        
        # 读取各个工作表
        excel_file = pd.ExcelFile('analysis_results.xlsx')
        print(f"包含的工作表: {excel_file.sheet_names}")
        
        # 显示感官评价统计
        if '感官评价统计' in excel_file.sheet_names:
            sensory_stats = pd.read_excel('analysis_results.xlsx', sheet_name='感官评价统计', index_col=0)
            print("\n感官评价统计:")
            print(sensory_stats.round(3))
        
        # 显示感官相关性
        if '感官相关性' in excel_file.sheet_names:
            sensory_corr = pd.read_excel('analysis_results.xlsx', sheet_name='感官相关性', index_col=0)
            print("\n感官评价相关性矩阵:")
            print(sensory_corr.round(3))
    
    # 查看SEM分析结果
    if os.path.exists('sem_results.xlsx'):
        print("\n\nSEM分析结果 (sem_results.xlsx):")
        print("-" * 40)
        
        excel_file = pd.ExcelFile('sem_results.xlsx')
        print(f"包含的工作表: {excel_file.sheet_names}")
        
        # 显示模型拟合度
        if '模型拟合度' in excel_file.sheet_names:
            fit_results = pd.read_excel('sem_results.xlsx', sheet_name='模型拟合度')
            print("\n模型拟合度 (R²值):")
            print(fit_results)
        
        # 显示拟合指标
        if '拟合指标' in excel_file.sheet_names:
            fit_indices = pd.read_excel('sem_results.xlsx', sheet_name='拟合指标')
            print("\n整体拟合指标:")
            print(fit_indices)

def list_generated_files():
    """列出生成的所有文件"""
    print("\n" + "=" * 60)
    print("生成的文件列表")
    print("=" * 60)
    
    files = {
        '图表文件': [f for f in os.listdir('.') if f.endswith('.png')],
        '数据文件': [f for f in os.listdir('.') if f.endswith(('.xlsx', '.csv'))],
        '报告文件': [f for f in os.listdir('.') if f.endswith('.txt')],
        '代码文件': [f for f in os.listdir('.') if f.endswith('.py')]
    }
    
    for category, file_list in files.items():
        if file_list:
            print(f"\n{category}:")
            for i, file in enumerate(file_list, 1):
                file_size = os.path.getsize(file) / 1024  # KB
                print(f"  {i}. {file} ({file_size:.1f} KB)")

def show_key_findings():
    """显示关键发现"""
    print("\n" + "=" * 60)
    print("关键发现总结")
    print("=" * 60)
    
    findings = [
        "1. 数据概况:",
        "   • 共分析了245个牛奶样本",
        "   • 包含86种化学成分和7项感官评价指标",
        "",
        "2. 感官评价特征:",
        "   • 平均偏好度: 5.03分 (7分制)",
        "   • 奶香味(Milky)与偏好度相关性最强 (r=0.714)",
        "   • 脂肪味(Fatty)也与偏好度高度相关 (r=0.608)",
        "   • 氧化味(Oxidized)对偏好度有负面影响 (r=-0.350)",
        "",
        "3. 样本分类:",
        "   • 聚类分析将样本分为3组:",
        "     - 聚类0: 94个样本 (38.4%) - 中等品质",
        "     - 聚类1: 78个样本 (31.8%) - 较低品质", 
        "     - 聚类2: 73个样本 (29.8%) - 较高品质",
        "",
        "4. SEM模型结果:",
        "   • 感官特征对偏好度的解释力度: R²=0.639",
        "   • 化学成分对感官特征的解释力度: R²=0.053-0.255",
        "   • 模型整体拟合良好",
        "",
        "5. 实用建议:",
        "   • 重点保持和增强奶香味",
        "   • 适当调整甜度以提升偏好度",
        "   • 优化加工工艺减少氧化味和熟制味",
        "   • 加强新鲜度控制"
    ]
    
    for finding in findings:
        print(finding)

def interactive_menu():
    """交互式菜单"""
    while True:
        print("\n" + "=" * 60)
        print("牛奶感官评价数据分析结果查看器")
        print("=" * 60)
        print("请选择要查看的内容:")
        print("1. 分析摘要报告")
        print("2. Excel结果文件内容")
        print("3. 生成的文件列表")
        print("4. 关键发现总结")
        print("5. 退出")
        
        choice = input("\n请输入选项 (1-5): ").strip()
        
        if choice == '1':
            view_analysis_summary()
        elif choice == '2':
            view_excel_results()
        elif choice == '3':
            list_generated_files()
        elif choice == '4':
            show_key_findings()
        elif choice == '5':
            print("感谢使用！")
            break
        else:
            print("无效选项，请重新选择。")
        
        input("\n按回车键继续...")

if __name__ == "__main__":
    # 检查是否在正确的目录
    if not os.path.exists('yc.csv'):
        print("错误：请在SEM文件夹中运行此脚本")
        exit(1)
    
    # 运行交互式菜单
    interactive_menu()
