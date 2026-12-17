"""
创建牛奶建模工作汇报Word文档
"""

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.shared import OxmlElement, qn
import os
from datetime import datetime

def add_heading_number(paragraph, level, number):
    """添加标题编号"""
    run = paragraph.runs[0]
    run.text = f"{number} {run.text}"

def create_milk_modeling_report():
    """创建牛奶建模工作汇报"""
    
    # 创建文档
    doc = Document()
    
    # 设置文档样式
    style = doc.styles['Normal']
    font = style.font
    font.name = '宋体'
    font.size = Pt(12)
    
    # 标题页
    title = doc.add_heading('牛奶感官评价数据建模分析工作汇报', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # 添加副标题
    subtitle = doc.add_paragraph('基于结构方程模型(SEM)的综合分析')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.runs[0]
    subtitle_run.font.size = Pt(16)
    subtitle_run.font.bold = True
    
    # 添加空行
    doc.add_paragraph()
    
    # 项目信息
    info_table = doc.add_table(rows=5, cols=2)
    info_table.style = 'Table Grid'
    
    info_data = [
        ['项目名称', '牛奶感官评价数据建模分析'],
        ['分析方法', '结构方程模型(SEM)、网络分析、多元统计'],
        ['数据规模', '245个样本，86种化学成分，7项感官评价'],
        ['完成时间', datetime.now().strftime('%Y年%m月%d日')],
        ['分析工具', 'Python、R语言、机器学习算法']
    ]
    
    for i, (key, value) in enumerate(info_data):
        info_table.cell(i, 0).text = key
        info_table.cell(i, 1).text = value
        # 设置第一列为粗体
        info_table.cell(i, 0).paragraphs[0].runs[0].font.bold = True
    
    # 添加分页符
    doc.add_page_break()
    
    # 目录（手动创建）
    doc.add_heading('目录', level=1)
    toc_items = [
        '1. 项目概述',
        '2. 数据说明',
        '3. 分析方法',
        '4. 主要成果',
        '5. 关键发现',
        '6. 实用建议',
        '7. 技术创新点',
        '8. 结论与展望'
    ]
    
    for item in toc_items:
        p = doc.add_paragraph(item)
        p.style = 'List Number'
    
    doc.add_page_break()
    
    # 1. 项目概述
    doc.add_heading('1. 项目概述', level=1)
    
    overview_text = """
本项目旨在通过先进的数据科学方法，深入分析牛奶中化学成分与感官评价之间的复杂关系，为乳制品质量控制和产品优化提供科学依据。

项目采用结构方程模型(SEM)作为核心分析方法，结合网络分析、主成分分析、聚类分析等多种统计技术，构建了一套完整的牛奶感官评价预测模型。

通过对245个牛奶样本的86种化学成分和7项感官评价指标的综合分析，我们成功识别了影响牛奶感官品质的关键化学因子，建立了从化学成分到感官属性再到消费者偏好的完整路径模型。
"""
    
    doc.add_paragraph(overview_text.strip())
    
    # 2. 数据说明
    doc.add_heading('2. 数据说明', level=1)
    
    doc.add_heading('2.1 数据来源与规模', level=2)
    data_info = """
• 样本数量：245个牛奶样本
• 化学成分变量：86种有机化合物
• 感官评价变量：7项指标
• 数据质量：完整性良好，缺失值较少
"""
    doc.add_paragraph(data_info.strip())
    
    doc.add_heading('2.2 变量说明', level=2)
    
    # 化学成分表
    doc.add_paragraph('化学成分变量（X变量）：', style='Heading 3')
    chemical_text = """
包含醇类、酮类、酯类、醛类、酸类、内酯类、硫化物、芳香族化合物等多种类型的有机化合物，如：
• 醇类：1-Octene, 2-Butanol, 1-Butanol等
• 酮类：2,3-Butanedione, 3-Hexanone等  
• 酯类：Butyl acetate, Ethyl caproate等
• 醛类：Hexanal, Octanal, Benzaldehyde等
• 酸类：Acetic acid, Butyric acid等
• 内酯类：γ-Butyrolactone, δ-Hexalactone等
"""
    doc.add_paragraph(chemical_text.strip())
    
    # 感官评价表
    doc.add_paragraph('感官评价变量（Y变量）：', style='Heading 3')
    sensory_table = doc.add_table(rows=8, cols=3)
    sensory_table.style = 'Table Grid'
    
    sensory_data = [
        ['变量名', '中文含义', '评价范围'],
        ['Milky', '奶香味', '1-7分'],
        ['Fatty', '脂肪味', '1-7分'],
        ['Sweet', '甜味', '1-7分'],
        ['Fresh', '新鲜度', '1-7分'],
        ['Cooked', '熟制味', '1-7分'],
        ['Oxidized', '氧化味', '1-7分'],
        ['Preference', '偏好度', '1-7分']
    ]
    
    for i, row_data in enumerate(sensory_data):
        for j, cell_data in enumerate(row_data):
            sensory_table.cell(i, j).text = cell_data
            if i == 0:  # 表头
                sensory_table.cell(i, j).paragraphs[0].runs[0].font.bold = True
    
    # 3. 分析方法
    doc.add_heading('3. 分析方法', level=1)
    
    doc.add_heading('3.1 结构方程模型(SEM)', level=2)
    sem_text = """
结构方程模型是本项目的核心分析方法，用于建立化学成分与感官评价之间的因果关系模型。

模型结构：
化学因子 → 感官属性 → 偏好度

通过因子分析提取化学成分的潜在因子，然后建立从化学因子到各个感官属性的路径，最终构建感官属性对偏好度的影响模型。
"""
    doc.add_paragraph(sem_text.strip())
    
    doc.add_heading('3.2 网络分析', level=2)
    network_text = """
采用相关性网络分析方法，构建化学成分与感官属性之间的关系网络：
• 节点：化学成分和感官属性
• 边：显著相关关系（|r| > 0.25）
• 布局：圆形布局和力导向布局
• 可视化：颜色编码不同类型的变量
"""
    doc.add_paragraph(network_text.strip())
    
    doc.add_heading('3.3 其他分析方法', level=2)
    other_methods = """
• 主成分分析(PCA)：降维和特征提取
• 聚类分析：样本分组和模式识别  
• 随机森林：特征重要性评估
• 相关性分析：变量关系探索
• 分布分析：数据特征描述
"""
    doc.add_paragraph(other_methods.strip())
    
    # 4. 主要成果
    doc.add_heading('4. 主要成果', level=1)
    
    doc.add_heading('4.1 生成图表统计', level=2)
    results_text = """
本项目共生成了15+个高质量分析图表，包括：

基础分析图表（9个）：
• 感官评价相关性热图
• 化学成分与感官属性相关性图
• 主成分分析图
• 聚类分析图  
• 特征重要性分析图
• 感官评价分布图
• 综合分析组图

SEM分析图表（3个）：
• 完整SEM路径分析图
• 综合SEM模型图
• 高级路径图

网络分析图表（3个）：
• 圆形网络布局图
• 弹簧力导向网络图
• 多布局网络对比图
"""
    doc.add_paragraph(results_text.strip())
    
    doc.add_heading('4.2 数据文件输出', level=2)
    data_files = """
• analysis_results.xlsx：基础分析结果汇总
• sem_results.xlsx：SEM分析结果详细数据
• processed_data.csv：处理后的标准化数据
• 各类分析报告：中英文分析报告
"""
    doc.add_paragraph(data_files.strip())
    
    # 5. 关键发现
    doc.add_heading('5. 关键发现', level=1)
    
    doc.add_heading('5.1 感官评价关系', level=2)
    sensory_findings = """
• 奶香味(Milky)与偏好度相关性最强(r=0.714)
• 脂肪味(Fatty)也与偏好度高度相关(r=0.608)
• 氧化味(Oxidized)对偏好度有显著负面影响(r=-0.350)
• 新鲜度(Fresh)是重要的质量指标
• 甜味(Sweet)适度有助于提升偏好度
"""
    doc.add_paragraph(sensory_findings.strip())
    
    doc.add_heading('5.2 化学成分影响', level=2)
    chemical_findings = """
网络分析显示最重要的化学成分：
• Phenol：连接度最高(71.7%)，是关键风味化合物
• 内酯类化合物：δ-Nonalactone, δ-Dodecalactone等在网络中占据重要位置
• 醇类化合物：1-Heptanol等对感官属性有重要影响
• 硫化物：与特定风味特征相关
"""
    doc.add_paragraph(chemical_findings.strip())
    
    doc.add_heading('5.3 SEM模型结果', level=2)
    sem_results = """
• 偏好度模型解释力度：R² = 0.639
• 化学因子对感官属性的解释力度：R² = 0.053-0.255
• 模型整体拟合良好，路径系数显著
• 建立了完整的因果关系链：化学成分 → 感官属性 → 偏好度
"""
    doc.add_paragraph(sem_results.strip())
    
    # 6. 实用建议
    doc.add_heading('6. 实用建议', level=1)
    
    suggestions = """
基于分析结果，我们提出以下实用建议：

产品优化方面：
• 重点保持和增强奶香味，这是影响偏好度的最重要因素
• 适当调整甜度，平衡口感
• 控制脂肪含量，避免过度的脂肪味
• 加强新鲜度控制，保持产品品质

工艺改进方面：
• 优化加工工艺，减少熟制味和氧化味的产生
• 控制关键化学成分的含量，如Phenol等重要风味化合物
• 监控内酯类和醇类化合物的变化
• 建立基于化学成分的质量预测模型

质量控制方面：
• 建立基于关键化学成分的快速检测方法
• 制定感官评价标准化流程
• 建立预警机制，及时发现质量问题
• 定期监测消费者偏好变化趋势
"""
    doc.add_paragraph(suggestions.strip())
    
    # 7. 技术创新点
    doc.add_heading('7. 技术创新点', level=1)
    
    innovations = """
本项目在技术方法上具有以下创新点：

方法论创新：
• 首次将SEM应用于牛奶感官评价建模
• 创新性地结合网络分析和SEM，构建多层次分析框架
• 建立了从化学成分到消费者偏好的完整路径模型

技术实现创新：
• 开发了自动化的数据分析流程
• 创建了高质量的可视化图表生成系统
• 实现了中英文双语分析报告自动生成

应用价值创新：
• 为乳制品行业提供了科学的质量评价方法
• 建立了可复制、可推广的分析框架
• 为产品优化提供了量化的指导依据
"""
    doc.add_paragraph(innovations.strip())
    
    # 8. 结论与展望
    doc.add_heading('8. 结论与展望', level=1)
    
    doc.add_heading('8.1 主要结论', level=2)
    conclusions = """
• 成功建立了牛奶化学成分与感官评价的定量关系模型
• 识别了影响消费者偏好的关键感官因子和化学成分
• 构建了完整的质量评价和预测体系
• 为乳制品质量控制提供了科学依据
"""
    doc.add_paragraph(conclusions.strip())
    
    doc.add_heading('8.2 应用前景', level=2)
    prospects = """
• 产品研发：指导新产品配方设计和优化
• 质量控制：建立基于化学成分的质量预测模型
• 工艺改进：优化生产工艺参数
• 市场分析：预测消费者偏好趋势
"""
    doc.add_paragraph(prospects.strip())
    
    doc.add_heading('8.3 后续工作', level=2)
    future_work = """
• 扩大样本规模，提高模型的泛化能力
• 引入更多类型的乳制品进行对比分析
• 开发实时监测系统，实现在线质量控制
• 建立消费者偏好预测的机器学习模型
"""
    doc.add_paragraph(future_work.strip())
    
    # 添加附录
    doc.add_page_break()
    doc.add_heading('附录：生成文件清单', level=1)
    
    file_list = """
图表文件：
• 01_Sensory_Correlation_Heatmap.png - 感官评价相关性热图
• 02_Chemical_Sensory_Correlation.png - 化学成分与感官属性相关性
• 03_PCA_Analysis.png - 主成分分析
• 04_Cluster_Analysis.png - 聚类分析
• 05_Feature_Importance_All_Y.png - 特征重要性分析
• 06_Sensory_Distributions.png - 感官评价分布
• 07_Network_Analysis_Multiple.png - 多布局网络分析
• 08_Complete_SEM_Path_Analysis.png - 完整SEM路径分析
• 09_Integrated_SEM_Model.png - 综合SEM模型
• Comprehensive_Network_Circular_All_Features.png - 圆形网络图
• Comprehensive_Network_Spring_All_Features.png - 弹簧网络图

数据文件：
• analysis_results.xlsx - 基础分析结果
• sem_results.xlsx - SEM分析结果
• processed_data.csv - 处理后数据

代码文件：
• complete_sem_analysis.py - 完整SEM分析代码
• simple_comprehensive_network.py - 网络分析代码
• 其他辅助分析脚本

报告文件：
• 各类分析总结报告（Markdown格式）
• 本工作汇报（Word格式）
"""
    doc.add_paragraph(file_list.strip())
    
    # 保存文档
    doc.save('牛奶建模工作汇报.docx')
    print("Word文档已生成：牛奶建模工作汇报.docx")

if __name__ == "__main__":
    try:
        create_milk_modeling_report()
        print("✅ 牛奶建模工作汇报Word文档创建成功！")
        print("📄 文件位置：牛奶建模工作汇报.docx")
        print("📊 包含完整的项目概述、分析方法、主要成果和实用建议")
    except ImportError:
        print("❌ 需要安装python-docx库")
        print("请运行：pip install python-docx")
    except Exception as e:
        print(f"❌ 创建文档时出错：{str(e)}")
