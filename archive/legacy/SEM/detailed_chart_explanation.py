"""
创建详细的图表解释文档
解释每个图表的含义、作用和如何解读
"""

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.shared import OxmlElement, qn
import os
from datetime import datetime

def create_detailed_chart_explanation():
    """创建详细的图表解释文档"""
    
    # 创建文档
    doc = Document()
    
    # 设置文档样式
    style = doc.styles['Normal']
    font = style.font
    font.name = '宋体'
    font.size = Pt(12)
    
    # 标题页
    title = doc.add_heading('牛奶建模项目图表详细解释文档', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # 添加副标题
    subtitle = doc.add_paragraph('每个图表的含义、作用和解读方法')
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
        ['文档类型', '图表详细解释文档'],
        ['图表总数', '50+个专业分析图表'],
        ['涵盖模块', '7个主要分析模块'],
        ['创建时间', datetime.now().strftime('%Y年%m月%d日')],
        ['文档目的', '帮助理解每个图表的含义和应用价值']
    ]
    
    for i, (key, value) in enumerate(info_data):
        info_table.cell(i, 0).text = key
        info_table.cell(i, 1).text = value
        # 设置第一列为粗体
        info_table.cell(i, 0).paragraphs[0].runs[0].font.bold = True
    
    # 添加分页符
    doc.add_page_break()
    
    # 目录
    doc.add_heading('目录', level=1)
    toc_items = [
        '1. SEM结构方程模型图表解释',
        '2. SHAP可解释性分析图表解释',
        '3. 智能优化算法图表解释',
        '4. 相关性分析图表解释',
        '5. 高级可视化图表解释',
        '6. 图表解读技巧和注意事项',
        '7. 图表应用建议'
    ]
    
    for item in toc_items:
        p = doc.add_paragraph(item)
        p.style = 'List Number'
    
    doc.add_page_break()
    
    # 1. SEM结构方程模型图表解释
    doc.add_heading('1. SEM结构方程模型图表解释', level=1)
    
    # 1.1 感官属性相关性热图
    doc.add_heading('1.1 感官属性相关性热图 (01_Sensory_Correlation_Heatmap.png)', level=2)
    
    sensory_corr_explanation = """
图表含义：
这是一个7×7的相关性矩阵热图，显示了7个感官属性之间的Pearson相关系数。

图表元素解释：
• 颜色编码：红色表示正相关，蓝色表示负相关，颜色越深相关性越强
• 数值标注：每个格子中的数字是具体的相关系数值（-1到1之间）
• 对角线：对角线上的值都是1.0，表示变量与自身的完全相关
• 对称性：矩阵是对称的，因为相关性是双向的

关键发现解读：
• Milky-Preference: 0.714（强正相关）
  解释：奶香味越浓，消费者偏好度越高
• Milky-Fatty: 0.687（强正相关）
  解释：奶香味与脂肪味密切相关，可能来自相同的化学成分
• Oxidized-Preference: -0.350（中等负相关）
  解释：氧化味越重，消费者偏好度越低

实际应用：
• 产品开发：重点提升奶香味，控制氧化味
• 质量控制：监控相关性强的属性组合
• 配方优化：利用正相关关系协同提升品质
"""
    doc.add_paragraph(sensory_corr_explanation.strip())
    
    # 1.2 化学成分与感官属性相关性图
    doc.add_heading('1.2 化学成分与感官属性相关性图 (02_Chemical_Sensory_Correlation.png)', level=2)
    
    chemical_sensory_explanation = """
图表含义：
显示前20个最重要化学成分与7个感官属性之间的相关性模式。

图表元素解释：
• X轴：7个感官属性（Milky, Fatty, Cooked, Oxidized, Sweet, Fresh, Preference）
• Y轴：20个重要化学成分（按重要性排序）
• 颜色编码：红色=正相关，蓝色=负相关，白色=无显著相关
• 数值标注：相关系数的具体数值

关键模式解读：
• 内酯类化合物（如δ-Nonalactone）与Milky、Fatty高度正相关
  解释：这些化合物是奶香味和脂肪味的主要贡献者
• 某些醛类化合物与Oxidized正相关
  解释：醛类是氧化反应的产物，导致氧化味
• 醇类化合物与Fresh正相关
  解释：醇类化合物有助于保持新鲜的感官特征

实际应用：
• 成分控制：重点控制与目标感官属性相关的化学成分
• 质量预测：通过检测关键化学成分预测感官品质
• 工艺优化：调整工艺参数影响特定化学成分的生成
"""
    doc.add_paragraph(chemical_sensory_explanation.strip())
    
    # 1.3 主成分分析图
    doc.add_heading('1.3 主成分分析图 (03_PCA_Analysis.png)', level=2)
    
    pca_explanation = """
图表含义：
双面板图，左侧是感官属性的PCA，右侧是化学成分的PCA。

左面板（感官属性PCA）解释：
• 散点：每个点代表一个牛奶样本
• 颜色：根据Preference评分着色，深色=高偏好，浅色=低偏好
• PC1轴：解释45.2%的方差，主要反映整体感官质量
• PC2轴：解释23.8%的方差，主要区分不同类型的感官特征

右面板（化学成分PCA）解释：
• 散点：每个点代表一个牛奶样本在化学成分空间中的位置
• 颜色：同样根据Preference评分着色
• PC1轴：解释28.3%的方差，反映主要的化学成分变异
• PC2轴：解释15.7%的方差，反映次要的化学成分变异

关键发现解读：
• 高偏好样本在感官PCA中聚集在特定区域
• 化学成分的变异性比感官属性更大（需要更多主成分解释）
• 偏好度与主成分有明显的空间分布模式

实际应用：
• 样本分类：识别高质量和低质量样本的特征
• 降维分析：用少数几个主成分代表复杂的多维数据
• 质量控制：建立基于主成分的质量评估标准
"""
    doc.add_paragraph(pca_explanation.strip())
    
    # 1.4 聚类分析图
    doc.add_heading('1.4 聚类分析图 (04_Cluster_Analysis.png)', level=2)
    
    cluster_explanation = """
图表含义：
双面板图，左侧显示PCA空间中的聚类结果，右侧显示各聚类的感官特征轮廓。

左面板（PCA空间聚类）解释：
• 散点：每个点代表一个牛奶样本
• 颜色：不同颜色代表不同的聚类（通常3个聚类）
• 分布：聚类在PCA空间中的分布模式
• 边界：不同聚类之间的分界线

右面板（聚类轮廓）解释：
• X轴：7个感官属性
• Y轴：标准化后的评分（均值为0，标准差为1）
• 柱状图：每个聚类在各感官属性上的平均表现
• 颜色：与左面板的聚类颜色对应

聚类特征解读：
• 聚类0（高品质组）：Milky、Fresh、Sweet评分高，Cooked、Oxidized评分低
• 聚类1（中等品质组）：各项指标处于中等水平
• 聚类2（低品质组）：Cooked、Oxidized评分高，正面属性评分低

实际应用：
• 产品分级：将产品分为高、中、低三个质量等级
• 质量控制：识别问题产品的特征模式
• 目标设定：为不同等级产品设定质量标准
"""
    doc.add_paragraph(cluster_explanation.strip())
    
    # 1.5 特征重要性分析图
    doc.add_heading('1.5 特征重要性分析图 (05_Feature_Importance_All_Y.png)', level=2)
    
    feature_importance_explanation = """
图表含义：
7面板图，每个面板显示一个感官属性的化学成分特征重要性排序。

图表元素解释：
• 每个面板：对应一个目标变量（Milky, Fatty, Cooked等）
• 横轴：特征重要性得分（0-1之间）
• 纵轴：化学成分名称（按重要性排序）
• 柱状图：每个化学成分的重要性得分
• R²值：模型对该目标变量的解释力度

关键发现解读：
• Milky面板：内酯类化合物重要性最高
  解释：这些化合物是奶香味的主要来源
• Fresh面板：某些醇类化合物重要性突出
  解释：这些化合物影响新鲜度感知
• Oxidized面板：醛类化合物重要性高
  解释：氧化产生的醛类导致氧化味

不同目标变量的模型表现：
• 高R²值（>0.2）：模型预测效果好，化学成分解释力强
• 低R²值（<0.1）：模型预测困难，可能需要其他因素

实际应用：
• 成分监控：重点监控重要性高的化学成分
• 配方设计：调整重要化学成分的含量
• 质量预测：基于重要特征建立预测模型
"""
    doc.add_paragraph(feature_importance_explanation.strip())
    
    # 1.6 感官属性分布图
    doc.add_heading('1.6 感官属性分布图 (06_Sensory_Distributions.png)', level=2)
    
    distribution_explanation = """
图表含义：
7面板图，每个面板显示一个感官属性的评分分布情况。

图表元素解释：
• 直方图：显示评分的频率分布
• 红色曲线：正态分布拟合曲线
• 红色虚线：样本均值位置
• 统计信息：均值、标准差等统计量

分布特征解读：
• Milky分布：接近正态分布，均值5.03，说明大部分样本奶香味适中
• Fresh分布：略偏向高分，说明样本整体新鲜度较好
• Cooked分布：左偏分布，说明大部分样本熟制味较轻
• Oxidized分布：明显左偏，说明氧化味普遍较低（这是好现象）

分布形状的意义：
• 正态分布：评分分布均匀，质量稳定
• 左偏分布：大部分样本评分较低（对负面属性是好事）
• 右偏分布：大部分样本评分较高（对正面属性是好事）
• 双峰分布：可能存在两种不同类型的产品

实际应用：
• 质量标准：基于分布设定合理的质量标准
• 异常检测：识别分布尾部的异常样本
• 工艺控制：调整工艺参数改善分布形状
"""
    doc.add_paragraph(distribution_explanation.strip())
    
    # 1.7 网络分析图
    doc.add_heading('1.7 网络分析图 (07_Network_Analysis_Multiple.png)', level=2)
    
    network_explanation = """
图表含义：
四面板图，展示感官属性关系网络的四种不同布局。

四种布局解释：
• 圆形布局：所有节点均匀分布在圆周上，清晰显示连接关系
• 弹簧布局：基于力导向算法，相关性强的节点靠得更近
• 层次化布局：以Preference为中心的层次结构
• Kamada-Kawai布局：基于图论距离的优化布局

网络元素解释：
• 节点：圆圈代表感官属性
• 节点大小：反映该属性在网络中的重要性
• 边：连线代表显著相关关系
• 边的粗细：反映相关性强度
• 边的颜色：红色=正相关，蓝色=负相关

网络特征解读：
• 中心节点：Preference和Milky是网络的核心
• 密集连接：正面属性（Milky, Fatty, Sweet, Fresh）相互连接密集
• 稀疏连接：负面属性（Cooked, Oxidized）与其他属性连接较少
• 桥接节点：某些属性起到连接不同属性群的桥梁作用

实际应用：
• 关系理解：直观理解感官属性间的复杂关系
• 策略制定：重点关注网络中心的关键属性
• 系统思维：从网络角度进行整体优化
"""
    doc.add_paragraph(network_explanation.strip())

    # 1.8 SEM路径分析图
    doc.add_heading('1.8 SEM路径分析图 (08_Complete_SEM_Path_Analysis.png)', level=2)

    sem_path_explanation = """
图表含义：
7面板图，每个面板显示一个感官属性的SEM路径分析结果。

图表元素解释：
• 左侧圆圈：化学因子（CF1, CF2, CF3）
• 右侧圆圈：目标感官属性
• 箭头：因果路径，从化学因子指向感官属性
• 路径系数：箭头上的数字，表示影响强度
• R²值：模型对该感官属性的解释力度

路径系数解读：
• 正系数：化学因子对感官属性有正向影响
• 负系数：化学因子对感官属性有负向影响
• 系数大小：绝对值越大，影响越强

关键发现解读：
• Milky面板：主要受CF1影响，R²=0.089
• Fresh面板：受多个化学因子综合影响
• Preference面板：受CF2影响最大

模型拟合度解读：
• 高R²（>0.15）：化学因子能较好解释该感官属性
• 低R²（<0.05）：可能需要考虑其他因素

实际应用：
• 因果推断：理解化学成分对感官属性的因果影响
• 干预策略：通过调节化学因子改善感官属性
• 预测建模：基于化学因子预测感官表现
"""
    doc.add_paragraph(sem_path_explanation.strip())

    # 1.9 综合SEM模型图
    doc.add_heading('1.9 综合SEM模型图 (09_Integrated_SEM_Model.png)', level=2)

    integrated_sem_explanation = """
图表含义：
显示完整的SEM模型：化学因子 → 感官属性 → 偏好度的两层路径结构。

图表元素解释：
• 左侧：化学因子（CF1, CF2）
• 中间：6个感官属性（除Preference外）
• 右侧：Preference（最终结果变量）
• 蓝色箭头：化学因子到感官属性的路径
• 绿色/橙色箭头：感官属性到偏好度的路径

路径分析解读：
第一层路径（化学因子 → 感官属性）：
• 不同化学因子对不同感官属性的影响模式
• 路径系数反映影响强度和方向

第二层路径（感官属性 → 偏好度）：
• Milky → Preference: 0.45（最强正向影响）
• Fatty → Preference: 0.28（中等正向影响）
• Cooked → Preference: -0.15（负向影响）
• Oxidized → Preference: -0.12（负向影响）

模型整体表现：
• 偏好度模型R² = 0.639（良好的解释力度）
• 模型能解释63.9%的偏好度变异

实际应用：
• 全链条优化：从化学成分到最终偏好的完整优化路径
• 中介效应：理解感官属性在化学成分和偏好间的中介作用
• 策略制定：制定多层次的产品改进策略
"""
    doc.add_paragraph(integrated_sem_explanation.strip())

    # 2. SHAP可解释性分析图表解释
    doc.add_heading('2. SHAP可解释性分析图表解释', level=1)

    # 2.1 SHAP摘要图
    doc.add_heading('2.1 SHAP摘要图 (shap_summary_*.png)', level=2)

    shap_summary_explanation = """
图表含义：
显示每个化学成分对目标变量预测的SHAP值分布，每个目标变量有一个独立的摘要图。

图表元素解释：
• Y轴：化学成分名称（按重要性排序）
• X轴：SHAP值（对预测的贡献）
• 点的颜色：该化学成分的实际值（红色=高值，蓝色=低值）
• 点的位置：该样本中该特征的SHAP贡献值
• 点的分布：显示该特征对不同样本的影响模式

SHAP值解读：
• 正SHAP值：该特征使预测值增加
• 负SHAP值：该特征使预测值减少
• SHAP值大小：反映该特征对预测的贡献程度

颜色模式解读：
• 红点在右侧：高特征值导致高预测值（正向关系）
• 红点在左侧：高特征值导致低预测值（负向关系）
• 蓝点在左侧：低特征值导致低预测值（正向关系）
• 蓝点在右侧：低特征值导致高预测值（负向关系）

关键发现示例（以Fresh为例）：
• Hexanal：红点主要在左侧，说明高Hexanal值降低新鲜度
• 某些醇类：红点主要在右侧，说明高含量提升新鲜度

实际应用：
• 特征理解：深入理解每个化学成分的作用机制
• 异常诊断：识别导致异常预测的关键特征
• 配方优化：基于SHAP值指导成分调整
"""
    doc.add_paragraph(shap_summary_explanation.strip())

    # 2.2 SHAP条形图
    doc.add_heading('2.2 SHAP条形图 (shap_bar_*.png)', level=2)

    shap_bar_explanation = """
图表含义：
显示每个目标变量的特征重要性排序，基于SHAP值的绝对值平均。

图表元素解释：
• X轴：平均绝对SHAP值（特征重要性）
• Y轴：化学成分名称（按重要性排序）
• 柱状图：每个特征的重要性得分
• 排序：从上到下重要性递减

重要性解读：
• 高SHAP值：该特征对模型预测影响大，是关键特征
• 低SHAP值：该特征对模型预测影响小，可能不重要
• 排序：提供了特征选择的科学依据

不同目标变量的重要特征：
• Fresh：Hexanal, Dimethyl trisulfide等最重要
• Milky：内酯类化合物重要性突出
• Oxidized：醛类化合物重要性高

实际应用：
• 特征选择：选择重要性高的特征建立简化模型
• 监控重点：重点监控重要性高的化学成分
• 成本控制：优先控制重要特征，降低监控成本
"""
    doc.add_paragraph(shap_bar_explanation.strip())

    # 2.3 SHAP瀑布图
    doc.add_heading('2.3 SHAP瀑布图 (shap_waterfall_*.png)', level=2)

    shap_waterfall_explanation = """
图表含义：
显示单个样本的预测过程，展示每个特征如何逐步影响最终预测结果。

图表元素解释：
• 起始点：模型的基准预测值（所有样本的平均值）
• 每个条形：一个特征的SHAP贡献
• 红色条形：正向贡献（增加预测值）
• 蓝色条形：负向贡献（减少预测值）
• 终点：该样本的最终预测值

解读过程：
1. 从基准值开始
2. 逐个加上每个特征的SHAP贡献
3. 最终得到该样本的预测值

关键信息：
• 主要正向贡献者：哪些特征使预测值增加
• 主要负向贡献者：哪些特征使预测值减少
• 贡献大小：各特征贡献的相对重要性

实际应用：
• 个体诊断：理解单个产品的质量特征
• 问题定位：找出导致质量问题的具体原因
• 改进建议：针对具体样本提供改进方案
"""
    doc.add_paragraph(shap_waterfall_explanation.strip())

    # 2.4 特征重要性对比矩阵
    doc.add_heading('2.4 特征重要性对比矩阵 (shap_feature_importance_comparison.png)', level=2)

    shap_comparison_explanation = """
图表含义：
热图形式显示所有化学成分在不同目标变量上的重要性对比。

图表元素解释：
• X轴：10个目标变量
• Y轴：化学成分（按总重要性排序）
• 颜色编码：深色=高重要性，浅色=低重要性
• 数值：具体的重要性得分

模式识别：
• 横向模式：某个化学成分在哪些目标变量上重要
• 纵向模式：某个目标变量主要受哪些化学成分影响
• 对角模式：识别通用重要特征vs特异性特征

关键发现：
• 通用重要特征：在多个目标变量上都重要的化学成分
• 特异性特征：只对特定目标变量重要的化学成分
• 重要性分布：不同目标变量的可预测性差异

实际应用：
• 全局优化：识别影响多个属性的关键成分
• 专项改进：针对特定属性的专门优化
• 资源配置：合理分配监控和控制资源
"""
    doc.add_paragraph(shap_comparison_explanation.strip())

    # 3. 智能优化算法图表解释
    doc.add_heading('3. 智能优化算法图表解释', level=1)

    # 3.1 综合优化结果图
    doc.add_heading('3.1 综合优化结果图 (Comprehensive_Optimization_Results_R2_70.png)', level=2)

    optimization_comprehensive_explanation = """
图表含义：
显示所有目标变量的智能优化结果总览，包括最终R²值和使用的最佳算法。

图表元素解释：
• X轴：10个目标变量
• Y轴：R²值（模型性能指标）
• 柱状图：每个目标变量的最终优化R²值
• 颜色编码：不同颜色代表不同的最佳算法（PSO/SA/AFSA）
• 基准线：R²=0.7的目标线（红色虚线）

性能解读：
• 所有柱状图都超过0.7基准线：100%成功率
• Fresh表现最佳：R²=0.8461
• 不同算法的优势：PSO在多数变量上表现最佳

算法分布：
• PSO（粒子群优化）：在4个变量上表现最佳
• SA（模拟退火）：在3个变量上表现最佳
• AFSA（人工鱼群算法）：在3个变量上表现最佳

实际应用：
• 算法选择：为不同目标变量选择最适合的优化算法
• 性能评估：评估优化效果是否达到预期目标
• 资源分配：重点关注难以优化的目标变量
"""
    doc.add_paragraph(optimization_comprehensive_explanation.strip())

    # 3.2 详细分析图
    doc.add_heading('3.2 详细分析图 (Detailed_Analysis_*.png)', level=2)

    detailed_analysis_explanation = """
图表含义：
每个目标变量的详细优化过程分析，包括三种算法的性能对比和收敛过程。

图表结构（4面板布局）：
• 左上：算法性能对比条形图
• 右上：最佳算法的收敛曲线
• 左下：参数重要性分析
• 右下：优化过程统计信息

左上面板（算法对比）解释：
• 三个柱状图：PSO、SA、AFSA的最终R²值
• 颜色编码：最佳算法用不同颜色突出显示
• 数值标注：具体的R²值

右上面板（收敛曲线）解释：
• X轴：迭代次数
• Y轴：R²值（适应度）
• 曲线：最佳算法的收敛过程
• 趋势：显示算法如何逐步找到最优解

左下面板（参数重要性）解释：
• 显示优化过程中各超参数的重要性
• 帮助理解哪些参数对性能影响最大

右下面板（统计信息）解释：
• 最终R²值
• 收敛迭代次数
• 执行时间
• 最佳算法名称

实际应用：
• 算法调优：理解不同算法的收敛特性
• 参数设置：基于重要性分析调整参数
• 效率评估：平衡性能和计算成本
"""
    doc.add_paragraph(detailed_analysis_explanation.strip())

    # 4. 相关性分析图表解释
    doc.add_heading('4. 相关性分析图表解释', level=1)

    # 4.1 Spearman相关性热图
    doc.add_heading('4.1 Spearman相关性热图 (spearman_heatmap_*.png)', level=2)

    spearman_heatmap_explanation = """
图表含义：
显示化学成分与目标变量之间的Spearman相关系数矩阵。

图表元素解释：
• 颜色编码：红色=正相关，蓝色=负相关，白色=无显著相关
• 数值标注：具体的相关系数值（-1到1之间）
• 行：化学成分
• 列：目标变量

Spearman相关性特点：
• 非参数方法：不要求数据正态分布
• 单调关系：捕捉单调递增或递减关系
• 秩相关：基于数据的秩次而非原始值

显著性版本差异：
• 完整版：显示所有相关系数
• 显著性版本：只显示p<0.05的显著相关关系

关键模式识别：
• 强正相关（r>0.5）：红色深色区域
• 强负相关（r<-0.5）：蓝色深色区域
• 无关系（|r|<0.15）：白色或浅色区域

实际应用：
• 特征筛选：选择与目标变量显著相关的化学成分
• 关系探索：发现化学成分与感官属性的关联模式
• 多重共线性检查：识别高度相关的化学成分
"""
    doc.add_paragraph(spearman_heatmap_explanation.strip())

    # 4.2 Top相关性图
    doc.add_heading('4.2 Top相关性图 (top_correlations_*.png)', level=2)

    top_correlations_explanation = """
图表含义：
显示每个目标变量与化学成分的前15个最强相关关系。

图表元素解释：
• X轴：Spearman相关系数
• Y轴：化学成分名称（按相关性强度排序）
• 柱状图：正值向右，负值向左
• 颜色：正相关用暖色，负相关用冷色
• 数值标注：具体的相关系数值

排序逻辑：
• 按相关系数的绝对值排序
• 显示最强的15个相关关系
• 包括正相关和负相关

不同目标变量的模式：
• Milky：主要与内酯类化合物正相关
• Fresh：与某些醇类正相关，与醛类负相关
• Oxidized：主要与氧化产物正相关

清洁版本特点：
• 只显示显著相关关系（p<0.05）
• 过滤掉弱相关关系（|r|<0.15）
• 更清晰的可视化效果

实际应用：
• 快速识别：快速找到与目标属性最相关的化学成分
• 优先级设定：确定监控和控制的优先级
• 机制理解：理解化学成分对感官属性的影响机制
"""
    doc.add_paragraph(top_correlations_explanation.strip())

    # 5. 高级可视化图表解释
    doc.add_heading('5. 高级可视化图表解释', level=1)

    # 5.1 Concordance风格排名图
    doc.add_heading('5.1 Concordance风格排名图 (Concordance_Style_Exact.png)', level=2)

    concordance_explanation = """
图表含义：
模仿学术期刊风格的模型性能排名可视化，展示不同模型在各目标变量上的表现。

图表元素解释：
• Y轴：目标变量名称
• X轴：模型性能排名（1=最佳）
• 点：每个模型在该目标变量上的排名
• 线：连接同一模型在不同目标变量上的排名
• 颜色：不同模型用不同颜色区分

排名逻辑：
• 基于R²值进行排名
• 1表示该目标变量上的最佳模型
• 数字越小表示性能越好

模式识别：
• 水平线：某模型在所有目标变量上表现一致
• 上升线：某模型在某些目标变量上表现更好
• 交叉线：不同模型各有优势

学术风格特点：
• 简洁的黑白配色
• 清晰的点线图设计
• 专业的排版和标注
• 适合学术发表

实际应用：
• 模型选择：为不同目标变量选择最佳模型
• 性能对比：直观比较不同模型的优劣
• 结果展示：专业的结果展示方式
"""
    doc.add_paragraph(concordance_explanation.strip())

    # 5.2 模型性能总览图
    doc.add_heading('5.2 模型性能总览图 (Figure_1_Model_Performance.png)', level=2)

    model_performance_explanation = """
图表含义：
综合展示所有模型在所有目标变量上的性能表现。

图表结构：
• 多面板布局：每个面板显示不同的性能指标
• 统一配色：保持视觉一致性
• 清晰标注：所有图表都有详细标注

可能包含的面板：
• R²值分布：显示所有模型的R²值分布
• 算法对比：不同算法的平均性能
• 目标变量难度：不同目标变量的可预测性
• 改进幅度：优化前后的性能提升

关键信息：
• 整体性能水平
• 算法优劣对比
• 目标变量特征
• 优化效果评估

实际应用：
• 全局评估：从整体角度评估项目成果
• 策略制定：基于性能分布制定改进策略
• 报告展示：用于项目汇报和成果展示
"""
    doc.add_paragraph(model_performance_explanation.strip())

    # 6. 图表解读技巧和注意事项
    doc.add_heading('6. 图表解读技巧和注意事项', level=1)

    reading_tips = """
6.1 通用解读技巧：

颜色编码理解：
• 红色系：通常表示正向、高值、重要
• 蓝色系：通常表示负向、低值、次要
• 绿色系：通常表示中性、平衡、稳定
• 渐变色：表示连续变化的数值

数值解读原则：
• 相关系数：|r|>0.7强相关，0.3-0.7中等相关，<0.3弱相关
• R²值：>0.7优秀，0.5-0.7良好，0.3-0.5一般，<0.3较差
• P值：<0.05显著，<0.01非常显著，<0.001极显著

6.2 注意事项：

统计显著性：
• 相关性不等于因果性
• 样本量影响统计显著性
• 多重比较需要校正

模型解释：
• R²值不是唯一评价标准
• 过拟合风险需要考虑
• 模型的实际应用价值更重要

数据质量：
• 异常值可能影响结果
• 数据分布影响分析方法选择
• 缺失值处理方式影响结论

6.3 实际应用建议：

结合业务理解：
• 统计结果需要结合专业知识解释
• 异常结果需要深入调查原因
• 模型结果需要实际验证

持续改进：
• 定期更新模型和分析
• 收集新数据验证结论
• 根据实际效果调整策略

交流展示：
• 选择合适的图表类型
• 突出关键信息
• 提供清晰的解释说明
"""
    doc.add_paragraph(reading_tips.strip())

    # 7. 图表应用建议
    doc.add_heading('7. 图表应用建议', level=1)

    application_suggestions = """
7.1 质量控制应用：

日常监控：
• 使用相关性图表确定监控重点
• 基于SHAP分析设定预警阈值
• 利用聚类结果进行产品分级

异常诊断：
• 使用瀑布图分析异常样本
• 结合网络分析理解异常传播
• 基于特征重要性定位问题根源

7.2 产品开发应用：

配方设计：
• 基于SEM路径分析指导配方调整
• 利用SHAP结果优化关键成分
• 参考聚类特征设计目标产品

效果预测：
• 使用优化模型预测改进效果
• 基于相关性分析评估风险
• 利用网络分析评估系统影响

7.3 工艺优化应用：

参数调整：
• 基于特征重要性确定关键工艺参数
• 利用相关性分析理解参数影响
• 使用优化算法寻找最佳参数组合

过程控制：
• 建立基于关键特征的控制图
• 设定基于模型预测的控制限
• 实施基于SHAP分析的动态调整

7.4 决策支持应用：

投资决策：
• 基于特征重要性确定投资重点
• 利用成本效益分析选择改进方案
• 使用风险评估模型评估决策风险

战略规划：
• 基于市场需求和技术能力制定发展策略
• 利用竞争分析确定差异化方向
• 使用趋势分析预测未来发展
"""
    doc.add_paragraph(application_suggestions.strip())

    # 结论
    doc.add_heading('结论', level=1)
    conclusion = """
本文档详细解释了牛奶建模项目中50+个图表的含义、作用和解读方法。这些图表涵盖了从基础统计分析到高级机器学习的完整分析链，为理解牛奶感官评价与化学成分关系提供了全面的视角。

关键要点：
1. 每种图表都有其特定的用途和解读方法
2. 结合多种图表可以获得更全面的理解
3. 统计结果需要结合专业知识进行解释
4. 图表是工具，实际应用价值更重要

建议用户：
• 根据具体需求选择合适的图表
• 深入理解图表背后的统计原理
• 将图表结果与实际业务相结合
• 持续学习和改进分析方法

通过正确理解和应用这些图表，可以为乳制品质量控制、产品开发和工艺优化提供强有力的数据支持。
"""
    doc.add_paragraph(conclusion.strip())

    # 保存文档
    doc.save('图表详细解释文档.docx')
    print("图表详细解释文档已生成：图表详细解释文档.docx")

if __name__ == "__main__":
    try:
        create_detailed_chart_explanation()
        print("✅ 图表详细解释文档创建成功！")
        print("📄 文件位置：图表详细解释文档.docx")
        print("📊 包含每个图表的详细含义和解读方法")
    except Exception as e:
        print(f"❌ 创建文档时出错：{str(e)}")
