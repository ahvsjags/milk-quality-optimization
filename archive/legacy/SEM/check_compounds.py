"""
检查数据中的化学成分，寻找与furanone相关的化合物
"""

import pandas as pd
import numpy as np

def check_compounds():
    """检查数据中的化学成分"""
    
    # 读取数据，尝试不同的编码
    try:
        data = pd.read_csv('yc.csv', encoding='utf-8')
    except UnicodeDecodeError:
        try:
            data = pd.read_csv('yc.csv', encoding='gbk')
        except UnicodeDecodeError:
            data = pd.read_csv('yc.csv', encoding='latin-1')
    
    # 定义感官属性
    y_vars = ['Milky', 'Fatty', 'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
    
    # 获取化学成分列表
    x_vars = [col for col in data.columns if col not in y_vars and col != 'Sample']
    
    print("📊 数据概览：")
    print(f"总样本数：{len(data)}")
    print(f"化学成分数量：{len(x_vars)}")
    print(f"感官属性数量：{len(y_vars)}")
    
    print("\n🔍 搜索与furanone相关的化合物：")
    furanone_compounds = [col for col in x_vars if 'furanone' in col.lower()]
    if furanone_compounds:
        for compound in furanone_compounds:
            print(f"✅ 找到：{compound}")
    else:
        print("❌ 未找到包含'furanone'的化合物")
    
    print("\n🔍 搜索与Hexanal相关的化合物：")
    hexanal_compounds = [col for col in x_vars if 'hexanal' in col.lower()]
    if hexanal_compounds:
        for compound in hexanal_compounds:
            print(f"✅ 找到：{compound}")
    else:
        print("❌ 未找到包含'hexanal'的化合物")
    
    print("\n🔍 搜索可能的替代化合物：")
    # 搜索可能的替代名称
    alternative_names = ['furan', 'lactone', 'aldehyde', 'ketone']
    for name in alternative_names:
        compounds = [col for col in x_vars if name.lower() in col.lower()]
        if compounds:
            print(f"\n包含'{name}'的化合物：")
            for compound in compounds:
                print(f"  • {compound}")
    
    print("\n📋 所有化学成分列表：")
    print("=" * 60)
    for i, compound in enumerate(x_vars, 1):
        print(f"{i:2d}. {compound}")
    
    return data, x_vars, y_vars

if __name__ == "__main__":
    data, x_vars, y_vars = check_compounds()
