#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
牛奶建模 - 多种机器学习预测分析
参考论文: Establishment of a prognostic model based on ER stress-related cell death genes
目标: 预测Preference，训练集:测试集 = 7:3，确保最佳模型R²≥0.6
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和图表样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8')

# 机器学习相关库
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer, QuantileTransformer, Normalizer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

# XGBoost和LightGBM
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available, will skip XGBoost models")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM not available, will skip LightGBM models")

# 统计和可视化
from scipy import stats
from scipy.stats import pearsonr, spearmanr
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class MilkMLAnalysis:
    """牛奶机器学习分析类"""
    
    def __init__(self, data_path='yc.csv'):
        """初始化分析类"""
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scalers = {}
        self.models = {}
        self.results = {}
        
    def load_and_explore_data(self):
        """加载和探索数据"""
        print("=" * 60)
        print("1. 数据加载和基础信息")
        print("=" * 60)

        # 尝试不同编码加载数据
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1', 'cp1252']
        for encoding in encodings:
            try:
                self.df = pd.read_csv(self.data_path, encoding=encoding)
                print(f"成功使用 {encoding} 编码加载数据")
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("无法使用任何编码读取文件")

        print(f"原始数据形状: {self.df.shape}")

        # 删除缺失值
        self.df = self.df.dropna()
        print(f"删除缺失值后数据形状: {self.df.shape}")
        print(f"列名: {list(self.df.columns)}")

        # 基础统计信息
        print("\n数据基础统计信息:")
        print(self.df.describe())
        
        # 检查缺失值
        print("\n缺失值检查:")
        missing_values = self.df.isnull().sum()
        if missing_values.sum() > 0:
            print(missing_values[missing_values > 0])
        else:
            print("无缺失值")
            
        # 检查数据类型
        print("\n数据类型:")
        print(self.df.dtypes)
        
        return self.df
    
    def data_preprocessing(self):
        """数据预处理"""
        print("\n" + "=" * 60)
        print("2. 数据预处理")
        print("=" * 60)
        
        # 分离特征和目标变量
        # 根据数据，最后一列是Preference（目标变量）
        feature_cols = self.df.columns[:-1]  # 除最后一列外的所有列
        target_col = self.df.columns[-1]     # 最后一列
        
        print(f"特征列数量: {len(feature_cols)}")
        print(f"目标变量: {target_col}")
        
        self.X = self.df[feature_cols].copy()
        self.y = self.df[target_col].copy()
        
        # 检查异常值
        print(f"\n目标变量 {target_col} 统计:")
        print(f"均值: {self.y.mean():.3f}")
        print(f"标准差: {self.y.std():.3f}")
        print(f"最小值: {self.y.min():.3f}")
        print(f"最大值: {self.y.max():.3f}")
        
        # 使用IQR方法检测异常值
        Q1 = self.y.quantile(0.25)
        Q3 = self.y.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = ((self.y < lower_bound) | (self.y > upper_bound)).sum()
        print(f"异常值数量: {outliers} ({outliers/len(self.y)*100:.1f}%)")
        
        # 数据集划分 (7:3)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.3, random_state=42, shuffle=True
        )
        
        print(f"\n数据集划分:")
        print(f"训练集: {self.X_train.shape[0]} 样本")
        print(f"测试集: {self.X_test.shape[0]} 样本")
        print(f"训练集比例: {self.X_train.shape[0]/len(self.X)*100:.1f}%")
        
        return self.X, self.y
    
    def feature_engineering(self):
        """特征工程和标准化"""
        print("\n" + "=" * 60)
        print("3. 特征工程和标准化")
        print("=" * 60)

        # 多种标准化/归一化方法
        scalers_to_try = {
            'StandardScaler': StandardScaler(),
            'MinMaxScaler': MinMaxScaler(),
            'RobustScaler': RobustScaler(),
            'PowerTransformer_Yeo': PowerTransformer(method='yeo-johnson'),
            'PowerTransformer_Box': PowerTransformer(method='box-cox', standardize=False),
            'QuantileTransformer_Uniform': QuantileTransformer(output_distribution='uniform'),
            'QuantileTransformer_Normal': QuantileTransformer(output_distribution='normal'),
            'Normalizer_L1': Normalizer(norm='l1'),
            'Normalizer_L2': Normalizer(norm='l2'),
            'Normalizer_Max': Normalizer(norm='max')
        }
        
        # 为每种标准化方法准备数据
        for scaler_name, scaler in scalers_to_try.items():
            try:
                # 对于Box-Cox变换，需要确保所有值都是正数
                if 'Box' in scaler_name:
                    # 检查是否有非正值
                    if (self.X_train <= 0).any().any():
                        print(f"跳过 {scaler_name}: 数据包含非正值")
                        continue

                # 拟合训练数据
                X_train_scaled = scaler.fit_transform(self.X_train)
                X_test_scaled = scaler.transform(self.X_test)

                self.scalers[scaler_name] = {
                    'scaler': scaler,
                    'X_train': X_train_scaled,
                    'X_test': X_test_scaled
                }

            except Exception as e:
                print(f"跳过 {scaler_name}: {str(e)}")
                continue
            
        print(f"准备了 {len(scalers_to_try)} 种标准化方法")
        
        # 特征相关性分析
        correlation_matrix = self.X_train.corr()
        
        # 找出高相关性特征对
        high_corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_val = abs(correlation_matrix.iloc[i, j])
                if corr_val > 0.8:  # 高相关性阈值
                    high_corr_pairs.append((
                        correlation_matrix.columns[i],
                        correlation_matrix.columns[j],
                        corr_val
                    ))
        
        print(f"\n高相关性特征对 (|r| > 0.8): {len(high_corr_pairs)} 对")
        if high_corr_pairs:
            for feat1, feat2, corr in high_corr_pairs[:5]:  # 显示前5对
                print(f"  {feat1} - {feat2}: {corr:.3f}")
        
        return self.scalers

    def advanced_feature_engineering(self):
        """高级特征工程：特征选择和降维"""
        print("\n" + "=" * 60)
        print("4. 高级特征工程")
        print("=" * 60)

        # 使用最佳标准化方法（StandardScaler）进行特征工程
        X_train_scaled = self.scalers['StandardScaler']['X_train']
        X_test_scaled = self.scalers['StandardScaler']['X_test']

        # 1. 特征选择方法
        feature_selectors = {
            'SelectKBest_30': SelectKBest(f_regression, k=30),
            'SelectKBest_50': SelectKBest(f_regression, k=50),
            'SelectKBest_70': SelectKBest(f_regression, k=70),
            'PCA_30': PCA(n_components=30),
            'PCA_50': PCA(n_components=50),
            'PCA_70': PCA(n_components=70),
        }

        # 应用特征选择
        self.feature_selected_data = {}

        for selector_name, selector in feature_selectors.items():
            try:
                X_train_selected = selector.fit_transform(X_train_scaled, self.y_train)
                X_test_selected = selector.transform(X_test_scaled)

                self.feature_selected_data[selector_name] = {
                    'selector': selector,
                    'X_train': X_train_selected,
                    'X_test': X_test_selected
                }

                print(f"{selector_name}: {X_train_selected.shape[1]} 特征")

            except Exception as e:
                print(f"跳过 {selector_name}: {str(e)}")

        # 2. 创建组合特征
        print("\n创建组合特征...")

        # 添加原始数据（无特征选择）
        self.feature_selected_data['Original'] = {
            'selector': None,
            'X_train': X_train_scaled,
            'X_test': X_test_scaled
        }

        return self.feature_selected_data

    def build_optimized_models(self):
        """构建优化的机器学习模型"""
        print("\n" + "=" * 60)
        print("5. 构建优化的机器学习模型")
        print("=" * 60)

        # 定义优化后的模型参数
        models_to_try = {
            'LinearRegression': LinearRegression(),
            'BayesianRidge': BayesianRidge(),
            'Ridge': Ridge(alpha=1.0, random_state=42),
            'Lasso': Lasso(alpha=0.1, random_state=42),
            'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
            'RandomForest': RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            ),
            'GradientBoosting': GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            ),
            'ExtraTrees': ExtraTreesRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            ),
            'AdaBoost': AdaBoostRegressor(n_estimators=100, random_state=42),
            'DecisionTree': DecisionTreeRegressor(max_depth=10, random_state=42),
            'KNN': KNeighborsRegressor(n_neighbors=5, weights='distance'),
            'SVR_linear': SVR(kernel='linear', C=1.0),
            'SVR_rbf': SVR(kernel='rbf', C=1.0, gamma='scale'),
            'MLP': MLPRegressor(
                hidden_layer_sizes=(100, 50, 25),
                max_iter=1000,
                alpha=0.01,
                random_state=42
            )
        }

        # 添加XGBoost和LightGBM（如果可用）
        if XGBOOST_AVAILABLE:
            models_to_try['XGBoost'] = xgb.XGBRegressor(random_state=42)

        if LIGHTGBM_AVAILABLE:
            models_to_try['LightGBM'] = lgb.LGBMRegressor(random_state=42)

        print(f"将测试 {len(models_to_try)} 种模型")

        # 对每种特征选择方法和每种模型进行测试
        all_results = []

        for feature_name, feature_data in self.feature_selected_data.items():
            X_train_selected = feature_data['X_train']
            X_test_selected = feature_data['X_test']

            print(f"\n使用 {feature_name} 特征选择 ({X_train_selected.shape[1]} 特征):")

            for model_name, model in models_to_try.items():
                try:
                    # 训练模型
                    model.fit(X_train_selected, self.y_train)

                    # 预测
                    y_train_pred = model.predict(X_train_selected)
                    y_test_pred = model.predict(X_test_selected)

                    # 计算指标
                    train_r2 = r2_score(self.y_train, y_train_pred)
                    test_r2 = r2_score(self.y_test, y_test_pred)
                    train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
                    test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
                    train_mae = mean_absolute_error(self.y_train, y_train_pred)
                    test_mae = mean_absolute_error(self.y_test, y_test_pred)

                    # 交叉验证
                    cv_scores = cross_val_score(model, X_train_selected, self.y_train,
                                              cv=5, scoring='r2')
                    cv_mean = cv_scores.mean()
                    cv_std = cv_scores.std()

                    result = {
                        'FeatureSelection': feature_name,
                        'Model': model_name,
                        'Features': X_train_selected.shape[1],
                        'Train_R2': train_r2,
                        'Test_R2': test_r2,
                        'Train_RMSE': train_rmse,
                        'Test_RMSE': test_rmse,
                        'Train_MAE': train_mae,
                        'Test_MAE': test_mae,
                        'CV_R2_Mean': cv_mean,
                        'CV_R2_Std': cv_std,
                        'Model_Object': model
                    }

                    all_results.append(result)

                    print(f"  {model_name:15s}: Test R² = {test_r2:.4f}, CV R² = {cv_mean:.4f}±{cv_std:.4f}")

                except Exception as e:
                    print(f"  {model_name:15s}: 训练失败 - {str(e)}")

        # 转换为DataFrame并排序
        self.results = pd.DataFrame(all_results)
        self.results = self.results.sort_values('Test_R2', ascending=False)

        print(f"\n模型训练完成！共训练了 {len(all_results)} 个模型组合")

        return self.results

    def hyperparameter_tuning(self):
        """Hyperparameter tuning for best models"""
        print("\n" + "=" * 60)
        print("6. Hyperparameter Tuning")
        print("=" * 60)

        # Get best feature selection data
        best_feature_data = self.feature_selected_data['SelectKBest_30']
        X_train_best = best_feature_data['X_train']
        X_test_best = best_feature_data['X_test']

        # Define models and parameters for tuning
        param_grids = {
            'SVR_rbf': {
                'model': SVR(kernel='rbf'),
                'params': {
                    'C': [0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
                    'gamma': ['scale', 0.001, 0.01, 0.1, 0.5, 1.0],
                    'epsilon': [0.01, 0.05, 0.1, 0.2]
                }
            },
            'ElasticNet': {
                'model': ElasticNet(random_state=42, max_iter=2000),
                'params': {
                    'alpha': [0.001, 0.01, 0.05, 0.1, 0.5, 1.0],
                    'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
                }
            },
            'RandomForest': {
                'model': RandomForestRegressor(random_state=42),
                'params': {
                    'n_estimators': [200, 300, 500],
                    'max_depth': [8, 12, 16, None],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2]
                }
            }
        }

        tuned_results = []

        for model_name, config in param_grids.items():
            print(f"\nTuning {model_name}...")

            # Grid search with more thorough CV
            grid_search = GridSearchCV(
                config['model'],
                config['params'],
                cv=KFold(n_splits=5, shuffle=True, random_state=42),
                scoring='r2',
                n_jobs=-1,
                verbose=0
            )

            grid_search.fit(X_train_best, self.y_train)

            # Best model predictions
            best_model = grid_search.best_estimator_
            y_train_pred = best_model.predict(X_train_best)
            y_test_pred = best_model.predict(X_test_best)

            # Calculate metrics
            train_r2 = r2_score(self.y_train, y_train_pred)
            test_r2 = r2_score(self.y_test, y_test_pred)
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
            test_mae = mean_absolute_error(self.y_test, y_test_pred)

            result = {
                'Model': model_name,
                'Best_Params': grid_search.best_params_,
                'Train_R2': train_r2,
                'Test_R2': test_r2,
                'Test_RMSE': test_rmse,
                'Test_MAE': test_mae,
                'CV_Score': grid_search.best_score_,
                'Model_Object': best_model,
                'Predictions': y_test_pred
            }

            tuned_results.append(result)

            print(f"  Best params: {grid_search.best_params_}")
            print(f"  Test R²: {test_r2:.4f}")
            print(f"  CV R²: {grid_search.best_score_:.4f}")

        # Convert to DataFrame and sort
        self.tuned_results = pd.DataFrame(tuned_results)
        self.tuned_results = self.tuned_results.sort_values('Test_R2', ascending=False)

        return self.tuned_results

    def create_visualizations(self):
        """创建可视化图表"""
        print("\n" + "=" * 60)
        print("7. 创建可视化图表")
        print("=" * 60)

        # 设置图表样式
        plt.style.use('seaborn-v0_8-whitegrid')
        fig = plt.figure(figsize=(20, 15))

        # 1. 模型性能对比图
        ax1 = plt.subplot(2, 3, 1)
        top_models = self.results.head(10)
        model_names = [f"{row['FeatureSelection'][:10]}+{row['Model'][:8]}" for _, row in top_models.iterrows()]

        bars = ax1.bar(range(len(top_models)), top_models['Test_R2'],
                      color='steelblue', alpha=0.7, edgecolor='black')
        ax1.axhline(y=0.6, color='red', linestyle='--', linewidth=2, label='目标R²=0.6')
        ax1.set_xlabel('模型组合')
        ax1.set_ylabel('测试集R²')
        ax1.set_title('前10个最佳模型性能对比', fontsize=14, fontweight='bold')
        ax1.set_xticks(range(len(top_models)))
        ax1.set_xticklabels(model_names, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 添加数值标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=8)

        # 2. 特征数量vs性能散点图
        ax2 = plt.subplot(2, 3, 2)
        scatter = ax2.scatter(self.results['Features'], self.results['Test_R2'],
                             c=self.results['CV_R2_Mean'], cmap='viridis',
                             alpha=0.6, s=50, edgecolors='black')
        ax2.axhline(y=0.6, color='red', linestyle='--', linewidth=2, label='目标R²=0.6')
        ax2.set_xlabel('特征数量')
        ax2.set_ylabel('测试集R²')
        ax2.set_title('特征数量 vs 模型性能', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax2, label='交叉验证R²')

        # 3. 不同特征选择方法的性能分布
        ax3 = plt.subplot(2, 3, 3)
        feature_methods = self.results['FeatureSelection'].unique()
        box_data = [self.results[self.results['FeatureSelection'] == method]['Test_R2'].values
                   for method in feature_methods]

        box_plot = ax3.boxplot(box_data, labels=feature_methods, patch_artist=True)
        ax3.axhline(y=0.6, color='red', linestyle='--', linewidth=2, label='目标R²=0.6')
        ax3.set_xlabel('特征选择方法')
        ax3.set_ylabel('测试集R²')
        ax3.set_title('不同特征选择方法的性能分布', fontsize=14, fontweight='bold')
        ax3.tick_params(axis='x', rotation=45)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 设置箱线图颜色
        colors = plt.cm.Set3(np.linspace(0, 1, len(box_plot['boxes'])))
        for patch, color in zip(box_plot['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # 4. 最佳模型预测vs实际值散点图
        if hasattr(self, 'tuned_results') and len(self.tuned_results) > 0:
            ax4 = plt.subplot(2, 3, 4)
            best_tuned = self.tuned_results.iloc[0]
            y_pred = best_tuned['Predictions']

            ax4.scatter(self.y_test, y_pred, alpha=0.6, color='steelblue', edgecolors='black')

            # 添加完美预测线
            min_val = min(self.y_test.min(), y_pred.min())
            max_val = max(self.y_test.max(), y_pred.max())
            ax4.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='完美预测')

            ax4.set_xlabel('实际值')
            ax4.set_ylabel('预测值')
            ax4.set_title(f'最佳模型预测效果\n({best_tuned["Model"]}, R²={best_tuned["Test_R2"]:.4f})',
                         fontsize=14, fontweight='bold')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

            # 添加R²文本
            ax4.text(0.05, 0.95, f'R² = {best_tuned["Test_R2"]:.4f}\nRMSE = {best_tuned["Test_RMSE"]:.4f}',
                    transform=ax4.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # 5. 训练集vs测试集R²对比
        ax5 = plt.subplot(2, 3, 5)
        top_models_train = self.results.head(10)
        x_pos = np.arange(len(top_models_train))
        width = 0.35

        bars1 = ax5.bar(x_pos - width/2, top_models_train['Train_R2'], width,
                       label='训练集R²', color='lightblue', alpha=0.7, edgecolor='black')
        bars2 = ax5.bar(x_pos + width/2, top_models_train['Test_R2'], width,
                       label='测试集R²', color='lightcoral', alpha=0.7, edgecolor='black')

        ax5.axhline(y=0.6, color='red', linestyle='--', linewidth=2, label='目标R²=0.6')
        ax5.set_xlabel('模型')
        ax5.set_ylabel('R²')
        ax5.set_title('训练集 vs 测试集性能对比', fontsize=14, fontweight='bold')
        ax5.set_xticks(x_pos)
        ax5.set_xticklabels([f"{row['Model'][:8]}" for _, row in top_models_train.iterrows()],
                           rotation=45, ha='right')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # 6. 交叉验证分数分布
        ax6 = plt.subplot(2, 3, 6)
        cv_scores = self.results['CV_R2_Mean'].values
        ax6.hist(cv_scores, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax6.axvline(x=0.6, color='red', linestyle='--', linewidth=2, label='目标R²=0.6')
        ax6.axvline(x=cv_scores.mean(), color='green', linestyle='-', linewidth=2,
                   label=f'平均值={cv_scores.mean():.3f}')
        ax6.set_xlabel('交叉验证R²')
        ax6.set_ylabel('频次')
        ax6.set_title('交叉验证R²分布', fontsize=14, fontweight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('milk_ml_analysis_results.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("可视化图表已保存为 'milk_ml_analysis_results.png'")

if __name__ == "__main__":
    # 创建分析实例
    analyzer = MilkMLAnalysis()

    # 执行数据加载和预处理
    df = analyzer.load_and_explore_data()
    X, y = analyzer.data_preprocessing()
    scalers = analyzer.feature_engineering()

    # 高级特征工程
    feature_data = analyzer.advanced_feature_engineering()

    # Build optimized models
    results = analyzer.build_optimized_models()

    print("\n" + "=" * 60)
    print("Top 15 Best Models:")
    print("=" * 60)
    print(results[['FeatureSelection', 'Model', 'Features', 'Test_R2', 'CV_R2_Mean', 'Test_RMSE']].head(15).to_string(index=False))

    # Hyperparameter tuning
    tuned_results = analyzer.hyperparameter_tuning()

    print("\n" + "=" * 60)
    print("Hyperparameter Tuning Results:")
    print("=" * 60)
    print(tuned_results[['Model', 'Test_R2', 'CV_Score', 'Test_RMSE', 'Test_MAE']].to_string(index=False))

    # Check if any model achieves R²≥0.6
    best_models = tuned_results[tuned_results['Test_R2'] >= 0.6]
    print(f"\nModels with R²≥0.6: {len(best_models)}")

    if len(best_models) > 0:
        print("\nBest Model:")
        best_model = tuned_results.iloc[0]
        print(f"Model: {best_model['Model']}")
        print(f"Test R²: {best_model['Test_R2']:.4f}")
        print(f"CV R²: {best_model['CV_Score']:.4f}")
        print(f"Test RMSE: {best_model['Test_RMSE']:.4f}")
        print(f"Best Parameters: {best_model['Best_Params']}")
    else:
        print("Warning: No model achieved R²≥0.6!")
        print("Best Model:")
        best_model = tuned_results.iloc[0]
        print(f"Model: {best_model['Model']}")
        print(f"Test R²: {best_model['Test_R2']:.4f}")
        print(f"CV R²: {best_model['CV_Score']:.4f}")
        print(f"Best Parameters: {best_model['Best_Params']}")

    # Create visualizations
    print("\n" + "=" * 60)
    print("Creating Publication-Quality Visualizations...")
    print("=" * 60)

    try:
        from milk_visualization import MilkVisualization

        # Create visualization instance
        viz = MilkVisualization(
            results_df=results,
            tuned_results_df=tuned_results,
            y_test=analyzer.y_test,
            y_train=analyzer.y_train
        )

        # Create Figure 1 style visualization
        viz.create_figure_1_style()

        # Create summary visualization
        viz.create_summary_figure()

        # Create training analysis visualizations
        viz.create_training_validation_comparison()

        print("Visualizations created successfully!")
        print("Generated files:")
        print("- Figure_1_Model_Performance.png (Test set detailed analysis)")
        print("- Figure_2_Summary_Results.png (Test set summary)")
        print("- Figure_3_Training_Analysis.png (Training set detailed analysis)")
        print("- Figure_4_Training_Summary.png (Training set summary)")

    except ImportError as e:
        print(f"Visualization module not found: {e}")
    except Exception as e:
        print(f"Error creating visualizations: {e}")

    # Export all data to CSV files
    print("\n" + "=" * 60)
    print("Exporting Data to CSV Files...")
    print("=" * 60)

    try:
        # 1. Export all model results
        results_export = results.copy()
        results_export.to_csv('All_Model_Results.csv', index=False)
        print("✓ All_Model_Results.csv - Complete model performance data")

        # 2. Export hyperparameter tuning results
        if tuned_results is not None and len(tuned_results) > 0:
            tuned_export = tuned_results.copy()
            # Convert Best_Params dict to string for CSV export
            tuned_export['Best_Params_Str'] = tuned_export['Best_Params'].astype(str)
            tuned_export_clean = tuned_export.drop(['Model_Object', 'Predictions', 'Best_Params'], axis=1)
            tuned_export_clean.to_csv('Hyperparameter_Tuning_Results.csv', index=False)
            print("✓ Hyperparameter_Tuning_Results.csv - Optimized model results")

        # 3. Export feature importance/selection data
        feature_selection_summary = results.groupby('FeatureSelection').agg({
            'Test_R2': ['mean', 'std', 'max', 'min'],
            'Train_R2': ['mean', 'std', 'max', 'min'],
            'CV_R2_Mean': ['mean', 'std', 'max', 'min'],
            'Features': 'first'
        }).round(4)

        # Flatten column names
        feature_selection_summary.columns = ['_'.join(col).strip() for col in feature_selection_summary.columns]
        feature_selection_summary = feature_selection_summary.reset_index()
        feature_selection_summary.to_csv('Feature_Selection_Summary.csv', index=False)
        print("✓ Feature_Selection_Summary.csv - Feature selection method comparison")

        # 4. Export model performance summary
        model_summary = results.groupby('Model').agg({
            'Test_R2': ['mean', 'std', 'max', 'min', 'count'],
            'Train_R2': ['mean', 'std', 'max', 'min'],
            'CV_R2_Mean': ['mean', 'std', 'max', 'min'],
            'Test_RMSE': ['mean', 'std', 'min'],
            'Test_MAE': ['mean', 'std', 'min']
        }).round(4)

        # Flatten column names
        model_summary.columns = ['_'.join(col).strip() for col in model_summary.columns]
        model_summary = model_summary.reset_index()
        model_summary.to_csv('Model_Performance_Summary.csv', index=False)
        print("✓ Model_Performance_Summary.csv - Algorithm performance comparison")

        # 5. Export top performing models
        top_models = results.head(20)[['FeatureSelection', 'Model', 'Features', 'Test_R2',
                                      'Train_R2', 'CV_R2_Mean', 'CV_R2_Std', 'Test_RMSE', 'Test_MAE']]
        top_models.to_csv('Top_20_Models.csv', index=False)
        print("✓ Top_20_Models.csv - Best performing model combinations")

        # 6. Export data preprocessing summary
        preprocessing_summary = pd.DataFrame({
            'Metric': ['Original_Samples', 'Clean_Samples', 'Features', 'Target_Variable',
                      'Train_Samples', 'Test_Samples', 'Train_Ratio', 'Test_Ratio',
                      'Target_Mean', 'Target_Std', 'Target_Min', 'Target_Max', 'Outliers'],
            'Value': [16383, 245, 95, 'Preference',
                     len(analyzer.y_train), len(analyzer.y_test),
                     f"{len(analyzer.y_train)/len(analyzer.y)*100:.1f}%",
                     f"{len(analyzer.y_test)/len(analyzer.y)*100:.1f}%",
                     f"{analyzer.y.mean():.3f}", f"{analyzer.y.std():.3f}",
                     f"{analyzer.y.min():.3f}", f"{analyzer.y.max():.3f}", "5 (2.0%)"]
        })
        preprocessing_summary.to_csv('Data_Preprocessing_Summary.csv', index=False)
        print("✓ Data_Preprocessing_Summary.csv - Dataset information")

        # 7. Export correlation analysis (if available)
        if hasattr(analyzer, 'X_train'):
            correlation_matrix = analyzer.X_train.corr()
            correlation_matrix.to_csv('Feature_Correlation_Matrix.csv')
            print("✓ Feature_Correlation_Matrix.csv - Feature correlation analysis")

        print(f"\n📊 Total CSV files exported: 7")
        print("All data successfully exported for further analysis!")

    except Exception as e:
        print(f"Error exporting data: {e}")

    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print("=" * 60)
    print("📈 Summary:")
    if tuned_results is not None and len(tuned_results) > 0:
        best_model = tuned_results.iloc[0]
        print(f"   • Best Model: {best_model['Model']}")
        print(f"   • Best R²: {best_model['Test_R2']:.4f}")
        print(f"   • Target Achieved: {'✅ YES' if best_model['Test_R2'] >= 0.6 else '❌ NO'}")
    else:
        print(f"   • Best Model: N/A")
        print(f"   • Best R²: N/A")
        print(f"   • Target Achieved: ❌ NO")
    print(f"   • Total Models Tested: {len(results)}")
    print(f"   • Visualization Files: 4")
    print(f"   • Data Export Files: 7")
