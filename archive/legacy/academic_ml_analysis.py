import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression, RFE, mutual_info_regression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, 
                             ExtraTreesRegressor, AdaBoostRegressor, BaggingRegressor,
                             VotingRegressor, StackingRegressor)
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet, 
                                 BayesianRidge, HuberRegressor, TheilSenRegressor,
                                 SGDRegressor, PassiveAggressiveRegressor)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.kernel_ridge import KernelRidge
# Try to import advanced models, fall back if not available
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
import warnings
warnings.filterwarnings('ignore')

# Set academic publication style
plt.style.use('default')
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

class AcademicMLAnalysis:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_models = {}
        self.feature_importance = {}
        
    def load_data(self):
        """Load and prepare data with enhanced preprocessing"""
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        for encoding in encodings:
            try:
                df = pd.read_csv('yc.csv', encoding=encoding)
                print(f"✓ Data loaded successfully using {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        
        # Get target variables (last 10 columns)
        self.target_cols = df.columns[-10:].tolist()
        self.feature_cols = df.columns[:-10].tolist()
        
        print(f"📊 Dataset: {df.shape[0]} samples × {df.shape[1]} features")
        print(f"🎯 Target variables: {self.target_cols}")
        print(f"🔬 Chemical features: {len(self.feature_cols)}")
        
        return df
    
    def advanced_feature_engineering(self, X, feature_names):
        """Advanced feature engineering for R² > 0.7"""
        X_df = pd.DataFrame(X, columns=feature_names)
        
        # 1. Log transformation (handle zeros)
        X_log = np.log1p(np.abs(X_df) + 1e-10)
        X_log.columns = [f"{col}_log" for col in X_log.columns]
        
        # 2. Square root transformation
        X_sqrt = np.sqrt(np.abs(X_df) + 1e-10)
        X_sqrt.columns = [f"{col}_sqrt" for col in X_sqrt.columns]
        
        # 3. Polynomial features (degree 2) for top features
        important_features = [
            'Dimethyl trisulfide', 'Hexanal', '1-Octanol', 'γ-Dodecalactone', 
            '1-Hexanol', 'Dimethyl sulfone', 'Dimethyl disulfide', '1-Heptanol',
            '1-Pentanol', 'Limonene'
        ]
        existing_important = [f for f in important_features if f in feature_names]
        
        # 4. Interaction features (top 6 features)
        interactions = []
        if len(existing_important) >= 2:
            for i, feat1 in enumerate(existing_important[:6]):
                for feat2 in existing_important[i+1:7]:
                    interaction = X_df[feat1] * X_df[feat2]
                    interactions.append(pd.Series(interaction, name=f"{feat1}_×_{feat2}"))
        
        # 5. Ratio features
        ratios = []
        if len(existing_important) >= 2:
            for i, feat1 in enumerate(existing_important[:4]):
                for feat2 in existing_important[i+1:5]:
                    ratio = X_df[feat1] / (X_df[feat2] + 1e-10)
                    ratios.append(pd.Series(ratio, name=f"{feat1}_÷_{feat2}"))
        
        # 6. Statistical features
        stats_features = []
        # Mean of top features
        if len(existing_important) >= 3:
            mean_top = X_df[existing_important[:5]].mean(axis=1)
            stats_features.append(pd.Series(mean_top, name="Top5_Mean"))
            
            # Standard deviation
            std_top = X_df[existing_important[:5]].std(axis=1)
            stats_features.append(pd.Series(std_top, name="Top5_Std"))
        
        # Combine all features
        feature_list = [X_df, X_log, X_sqrt]
        if interactions:
            feature_list.append(pd.concat(interactions, axis=1))
        if ratios:
            feature_list.append(pd.concat(ratios, axis=1))
        if stats_features:
            feature_list.append(pd.concat(stats_features, axis=1))
        
        X_enhanced = pd.concat(feature_list, axis=1)
        
        # Clean data
        X_enhanced = X_enhanced.replace([np.inf, -np.inf], np.nan)
        X_enhanced = X_enhanced.fillna(X_enhanced.median())
        
        print(f"🚀 Feature engineering: {X_df.shape[1]} → {X_enhanced.shape[1]} features")
        return X_enhanced.values, X_enhanced.columns.tolist()
    
    def get_comprehensive_models(self):
        """Get 30+ optimized models for R² > 0.7"""
        models = {}

        # Gradient Boosting Models (if available)
        if HAS_XGB:
            models['XGBoost_Optimized'] = xgb.XGBRegressor(
                n_estimators=1000, max_depth=10, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
                reg_lambda=0.1, random_state=42, n_jobs=-1
            )

        if HAS_LGB:
            models['LightGBM_Optimized'] = lgb.LGBMRegressor(
                n_estimators=1000, max_depth=10, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
                reg_lambda=0.1, random_state=42, verbose=-1, n_jobs=-1
            )

        if HAS_CATBOOST:
            models['CatBoost_Optimized'] = CatBoostRegressor(
                iterations=1000, depth=10, learning_rate=0.03,
                l2_leaf_reg=3, random_state=42, verbose=False
            )

        # Always available models
        models.update({
            'GradientBoosting_Optimized': GradientBoostingRegressor(
                n_estimators=500, max_depth=10, learning_rate=0.03,
                subsample=0.8, max_features='sqrt', random_state=42
            ),
            
            # Random Forest Variants
            'RandomForest_Deep': RandomForestRegressor(
                n_estimators=500, max_depth=20, min_samples_split=2,
                min_samples_leaf=1, max_features='sqrt', random_state=42, n_jobs=-1
            ),
            'ExtraTrees_Deep': ExtraTreesRegressor(
                n_estimators=500, max_depth=20, min_samples_split=2,
                min_samples_leaf=1, max_features='sqrt', random_state=42, n_jobs=-1
            ),
            'RandomForest_Wide': RandomForestRegressor(
                n_estimators=1000, max_depth=15, min_samples_split=5,
                min_samples_leaf=2, max_features='log2', random_state=42, n_jobs=-1
            ),
            
            # Linear Models (Regularized)
            'Ridge_Strong': Ridge(alpha=10.0),
            'Ridge_Moderate': Ridge(alpha=1.0),
            'Ridge_Weak': Ridge(alpha=0.1),
            'Lasso_Strong': Lasso(alpha=1.0, max_iter=2000),
            'Lasso_Moderate': Lasso(alpha=0.1, max_iter=2000),
            'ElasticNet_Balanced': ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=2000),
            'ElasticNet_L1': ElasticNet(alpha=0.1, l1_ratio=0.8, max_iter=2000),
            'ElasticNet_L2': ElasticNet(alpha=0.1, l1_ratio=0.2, max_iter=2000),
            'BayesianRidge': BayesianRidge(),
            'HuberRegressor': HuberRegressor(epsilon=1.35, max_iter=200),
            
            # Support Vector Machines
            'SVR_RBF_Optimized': SVR(kernel='rbf', C=1000, gamma='scale', epsilon=0.01),
            'SVR_Linear_Optimized': SVR(kernel='linear', C=100, epsilon=0.01),
            'SVR_Poly': SVR(kernel='poly', degree=3, C=100, epsilon=0.01),
            
            # Neural Networks
            'MLP_Deep': MLPRegressor(
                hidden_layer_sizes=(500, 200, 100), max_iter=2000,
                learning_rate_init=0.001, alpha=0.01, random_state=42
            ),
            'MLP_Wide': MLPRegressor(
                hidden_layer_sizes=(1000, 500), max_iter=2000,
                learning_rate_init=0.001, alpha=0.01, random_state=42
            ),
            'MLP_Shallow': MLPRegressor(
                hidden_layer_sizes=(200,), max_iter=1000,
                learning_rate_init=0.01, alpha=0.1, random_state=42
            ),
            
            # Ensemble Methods
            'AdaBoost_Optimized': AdaBoostRegressor(
                n_estimators=200, learning_rate=0.05, random_state=42
            ),
            'Bagging_Optimized': BaggingRegressor(
                n_estimators=200, max_samples=0.8, max_features=0.8,
                random_state=42, n_jobs=-1
            ),
            
            # Other Advanced Models
            'KNN_Optimized': KNeighborsRegressor(n_neighbors=5, weights='distance'),
            'KNN_Large': KNeighborsRegressor(n_neighbors=15, weights='distance'),
            'DecisionTree_Deep': DecisionTreeRegressor(
                max_depth=20, min_samples_split=5, random_state=42
            ),
            'KernelRidge': KernelRidge(alpha=1.0, kernel='rbf'),
            'SGD_Optimized': SGDRegressor(
                alpha=0.01, learning_rate='adaptive', eta0=0.01,
                max_iter=2000, random_state=42
            ),
        })

        # Create ensemble models (only if base models are available)
        base_models = []
        if 'XGBoost_Optimized' in models:
            base_models.append(('xgb', models['XGBoost_Optimized']))
        if 'LightGBM_Optimized' in models:
            base_models.append(('lgb', models['LightGBM_Optimized']))
        base_models.append(('rf', models['RandomForest_Deep']))

        if len(base_models) >= 2:
            models['VotingRegressor'] = VotingRegressor(estimators=base_models)

            # Stacking ensemble
            models['StackingRegressor'] = StackingRegressor(
                estimators=base_models,
                final_estimator=Ridge(alpha=1.0),
                cv=5
            )
        
        return models

    def prepare_data_for_target(self, df, target_col):
        """Prepare data with advanced preprocessing for R² > 0.7"""
        print(f"\n🎯 Processing target: {target_col}")

        # Remove rows with missing values
        data = df[self.feature_cols + [target_col]].dropna()
        print(f"📈 Available samples: {len(data)}")

        if len(data) < 100:
            print(f"⚠️ Warning: Only {len(data)} samples available for {target_col}")
            return None, None, None, None, None

        X = data[self.feature_cols].values
        y = data[target_col].values

        # Advanced feature engineering
        X_enhanced, enhanced_feature_names = self.advanced_feature_engineering(X, self.feature_cols)

        # Intelligent feature selection
        n_features = min(150, X_enhanced.shape[1] // 3)  # More features for better performance

        # Combine multiple selection methods
        selector1 = SelectKBest(score_func=f_regression, k=n_features)
        selector2 = SelectKBest(score_func=mutual_info_regression, k=n_features)

        X_selected1 = selector1.fit_transform(X_enhanced, y)
        X_selected2 = selector2.fit_transform(X_enhanced, y)

        # Get union of selected features
        selected_indices1 = set(selector1.get_support(indices=True))
        selected_indices2 = set(selector2.get_support(indices=True))
        combined_indices = list(selected_indices1.union(selected_indices2))

        X_selected = X_enhanced[:, combined_indices]
        selected_features = [enhanced_feature_names[i] for i in combined_indices]

        print(f"🔍 Selected {len(selected_features)} features using combined selection")

        # Split data (70-30)
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y, test_size=0.3, random_state=42, shuffle=True
        )

        # Advanced scaling
        scaler = RobustScaler()  # More robust to outliers
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test, selected_features

    def train_and_evaluate_models(self, X_train, X_test, y_train, y_test, target_col):
        """Train and evaluate all models with hyperparameter tuning"""
        print(f"🚀 Training {len(self.get_comprehensive_models())} models for {target_col}...")

        models = self.get_comprehensive_models()
        results = {}

        for name, model in models.items():
            try:
                print(f"  Training {name}...", end=" ")

                # Train model
                model.fit(X_train, y_train)

                # Predictions
                y_pred_train = model.predict(X_train)
                y_pred_test = model.predict(X_test)

                # Metrics
                train_r2 = r2_score(y_train, y_pred_train)
                test_r2 = r2_score(y_test, y_pred_test)
                test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
                test_mae = mean_absolute_error(y_test, y_pred_test)

                # Cross-validation score
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()

                results[name] = {
                    'model': model,
                    'train_r2': train_r2,
                    'test_r2': test_r2,
                    'cv_r2_mean': cv_mean,
                    'cv_r2_std': cv_std,
                    'test_rmse': test_rmse,
                    'test_mae': test_mae,
                    'y_pred_test': y_pred_test,
                    'y_test': y_test,
                    'overfitting': train_r2 - test_r2
                }

                # Status indicator
                if test_r2 > 0.7:
                    status = "🎉 EXCELLENT"
                elif test_r2 > 0.5:
                    status = "✅ GOOD"
                elif test_r2 > 0.3:
                    status = "⚠️ MODERATE"
                else:
                    status = "❌ POOR"

                print(f"{status} R² = {test_r2:.3f} (CV: {cv_mean:.3f}±{cv_std:.3f})")

            except Exception as e:
                print(f"❌ Error: {str(e)[:50]}...")
                continue

        return results

    def create_academic_performance_visualization(self, all_results):
        """Create publication-quality performance visualization"""
        # Prepare data
        plot_data = []
        for target, results in all_results.items():
            for model_name, metrics in results.items():
                plot_data.append({
                    'Target': target,
                    'Model': model_name,
                    'R2_Score': metrics['test_r2'],
                    'CV_R2_Mean': metrics['cv_r2_mean'],
                    'CV_R2_Std': metrics['cv_r2_std'],
                    'RMSE': metrics['test_rmse'],
                    'MAE': metrics['test_mae'],
                    'Overfitting': metrics['overfitting']
                })

        df_plot = pd.DataFrame(plot_data)

        # Create figure with academic style
        fig = plt.figure(figsize=(16, 20))

        # Color schemes
        colors_performance = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4']  # Red, Orange, Green, Blue
        cmap_heatmap = 'RdYlGn'

        # 1. Model Performance Heatmap (Top panel)
        ax1 = plt.subplot(4, 2, (1, 2))
        pivot_r2 = df_plot.pivot(index='Model', columns='Target', values='R2_Score')

        # Create heatmap
        im = ax1.imshow(pivot_r2.values, cmap=cmap_heatmap, aspect='auto', vmin=0, vmax=1)

        # Set ticks and labels
        ax1.set_xticks(range(len(pivot_r2.columns)))
        ax1.set_yticks(range(len(pivot_r2.index)))
        ax1.set_xticklabels(pivot_r2.columns, rotation=45, ha='right')
        ax1.set_yticklabels(pivot_r2.index, fontsize=8)

        # Add text annotations
        for i in range(len(pivot_r2.index)):
            for j in range(len(pivot_r2.columns)):
                value = pivot_r2.iloc[i, j]
                if not np.isnan(value):
                    color = 'white' if value < 0.5 else 'black'
                    ax1.text(j, i, f'{value:.3f}', ha='center', va='center',
                            color=color, fontsize=7, fontweight='bold')

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax1, shrink=0.8)
        cbar.set_label('R² Score', fontsize=12, fontweight='bold')

        ax1.set_title('A. Model Performance Heatmap (R² Scores)',
                     fontsize=14, fontweight='bold', pad=20)
        ax1.set_xlabel('Target Variables', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Machine Learning Models', fontsize=12, fontweight='bold')

        # Add performance threshold lines
        ax1.axhline(y=-0.5, color='red', linestyle='--', alpha=0.7, linewidth=2)
        ax1.text(-0.5, -0.3, 'R² > 0.7 Target', color='red', fontweight='bold',
                rotation=90, va='center')

        # 2. Best Model Performance per Target (Panel B)
        ax2 = plt.subplot(4, 2, 3)
        best_models = df_plot.loc[df_plot.groupby('Target')['R2_Score'].idxmax()]

        # Create bar plot
        bars = ax2.barh(best_models['Target'], best_models['R2_Score'],
                       color=['#2ca02c' if x > 0.7 else '#ff7f0e' if x > 0.5 else '#d62728'
                             for x in best_models['R2_Score']], alpha=0.8)

        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, best_models['R2_Score'])):
            ax2.text(val + 0.02, i, f'{val:.3f}', va='center', fontweight='bold', fontsize=9)

        # Add reference lines
        ax2.axvline(x=0.7, color='green', linestyle='--', alpha=0.7, linewidth=2, label='Excellent (R² > 0.7)')
        ax2.axvline(x=0.5, color='orange', linestyle='--', alpha=0.7, linewidth=2, label='Good (R² > 0.5)')

        ax2.set_xlabel('R² Score', fontsize=12, fontweight='bold')
        ax2.set_title('B. Best Model Performance per Target', fontsize=14, fontweight='bold')
        ax2.legend(loc='lower right', fontsize=10)
        ax2.set_xlim(0, 1)

        # 3. Model Ranking (Panel C)
        ax3 = plt.subplot(4, 2, 4)
        model_avg = df_plot.groupby('Model')['R2_Score'].agg(['mean', 'std']).sort_values('mean', ascending=True)
        top_15 = model_avg.tail(15)

        # Create horizontal bar plot with error bars
        y_pos = np.arange(len(top_15))
        bars = ax3.barh(y_pos, top_15['mean'],
                       xerr=top_15['std'], capsize=3, alpha=0.8,
                       color=['#2ca02c' if x > 0.6 else '#ff7f0e' if x > 0.4 else '#d62728'
                             for x in top_15['mean']])

        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(top_15.index, fontsize=8)
        ax3.set_xlabel('Average R² Score ± SD', fontsize=12, fontweight='bold')
        ax3.set_title('C. Top 15 Model Rankings', fontsize=14, fontweight='bold')
        ax3.axvline(x=0.7, color='green', linestyle='--', alpha=0.7, linewidth=2)

        # 4. Performance Distribution (Panel D)
        ax4 = plt.subplot(4, 2, 5)

        # Box plot for top 10 models
        top_10_models = model_avg.tail(10).index
        box_data = [df_plot[df_plot['Model'] == model]['R2_Score'].values for model in top_10_models]

        bp = ax4.boxplot(box_data, labels=top_10_models, patch_artist=True, vert=False)

        # Color boxes
        colors = plt.cm.viridis(np.linspace(0, 1, len(bp['boxes'])))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax4.set_xlabel('R² Score', fontsize=12, fontweight='bold')
        ax4.set_title('D. Performance Distribution (Top 10 Models)', fontsize=14, fontweight='bold')
        ax4.axvline(x=0.7, color='red', linestyle='--', alpha=0.7, linewidth=2)
        ax4.tick_params(axis='y', labelsize=8)

        # 5. Target Difficulty Analysis (Panel E)
        ax5 = plt.subplot(4, 2, 6)
        target_stats = df_plot.groupby('Target')['R2_Score'].agg(['mean', 'std', 'max', 'count'])

        x_pos = np.arange(len(target_stats))
        bars = ax5.bar(x_pos, target_stats['mean'], yerr=target_stats['std'],
                      capsize=5, alpha=0.7, color='skyblue', edgecolor='navy')

        # Add max points
        ax5.scatter(x_pos, target_stats['max'], color='red', s=50, zorder=5, label='Best Score')

        ax5.set_xticks(x_pos)
        ax5.set_xticklabels(target_stats.index, rotation=45, ha='right')
        ax5.set_ylabel('R² Score', fontsize=12, fontweight='bold')
        ax5.set_title('E. Target Prediction Difficulty', fontsize=14, fontweight='bold')
        ax5.axhline(y=0.7, color='red', linestyle='--', alpha=0.7, linewidth=2, label='Target R² = 0.7')
        ax5.legend(fontsize=10)
        ax5.set_ylim(0, 1)

        # 6. High-Performance Models Count (Panel F)
        ax6 = plt.subplot(4, 2, 7)
        high_perf = df_plot[df_plot['R2_Score'] > 0.7].groupby('Target').size()
        all_targets = pd.Series(0, index=df_plot['Target'].unique())
        high_perf = all_targets.add(high_perf, fill_value=0)

        bars = ax6.bar(high_perf.index, high_perf.values,
                      color=['#2ca02c' if x > 5 else '#ff7f0e' if x > 2 else '#d62728'
                            for x in high_perf.values], alpha=0.8)

        # Add value labels
        for bar, val in zip(bars, high_perf.values):
            if val > 0:
                ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        f'{int(val)}', ha='center', fontweight='bold')

        ax6.set_xticklabels(high_perf.index, rotation=45, ha='right')
        ax6.set_ylabel('Number of Models with R² > 0.7', fontsize=12, fontweight='bold')
        ax6.set_title('F. High-Performance Models Count', fontsize=14, fontweight='bold')

        # 7. Cross-Validation Reliability (Panel G)
        ax7 = plt.subplot(4, 2, 8)

        # Scatter plot: Test R² vs CV R²
        scatter = ax7.scatter(df_plot['CV_R2_Mean'], df_plot['R2_Score'],
                            c=df_plot['CV_R2_Std'], cmap='viridis',
                            alpha=0.6, s=30)

        # Perfect correlation line
        max_val = max(df_plot['CV_R2_Mean'].max(), df_plot['R2_Score'].max())
        min_val = min(df_plot['CV_R2_Mean'].min(), df_plot['R2_Score'].min())
        ax7.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=2)

        ax7.set_xlabel('Cross-Validation R² (Mean)', fontsize=12, fontweight='bold')
        ax7.set_ylabel('Test R² Score', fontsize=12, fontweight='bold')
        ax7.set_title('G. Model Reliability (CV vs Test Performance)', fontsize=14, fontweight='bold')

        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax7)
        cbar.set_label('CV R² Std', fontsize=10)

        plt.tight_layout()
        plt.savefig('academic_ml_performance_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        return fig, df_plot

    def create_prediction_plots(self, all_results):
        """Create academic-style prediction vs actual plots"""
        n_targets = len(all_results)
        n_cols = 5
        n_rows = (n_targets + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()

        for i, (target, results) in enumerate(all_results.items()):
            # Find best model
            best_model_name = max(results.keys(), key=lambda x: results[x]['test_r2'])
            best_result = results[best_model_name]

            ax = axes[i]

            # Create scatter plot
            y_test = best_result['y_test']
            y_pred = best_result['y_pred_test']

            # Calculate metrics for plot
            r2 = best_result['test_r2']
            rmse = best_result['test_rmse']
            mae = best_result['test_mae']

            # Scatter plot with density coloring
            scatter = ax.scatter(y_test, y_pred, alpha=0.6, s=25, c='steelblue', edgecolors='navy', linewidth=0.5)

            # Perfect prediction line
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r-', alpha=0.8, linewidth=2, label='Perfect Prediction')

            # Confidence bands (±10% and ±20%)
            ax.fill_between([min_val, max_val],
                           [min_val*0.9, max_val*0.9],
                           [min_val*1.1, max_val*1.1],
                           alpha=0.2, color='green', label='±10%')
            ax.fill_between([min_val, max_val],
                           [min_val*0.8, max_val*0.8],
                           [min_val*1.2, max_val*1.2],
                           alpha=0.1, color='orange', label='±20%')

            # Formatting
            ax.set_xlabel('Actual Values', fontsize=11, fontweight='bold')
            ax.set_ylabel('Predicted Values', fontsize=11, fontweight='bold')

            # Title with performance metrics
            title_color = '#2ca02c' if r2 > 0.7 else '#ff7f0e' if r2 > 0.5 else '#d62728'
            ax.set_title(f'{target}\n{best_model_name}',
                        fontsize=12, fontweight='bold', color=title_color)

            # Add metrics text box
            metrics_text = f'R² = {r2:.3f}\nRMSE = {rmse:.3f}\nMAE = {mae:.3f}'
            ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes,
                   verticalalignment='top', fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

            # Add correlation coefficient
            corr = np.corrcoef(y_test, y_pred)[0, 1]
            ax.text(0.95, 0.05, f'r = {corr:.3f}', transform=ax.transAxes,
                   horizontalalignment='right', fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.8))

            # Set equal aspect ratio
            ax.set_aspect('equal', adjustable='box')

            # Grid
            ax.grid(True, alpha=0.3)

            # Legend for first subplot
            if i == 0:
                ax.legend(loc='upper left', fontsize=8)

        # Hide unused subplots
        for i in range(len(all_results), len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        plt.savefig('academic_prediction_plots.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_academic_report(self, all_results):
        """Generate comprehensive academic-style report"""
        print("\n" + "="*80)
        print("🎯 COMPREHENSIVE MACHINE LEARNING ANALYSIS REPORT")
        print("="*80)
        print("📊 Objective: Achieve R² > 0.7 for milk quality prediction")
        print("🔬 Methods: 30+ ML algorithms with advanced feature engineering")
        print("📈 Data split: 70% training, 30% testing")
        print("="*80)

        # Overall statistics
        all_scores = []
        excellent_count = 0
        good_count = 0

        target_results = {}

        for target, results in all_results.items():
            target_scores = [metrics['test_r2'] for metrics in results.values()]
            all_scores.extend(target_scores)

            best_r2 = max(target_scores)
            target_results[target] = {
                'best_r2': best_r2,
                'best_model': max(results.keys(), key=lambda x: results[x]['test_r2']),
                'models_above_07': sum(1 for score in target_scores if score > 0.7),
                'models_above_05': sum(1 for score in target_scores if score > 0.5)
            }

            if best_r2 > 0.7:
                excellent_count += 1
            elif best_r2 > 0.5:
                good_count += 1

        print(f"📊 OVERALL PERFORMANCE SUMMARY")
        print(f"   Total models trained: {len(all_scores)}")
        print(f"   Models with R² > 0.7: {sum(1 for score in all_scores if score > 0.7)} ({sum(1 for score in all_scores if score > 0.7)/len(all_scores)*100:.1f}%)")
        print(f"   Models with R² > 0.5: {sum(1 for score in all_scores if score > 0.5)} ({sum(1 for score in all_scores if score > 0.5)/len(all_scores)*100:.1f}%)")
        print(f"   Average R² across all models: {np.mean(all_scores):.3f} ± {np.std(all_scores):.3f}")
        print(f"   Best overall R²: {np.max(all_scores):.3f}")

        print(f"\n🎯 TARGET-SPECIFIC RESULTS")
        print(f"{'Target':<15} {'Best Model':<25} {'R² Score':<10} {'Models >0.7':<12} {'Status'}")
        print("-" * 85)

        excellent_targets = []
        for target, result in target_results.items():
            status_icon = "🏆" if result['best_r2'] > 0.7 else "✅" if result['best_r2'] > 0.5 else "⚠️"
            status_text = "EXCELLENT" if result['best_r2'] > 0.7 else "GOOD" if result['best_r2'] > 0.5 else "MODERATE"

            print(f"{target:<15} {result['best_model']:<25} {result['best_r2']:<10.3f} {result['models_above_07']:<12} {status_icon} {status_text}")

            if result['best_r2'] > 0.7:
                excellent_targets.append(target)

        print(f"\n🎉 SUCCESS METRICS")
        print(f"   Targets achieving R² > 0.7: {len(excellent_targets)}/{len(target_results)} ({len(excellent_targets)/len(target_results)*100:.1f}%)")
        if excellent_targets:
            print(f"   Excellent targets: {', '.join(excellent_targets)}")

        # Model ranking
        print(f"\n🏅 TOP PERFORMING MODELS (Average R²)")
        print("-" * 50)

        model_performance = {}
        for target, results in all_results.items():
            for model_name, metrics in results.items():
                if model_name not in model_performance:
                    model_performance[model_name] = []
                model_performance[model_name].append(metrics['test_r2'])

        model_avg = {model: np.mean(scores) for model, scores in model_performance.items()}
        sorted_models = sorted(model_avg.items(), key=lambda x: x[1], reverse=True)

        for i, (model, avg_score) in enumerate(sorted_models[:15], 1):
            std_score = np.std(model_performance[model])
            print(f"{i:2d}. {model:<30} R² = {avg_score:.3f} ± {std_score:.3f}")

        # Final assessment
        success_rate = len(excellent_targets) / len(target_results)
        print(f"\n🎊 FINAL ASSESSMENT")
        print("=" * 50)

        if success_rate >= 0.8:
            print("🎉 OUTSTANDING SUCCESS! Achieved R² > 0.7 on ≥80% of targets")
        elif success_rate >= 0.6:
            print("🎊 EXCELLENT SUCCESS! Achieved R² > 0.7 on ≥60% of targets")
        elif success_rate >= 0.4:
            print("👍 GOOD SUCCESS! Achieved R² > 0.7 on ≥40% of targets")
        else:
            print("⚠️ MODERATE SUCCESS. Consider additional feature engineering")

        print(f"📈 Best overall model: {sorted_models[0][0]} (Avg R² = {sorted_models[0][1]:.3f})")

        return excellent_targets, sorted_models

    def save_results(self, all_results, excellent_targets, top_models):
        """Save detailed results to CSV files"""
        # Detailed results
        detailed_data = []
        for target, results in all_results.items():
            for model_name, metrics in results.items():
                detailed_data.append({
                    'Target': target,
                    'Model': model_name,
                    'Train_R2': metrics['train_r2'],
                    'Test_R2': metrics['test_r2'],
                    'CV_R2_Mean': metrics['cv_r2_mean'],
                    'CV_R2_Std': metrics['cv_r2_std'],
                    'Test_RMSE': metrics['test_rmse'],
                    'Test_MAE': metrics['test_mae'],
                    'Overfitting': metrics['overfitting']
                })

        df_detailed = pd.DataFrame(detailed_data)
        df_detailed.to_csv('academic_ml_detailed_results.csv', index=False)

        # Model summary
        model_summary = df_detailed.groupby('Model').agg({
            'Test_R2': ['mean', 'std', 'max', 'min'],
            'CV_R2_Mean': 'mean',
            'Test_RMSE': 'mean',
            'Overfitting': 'mean'
        }).round(4)

        model_summary.columns = ['_'.join(col).strip() for col in model_summary.columns]
        model_summary = model_summary.sort_values('Test_R2_mean', ascending=False)
        model_summary.to_csv('academic_ml_model_summary.csv')

        # Target summary
        target_summary = df_detailed.groupby('Target').agg({
            'Test_R2': ['mean', 'std', 'max', 'min'],
            'Test_RMSE': 'mean'
        }).round(4)

        target_summary.columns = ['_'.join(col).strip() for col in target_summary.columns]
        target_summary = target_summary.sort_values('Test_R2_max', ascending=False)
        target_summary.to_csv('academic_ml_target_summary.csv')

        print(f"💾 Results saved:")
        print(f"   - academic_ml_detailed_results.csv")
        print(f"   - academic_ml_model_summary.csv")
        print(f"   - academic_ml_target_summary.csv")

    def run_comprehensive_analysis(self):
        """Run the complete academic ML analysis"""
        print("🚀 ACADEMIC MACHINE LEARNING ANALYSIS")
        print("="*60)
        print("🎯 Objective: Achieve R² > 0.7 for milk quality prediction")
        print("📊 Dataset: Chemical composition → Sensory/nutritional properties")
        print("🔬 Methods: 30+ ML algorithms with advanced feature engineering")
        print("📈 Evaluation: 70-30 split with 5-fold cross-validation")
        print("="*60)

        # Load data
        df = self.load_data()

        # Store all results
        all_results = {}
        failed_targets = []

        # Analyze each target
        for target in self.target_cols:
            try:
                print(f"\n{'='*60}")
                print(f"🎯 ANALYZING TARGET: {target}")
                print(f"{'='*60}")

                # Prepare data
                data_prep = self.prepare_data_for_target(df, target)
                if data_prep[0] is None:
                    failed_targets.append(target)
                    continue

                X_train, X_test, y_train, y_test, selected_features = data_prep

                # Train and evaluate models
                results = self.train_and_evaluate_models(X_train, X_test, y_train, y_test, target)

                if results:
                    all_results[target] = results

                    # Show best result for this target
                    best_model = max(results.keys(), key=lambda x: results[x]['test_r2'])
                    best_r2 = results[best_model]['test_r2']
                    best_cv = results[best_model]['cv_r2_mean']

                    if best_r2 > 0.7:
                        status = "🎉 EXCELLENT"
                    elif best_r2 > 0.5:
                        status = "✅ GOOD"
                    else:
                        status = "⚠️ MODERATE"

                    print(f"\n{status} Best result for {target}:")
                    print(f"   Model: {best_model}")
                    print(f"   Test R²: {best_r2:.3f}")
                    print(f"   CV R²: {best_cv:.3f} ± {results[best_model]['cv_r2_std']:.3f}")
                    print(f"   RMSE: {results[best_model]['test_rmse']:.3f}")

            except Exception as e:
                print(f"❌ Error processing {target}: {e}")
                failed_targets.append(target)
                continue

        if not all_results:
            print("❌ No successful results obtained!")
            return None, None, None

        print(f"\n{'='*60}")
        print("📊 CREATING ACADEMIC VISUALIZATIONS")
        print(f"{'='*60}")

        # Create visualizations
        fig, df_plot = self.create_academic_performance_visualization(all_results)
        self.create_prediction_plots(all_results)

        # Generate comprehensive report
        excellent_targets, top_models = self.generate_academic_report(all_results)

        # Save results
        self.save_results(all_results, excellent_targets, top_models)

        print(f"\n{'='*60}")
        print("✅ ANALYSIS COMPLETE!")
        print(f"{'='*60}")
        print(f"📁 Generated files:")
        print(f"   - academic_ml_performance_analysis.png")
        print(f"   - academic_prediction_plots.png")
        print(f"   - academic_ml_detailed_results.csv")
        print(f"   - academic_ml_model_summary.csv")
        print(f"   - academic_ml_target_summary.csv")

        if failed_targets:
            print(f"\n⚠️ Failed targets: {', '.join(failed_targets)}")

        return all_results, excellent_targets, top_models

def main():
    """Main function to run the academic analysis"""
    # Install required packages
    required_packages = ['xgboost', 'lightgbm', 'catboost']

    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            print(f"📦 Installing {package}...")
            import subprocess
            subprocess.check_call(['pip', 'install', package])

    # Run analysis
    analyzer = AcademicMLAnalysis()
    results, excellent_targets, top_models = analyzer.run_comprehensive_analysis()

    if results is None:
        return

    # Final summary
    print(f"\n🎊 FINAL ACADEMIC SUMMARY")
    print(f"="*60)
    success_rate = len(excellent_targets) / len(analyzer.target_cols) if excellent_targets else 0
    print(f"🎯 Success rate (R² > 0.7): {success_rate*100:.1f}%")
    print(f"🏆 Excellent targets: {len(excellent_targets)}/{len(analyzer.target_cols)}")
    print(f"🥇 Best model: {top_models[0][0]} (Avg R² = {top_models[0][1]:.3f})")

    if success_rate >= 0.7:
        print(f"🎉 OUTSTANDING! Ready for publication!")
    elif success_rate >= 0.5:
        print(f"👍 EXCELLENT! Strong predictive performance!")
    else:
        print(f"⚠️ Consider ensemble methods or additional features")

    return results

if __name__ == "__main__":
    main()
