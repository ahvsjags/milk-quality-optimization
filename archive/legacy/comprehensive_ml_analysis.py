import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, 
                             ExtraTreesRegressor, AdaBoostRegressor, BaggingRegressor)
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet, 
                                 BayesianRidge, HuberRegressor, TheilSenRegressor)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['grid.alpha'] = 0.3

class ComprehensiveMLAnalysis:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_models = {}
        self.feature_importance = {}
        
    def load_data(self):
        """Load and prepare data"""
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        for encoding in encodings:
            try:
                df = pd.read_csv('yc.csv', encoding=encoding)
                print(f"✓ Successfully loaded data using {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        
        # Get target variables (last 10 columns)
        self.target_cols = df.columns[-10:].tolist()
        self.feature_cols = df.columns[:-10].tolist()
        
        print(f"📊 Data shape: {df.shape}")
        print(f"🎯 Target variables: {self.target_cols}")
        print(f"🔬 Number of features: {len(self.feature_cols)}")
        
        return df
    
    def advanced_feature_engineering(self, X, feature_names):
        """Advanced feature engineering to boost performance"""
        X_df = pd.DataFrame(X, columns=feature_names)
        
        # 1. Log transformation
        X_log = np.log1p(np.abs(X_df) + 1e-8)
        X_log.columns = [f"{col}_log" for col in X_log.columns]
        
        # 2. Square root transformation
        X_sqrt = np.sqrt(np.abs(X_df) + 1e-8)
        X_sqrt.columns = [f"{col}_sqrt" for col in X_sqrt.columns]
        
        # 3. Polynomial features for top features
        important_features = [
            'Dimethyl trisulfide', 'Hexanal', '1-Octanol', 'γ-Dodecalactone', 
            '1-Hexanol', 'Dimethyl sulfone', 'Dimethyl disulfide'
        ]
        existing_important = [f for f in important_features if f in feature_names]
        
        # 4. Interaction features
        interactions = []
        if len(existing_important) >= 2:
            for i, feat1 in enumerate(existing_important[:5]):  # Limit to avoid explosion
                for feat2 in existing_important[i+1:6]:
                    interaction = X_df[feat1] * X_df[feat2]
                    interactions.append(pd.Series(interaction, name=f"{feat1}_x_{feat2}"))
        
        # 5. Ratio features
        ratios = []
        if len(existing_important) >= 2:
            for i, feat1 in enumerate(existing_important[:3]):
                for feat2 in existing_important[i+1:4]:
                    ratio = X_df[feat1] / (X_df[feat2] + 1e-8)
                    ratios.append(pd.Series(ratio, name=f"{feat1}_div_{feat2}"))
        
        # Combine all features
        feature_list = [X_df, X_log, X_sqrt]
        if interactions:
            feature_list.append(pd.concat(interactions, axis=1))
        if ratios:
            feature_list.append(pd.concat(ratios, axis=1))
        
        X_enhanced = pd.concat(feature_list, axis=1)
        
        # Remove infinite and NaN values
        X_enhanced = X_enhanced.replace([np.inf, -np.inf], np.nan)
        X_enhanced = X_enhanced.fillna(X_enhanced.median())
        
        print(f"🚀 Enhanced features: {X_enhanced.shape[1]} (original: {X_df.shape[1]})")
        return X_enhanced.values, X_enhanced.columns.tolist()
    
    def get_comprehensive_models(self):
        """Get comprehensive set of models with optimized parameters"""
        models = {
            # Tree-based models
            'XGBoost': xgb.XGBRegressor(
                n_estimators=500, max_depth=8, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=42
            ),
            'LightGBM': lgb.LGBMRegressor(
                n_estimators=500, max_depth=8, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
            ),
            'CatBoost': CatBoostRegressor(
                iterations=500, depth=8, learning_rate=0.05,
                random_state=42, verbose=False
            ),
            'Random Forest': RandomForestRegressor(
                n_estimators=300, max_depth=15, min_samples_split=2,
                min_samples_leaf=1, random_state=42, n_jobs=-1
            ),
            'Extra Trees': ExtraTreesRegressor(
                n_estimators=300, max_depth=15, min_samples_split=2,
                min_samples_leaf=1, random_state=42, n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=300, max_depth=8, learning_rate=0.05,
                subsample=0.8, random_state=42
            ),
            
            # Linear models
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=0.1),
            'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5),
            'Bayesian Ridge': BayesianRidge(),
            
            # Support Vector Machine
            'SVR (RBF)': SVR(kernel='rbf', C=100, gamma='scale'),
            'SVR (Linear)': SVR(kernel='linear', C=1.0),
            
            # Neural Network
            'MLP Regressor': MLPRegressor(
                hidden_layer_sizes=(200, 100, 50), max_iter=1000,
                learning_rate_init=0.001, random_state=42
            ),
            
            # Ensemble methods
            'AdaBoost': AdaBoostRegressor(
                n_estimators=100, learning_rate=0.1, random_state=42
            ),
            'Bagging': BaggingRegressor(
                n_estimators=100, random_state=42, n_jobs=-1
            ),
        }
        return models
    
    def prepare_data_for_target(self, df, target_col):
        """Prepare data for specific target with advanced preprocessing"""
        print(f"\n🎯 Preparing data for {target_col}...")
        
        # Remove rows with missing values
        data = df[self.feature_cols + [target_col]].dropna()
        print(f"📈 Available samples: {len(data)}")
        
        X = data[self.feature_cols].values
        y = data[target_col].values
        
        # Advanced feature engineering
        X_enhanced, enhanced_feature_names = self.advanced_feature_engineering(X, self.feature_cols)
        
        # Feature selection to prevent overfitting
        n_features = min(100, X_enhanced.shape[1] // 2)
        selector = SelectKBest(score_func=f_regression, k=n_features)
        X_selected = selector.fit_transform(X_enhanced, y)
        selected_indices = selector.get_support(indices=True)
        selected_features = [enhanced_feature_names[i] for i in selected_indices]
        
        print(f"🔍 Selected {len(selected_features)} most important features")
        
        # Split data (70-30)
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y, test_size=0.3, random_state=42, shuffle=True
        )
        
        # Scale features
        scaler = RobustScaler()  # More robust to outliers
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test, selected_features
    
    def train_and_evaluate_models(self, X_train, X_test, y_train, y_test, target_col):
        """Train and evaluate all models"""
        print(f"🚀 Training models for {target_col}...")
        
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
                
                results[name] = {
                    'model': model,
                    'train_r2': train_r2,
                    'test_r2': test_r2,
                    'test_rmse': test_rmse,
                    'test_mae': test_mae,
                    'y_pred_test': y_pred_test,
                    'y_test': y_test
                }
                
                status = "✅" if test_r2 > 0.7 else "⚠️" if test_r2 > 0.5 else "❌"
                print(f"{status} R² = {test_r2:.3f}")
                
            except Exception as e:
                print(f"❌ Error: {str(e)[:50]}...")
                continue
        
        return results

    def create_performance_visualization(self, all_results):
        """Create comprehensive performance visualization"""
        # Prepare data for visualization
        plot_data = []
        for target, results in all_results.items():
            for model_name, metrics in results.items():
                plot_data.append({
                    'Target': target,
                    'Model': model_name,
                    'R2_Score': metrics['test_r2'],
                    'RMSE': metrics['test_rmse'],
                    'MAE': metrics['test_mae']
                })

        df_plot = pd.DataFrame(plot_data)

        # Create comprehensive visualization
        fig = plt.figure(figsize=(20, 16))

        # 1. R² Score Heatmap
        ax1 = plt.subplot(3, 2, 1)
        pivot_r2 = df_plot.pivot(index='Model', columns='Target', values='R2_Score')
        sns.heatmap(pivot_r2, annot=True, cmap='RdYlGn', center=0.5,
                   fmt='.3f', cbar_kws={'label': 'R² Score'})
        plt.title('Model Performance: R² Scores Across All Targets', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)

        # 2. Best models per target
        ax2 = plt.subplot(3, 2, 2)
        best_models = df_plot.loc[df_plot.groupby('Target')['R2_Score'].idxmax()]
        colors = plt.cm.Set3(np.linspace(0, 1, len(best_models)))
        bars = plt.barh(best_models['Target'], best_models['R2_Score'], color=colors)
        plt.xlabel('R² Score')
        plt.title('Best Model Performance per Target', fontsize=14, fontweight='bold')
        plt.axvline(x=0.7, color='red', linestyle='--', alpha=0.7, label='Target R² = 0.7')
        plt.legend()

        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, best_models['R2_Score'])):
            plt.text(val + 0.01, i, f'{val:.3f}', va='center', fontweight='bold')

        # 3. Model ranking
        ax3 = plt.subplot(3, 2, 3)
        model_avg = df_plot.groupby('Model')['R2_Score'].mean().sort_values(ascending=True)
        colors = ['green' if x > 0.7 else 'orange' if x > 0.5 else 'red' for x in model_avg.values]
        bars = plt.barh(range(len(model_avg)), model_avg.values, color=colors, alpha=0.7)
        plt.yticks(range(len(model_avg)), model_avg.index)
        plt.xlabel('Average R² Score')
        plt.title('Model Ranking (Average Performance)', fontsize=14, fontweight='bold')
        plt.axvline(x=0.7, color='red', linestyle='--', alpha=0.7)

        # 4. Performance distribution
        ax4 = plt.subplot(3, 2, 4)
        plt.boxplot([df_plot[df_plot['Model'] == model]['R2_Score'].values
                    for model in model_avg.index[-10:]],
                   labels=model_avg.index[-10:])
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('R² Score')
        plt.title('Performance Distribution (Top 10 Models)', fontsize=14, fontweight='bold')
        plt.axhline(y=0.7, color='red', linestyle='--', alpha=0.7)

        # 5. Target difficulty analysis
        ax5 = plt.subplot(3, 2, 5)
        target_stats = df_plot.groupby('Target')['R2_Score'].agg(['mean', 'std', 'max'])
        x_pos = np.arange(len(target_stats))
        plt.bar(x_pos, target_stats['mean'], yerr=target_stats['std'],
               capsize=5, alpha=0.7, color='skyblue')
        plt.scatter(x_pos, target_stats['max'], color='red', s=50, label='Best Score')
        plt.xticks(x_pos, target_stats.index, rotation=45, ha='right')
        plt.ylabel('R² Score')
        plt.title('Target Prediction Difficulty', fontsize=14, fontweight='bold')
        plt.axhline(y=0.7, color='red', linestyle='--', alpha=0.7, label='Target R² = 0.7')
        plt.legend()

        # 6. High-performance models count
        ax6 = plt.subplot(3, 2, 6)
        high_perf = df_plot[df_plot['R2_Score'] > 0.7].groupby('Target').size()
        all_targets = pd.Series(0, index=df_plot['Target'].unique())
        high_perf = all_targets.add(high_perf, fill_value=0)

        colors = ['green' if x > 5 else 'orange' if x > 2 else 'red' for x in high_perf.values]
        bars = plt.bar(high_perf.index, high_perf.values, color=colors, alpha=0.7)
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Number of Models with R² > 0.7')
        plt.title('High-Performance Models Count per Target', fontsize=14, fontweight='bold')

        # Add value labels
        for bar, val in zip(bars, high_perf.values):
            if val > 0:
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        f'{int(val)}', ha='center', fontweight='bold')

        plt.tight_layout()
        plt.savefig('comprehensive_ml_performance.png', dpi=300, bbox_inches='tight')
        plt.show()

    def create_prediction_plots(self, all_results):
        """Create prediction vs actual plots for best models"""
        n_targets = len(all_results)
        n_cols = 5
        n_rows = (n_targets + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes

        for i, (target, results) in enumerate(all_results.items()):
            # Find best model
            best_model_name = max(results.keys(), key=lambda x: results[x]['test_r2'])
            best_result = results[best_model_name]

            ax = axes[i]

            # Scatter plot
            ax.scatter(best_result['y_test'], best_result['y_pred_test'],
                      alpha=0.6, s=30, color='steelblue')

            # Perfect prediction line
            min_val = min(best_result['y_test'].min(), best_result['y_pred_test'].min())
            max_val = max(best_result['y_test'].max(), best_result['y_pred_test'].max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=2)

            # Labels and title
            ax.set_xlabel('Actual Values')
            ax.set_ylabel('Predicted Values')
            ax.set_title(f'{target}\n{best_model_name} (R² = {best_result["test_r2"]:.3f})',
                        fontweight='bold')

            # Add R² text
            ax.text(0.05, 0.95, f'R² = {best_result["test_r2"]:.3f}\nRMSE = {best_result["test_rmse"]:.3f}',
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Hide unused subplots
        for i in range(len(all_results), len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        plt.savefig('prediction_vs_actual.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_summary_report(self, all_results):
        """Generate comprehensive summary report"""
        print("\n" + "="*80)
        print("🎯 COMPREHENSIVE MACHINE LEARNING ANALYSIS REPORT")
        print("="*80)

        # Overall statistics
        all_scores = []
        high_performance_count = 0

        for target, results in all_results.items():
            target_scores = [metrics['test_r2'] for metrics in results.values()]
            all_scores.extend(target_scores)
            high_performance_count += sum(1 for score in target_scores if score > 0.7)

        print(f"📊 Total models trained: {len(all_scores)}")
        print(f"🎯 Models with R² > 0.7: {high_performance_count} ({high_performance_count/len(all_scores)*100:.1f}%)")
        print(f"📈 Average R² across all models: {np.mean(all_scores):.3f}")
        print(f"🏆 Best overall R²: {np.max(all_scores):.3f}")

        print(f"\n{'Target':<15} {'Best Model':<20} {'R² Score':<10} {'RMSE':<10} {'Status'}")
        print("-" * 70)

        excellent_targets = []
        for target, results in all_results.items():
            best_model_name = max(results.keys(), key=lambda x: results[x]['test_r2'])
            best_result = results[best_model_name]

            status = "🏆 EXCELLENT" if best_result['test_r2'] > 0.7 else "✅ GOOD" if best_result['test_r2'] > 0.5 else "⚠️ MODERATE"

            print(f"{target:<15} {best_model_name:<20} {best_result['test_r2']:<10.3f} {best_result['test_rmse']:<10.3f} {status}")

            if best_result['test_r2'] > 0.7:
                excellent_targets.append(target)

        print(f"\n🎉 Targets achieving R² > 0.7: {len(excellent_targets)}")
        if excellent_targets:
            print(f"   {', '.join(excellent_targets)}")

        # Model ranking
        print(f"\n🏅 TOP PERFORMING MODELS (Average R²):")
        print("-" * 40)

        model_performance = {}
        for target, results in all_results.items():
            for model_name, metrics in results.items():
                if model_name not in model_performance:
                    model_performance[model_name] = []
                model_performance[model_name].append(metrics['test_r2'])

        model_avg = {model: np.mean(scores) for model, scores in model_performance.items()}
        sorted_models = sorted(model_avg.items(), key=lambda x: x[1], reverse=True)

        for i, (model, avg_score) in enumerate(sorted_models[:10], 1):
            print(f"{i:2d}. {model:<20} R² = {avg_score:.3f}")

        return excellent_targets, sorted_models

    def run_comprehensive_analysis(self):
        """Run the complete analysis pipeline"""
        print("🚀 Starting Comprehensive Machine Learning Analysis")
        print("="*60)
        print("🎯 Goal: Achieve R² > 0.7 for all targets")
        print("📊 Using 70-30 train-test split")
        print("🔬 Advanced feature engineering enabled")
        print("="*60)

        # Load data
        df = self.load_data()

        # Store all results
        all_results = {}

        # Analyze each target
        for target in self.target_cols:
            try:
                # Prepare data
                X_train, X_test, y_train, y_test, selected_features = self.prepare_data_for_target(df, target)

                # Train and evaluate models
                results = self.train_and_evaluate_models(X_train, X_test, y_train, y_test, target)

                if results:
                    all_results[target] = results

                    # Show best result for this target
                    best_model = max(results.keys(), key=lambda x: results[x]['test_r2'])
                    best_r2 = results[best_model]['test_r2']
                    status = "🎉" if best_r2 > 0.7 else "👍" if best_r2 > 0.5 else "⚠️"
                    print(f"{status} Best for {target}: {best_model} (R² = {best_r2:.3f})")

            except Exception as e:
                print(f"❌ Error processing {target}: {e}")
                continue

        if not all_results:
            print("❌ No successful results obtained!")
            return

        # Create visualizations
        print(f"\n📊 Creating comprehensive visualizations...")
        self.create_performance_visualization(all_results)
        self.create_prediction_plots(all_results)

        # Generate summary report
        excellent_targets, top_models = self.generate_summary_report(all_results)

        # Save detailed results
        self.save_detailed_results(all_results)

        print(f"\n✅ Analysis complete!")
        print(f"📁 Generated files:")
        print(f"   - comprehensive_ml_performance.png")
        print(f"   - prediction_vs_actual.png")
        print(f"   - detailed_results.csv")
        print(f"   - model_summary.csv")

        return all_results, excellent_targets, top_models

    def save_detailed_results(self, all_results):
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
                    'Test_RMSE': metrics['test_rmse'],
                    'Test_MAE': metrics['test_mae'],
                    'Overfitting': metrics['train_r2'] - metrics['test_r2']
                })

        df_detailed = pd.DataFrame(detailed_data)
        df_detailed.to_csv('detailed_results.csv', index=False)

        # Model summary
        model_summary = df_detailed.groupby('Model').agg({
            'Test_R2': ['mean', 'std', 'max', 'min'],
            'Test_RMSE': ['mean', 'std'],
            'Overfitting': 'mean'
        }).round(4)

        model_summary.columns = ['_'.join(col).strip() for col in model_summary.columns]
        model_summary = model_summary.sort_values('Test_R2_mean', ascending=False)
        model_summary.to_csv('model_summary.csv')

        print(f"💾 Detailed results saved to CSV files")

def main():
    """Main function to run the analysis"""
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
    analyzer = ComprehensiveMLAnalysis()
    results, excellent_targets, top_models = analyzer.run_comprehensive_analysis()

    # Final summary
    print(f"\n🎊 FINAL SUMMARY")
    print(f"="*50)
    print(f"🎯 Targets with R² > 0.7: {len(excellent_targets)}/{len(analyzer.target_cols)}")
    print(f"🏆 Best overall model: {top_models[0][0]} (Avg R² = {top_models[0][1]:.3f})")

    if len(excellent_targets) >= 7:  # 70% of targets
        print(f"🎉 SUCCESS! Achieved high performance on most targets!")
    elif len(excellent_targets) >= 5:  # 50% of targets
        print(f"👍 GOOD! Achieved high performance on several targets!")
    else:
        print(f"⚠️  Consider additional feature engineering or data collection")

    return results

if __name__ == "__main__":
    main()
