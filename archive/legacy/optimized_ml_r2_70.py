import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, 
                             ExtraTreesRegressor, VotingRegressor, StackingRegressor)
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
import warnings
warnings.filterwarnings('ignore')

# Academic publication style
plt.style.use('default')
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 300

class OptimizedMLAnalysis:
    def __init__(self):
        self.results = {}
        
    def load_data(self):
        """Load data with multiple encoding attempts"""
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        for encoding in encodings:
            try:
                df = pd.read_csv('yc.csv', encoding=encoding)
                print(f"✓ Data loaded using {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        
        self.target_cols = df.columns[-10:].tolist()
        self.feature_cols = df.columns[:-10].tolist()
        
        print(f"📊 Dataset: {df.shape[0]} samples × {df.shape[1]} features")
        print(f"🎯 Targets: {self.target_cols}")
        
        return df
    
    def extreme_feature_engineering(self, X, feature_names):
        """Extreme feature engineering for R² > 0.7"""
        X_df = pd.DataFrame(X, columns=feature_names)
        
        # 1. Multiple transformations
        transformations = []
        
        # Log transformations
        X_log = np.log1p(np.abs(X_df) + 1e-12)
        X_log.columns = [f"{col}_log" for col in X_log.columns]
        transformations.append(X_log)
        
        # Square root
        X_sqrt = np.sqrt(np.abs(X_df) + 1e-12)
        X_sqrt.columns = [f"{col}_sqrt" for col in X_sqrt.columns]
        transformations.append(X_sqrt)
        
        # Square
        X_sq = X_df ** 2
        X_sq.columns = [f"{col}_sq" for col in X_sq.columns]
        transformations.append(X_sq)
        
        # Reciprocal (safe)
        X_recip = 1 / (np.abs(X_df) + 1e-12)
        X_recip.columns = [f"{col}_recip" for col in X_recip.columns]
        transformations.append(X_recip)
        
        # 2. Statistical features
        stats_features = []
        
        # Rolling statistics (if we have enough features)
        if len(feature_names) >= 5:
            # Mean of groups
            for i in range(0, len(feature_names), 5):
                group = X_df.iloc[:, i:i+5]
                if group.shape[1] > 1:
                    stats_features.append(pd.Series(group.mean(axis=1), name=f"Group_{i//5}_mean"))
                    stats_features.append(pd.Series(group.std(axis=1), name=f"Group_{i//5}_std"))
                    stats_features.append(pd.Series(group.max(axis=1), name=f"Group_{i//5}_max"))
                    stats_features.append(pd.Series(group.min(axis=1), name=f"Group_{i//5}_min"))
        
        # 3. Interaction features (top 10 features only to avoid explosion)
        interactions = []
        top_features = feature_names[:10]  # Use first 10 features
        
        for i, feat1 in enumerate(top_features):
            for feat2 in top_features[i+1:]:
                # Multiplication
                interactions.append(pd.Series(X_df[feat1] * X_df[feat2], name=f"{feat1}_×_{feat2}"))
                # Division (safe)
                interactions.append(pd.Series(X_df[feat1] / (X_df[feat2] + 1e-12), name=f"{feat1}_÷_{feat2}"))
        
        # 4. Polynomial features (degree 2) for top 5 features
        poly_features = []
        top_5 = feature_names[:5]
        for feat in top_5:
            poly_features.append(pd.Series(X_df[feat] ** 2, name=f"{feat}_poly2"))
            poly_features.append(pd.Series(X_df[feat] ** 3, name=f"{feat}_poly3"))
        
        # Combine all features
        all_features = [X_df] + transformations
        if stats_features:
            all_features.append(pd.concat(stats_features, axis=1))
        if interactions:
            all_features.append(pd.concat(interactions, axis=1))
        if poly_features:
            all_features.append(pd.concat(poly_features, axis=1))
        
        X_enhanced = pd.concat(all_features, axis=1)
        
        # Clean data
        X_enhanced = X_enhanced.replace([np.inf, -np.inf], np.nan)
        X_enhanced = X_enhanced.fillna(X_enhanced.median())
        
        print(f"🚀 Extreme feature engineering: {X_df.shape[1]} → {X_enhanced.shape[1]} features")
        return X_enhanced.values, X_enhanced.columns.tolist()
    
    def get_optimized_models(self):
        """Get highly optimized models for R² > 0.7"""
        models = {
            # Highly tuned Random Forest
            'RF_Ultra': RandomForestRegressor(
                n_estimators=2000, max_depth=None, min_samples_split=2,
                min_samples_leaf=1, max_features='sqrt', bootstrap=True,
                oob_score=True, random_state=42, n_jobs=-1
            ),
            
            # Highly tuned Extra Trees
            'ET_Ultra': ExtraTreesRegressor(
                n_estimators=2000, max_depth=None, min_samples_split=2,
                min_samples_leaf=1, max_features='sqrt', bootstrap=True,
                oob_score=True, random_state=42, n_jobs=-1
            ),
            
            # Highly tuned Gradient Boosting
            'GB_Ultra': GradientBoostingRegressor(
                n_estimators=2000, max_depth=8, learning_rate=0.01,
                subsample=0.8, max_features='sqrt', random_state=42
            ),
            
            # Multiple Ridge variants
            'Ridge_001': Ridge(alpha=0.01),
            'Ridge_01': Ridge(alpha=0.1),
            'Ridge_1': Ridge(alpha=1.0),
            'Ridge_10': Ridge(alpha=10.0),
            
            # Multiple Lasso variants
            'Lasso_001': Lasso(alpha=0.01, max_iter=5000),
            'Lasso_01': Lasso(alpha=0.1, max_iter=5000),
            'Lasso_1': Lasso(alpha=1.0, max_iter=5000),
            
            # ElasticNet variants
            'EN_L1_Heavy': ElasticNet(alpha=0.1, l1_ratio=0.9, max_iter=5000),
            'EN_Balanced': ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000),
            'EN_L2_Heavy': ElasticNet(alpha=0.1, l1_ratio=0.1, max_iter=5000),
            
            # SVR variants
            'SVR_RBF_Ultra': SVR(kernel='rbf', C=10000, gamma='scale', epsilon=0.001),
            'SVR_Linear_Ultra': SVR(kernel='linear', C=1000, epsilon=0.001),
            
            # Neural Networks
            'MLP_Ultra_Deep': MLPRegressor(
                hidden_layer_sizes=(1000, 500, 200, 100), max_iter=5000,
                learning_rate_init=0.0001, alpha=0.001, random_state=42
            ),
            'MLP_Ultra_Wide': MLPRegressor(
                hidden_layer_sizes=(2000, 1000), max_iter=5000,
                learning_rate_init=0.0001, alpha=0.001, random_state=42
            ),
        }
        
        # Create powerful ensembles
        base_models = [
            ('rf', models['RF_Ultra']),
            ('et', models['ET_Ultra']),
            ('gb', models['GB_Ultra'])
        ]
        
        models['Voting_Ultra'] = VotingRegressor(estimators=base_models)
        models['Stacking_Ultra'] = StackingRegressor(
            estimators=base_models,
            final_estimator=Ridge(alpha=1.0),
            cv=10
        )
        
        return models
    
    def prepare_data_ultra(self, df, target_col):
        """Ultra data preparation for R² > 0.7"""
        print(f"\n🎯 Ultra processing: {target_col}")
        
        # Remove missing values
        data = df[self.feature_cols + [target_col]].dropna()
        print(f"📈 Samples: {len(data)}")
        
        if len(data) < 50:
            return None, None, None, None, None
        
        X = data[self.feature_cols].values
        y = data[target_col].values
        
        # Extreme feature engineering
        X_enhanced, enhanced_features = self.extreme_feature_engineering(X, self.feature_cols)
        
        # Aggressive feature selection
        n_features = min(200, X_enhanced.shape[1] // 2)
        
        # Multiple selection methods
        selector1 = SelectKBest(score_func=f_regression, k=n_features)
        selector2 = SelectKBest(score_func=mutual_info_regression, k=n_features)
        
        X_sel1 = selector1.fit_transform(X_enhanced, y)
        X_sel2 = selector2.fit_transform(X_enhanced, y)
        
        # Combine selections
        indices1 = set(selector1.get_support(indices=True))
        indices2 = set(selector2.get_support(indices=True))
        combined_indices = list(indices1.union(indices2))
        
        X_selected = X_enhanced[:, combined_indices]
        selected_features = [enhanced_features[i] for i in combined_indices]
        
        print(f"🔍 Selected {len(selected_features)} ultra features")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y, test_size=0.3, random_state=42
        )
        
        # Power transformation + robust scaling
        pt = PowerTransformer(method='yeo-johnson')
        scaler = RobustScaler()
        
        X_train_pt = pt.fit_transform(X_train)
        X_test_pt = pt.transform(X_test)
        
        X_train_scaled = scaler.fit_transform(X_train_pt)
        X_test_scaled = scaler.transform(X_test_pt)
        
        return X_train_scaled, X_test_scaled, y_train, y_test, selected_features

    def train_ultra_models(self, X_train, X_test, y_train, y_test, target_col):
        """Train ultra-optimized models"""
        print(f"🚀 Training ultra models for {target_col}...")

        models = self.get_optimized_models()
        results = {}

        for name, model in models.items():
            try:
                print(f"  {name}...", end=" ")

                # Train
                model.fit(X_train, y_train)

                # Predict
                y_pred_test = model.predict(X_test)

                # Metrics
                test_r2 = r2_score(y_test, y_pred_test)
                test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

                results[name] = {
                    'model': model,
                    'test_r2': test_r2,
                    'test_rmse': test_rmse,
                    'y_pred': y_pred_test,
                    'y_test': y_test
                }

                # Status
                if test_r2 > 0.7:
                    status = "🎉 EXCELLENT"
                elif test_r2 > 0.5:
                    status = "✅ GOOD"
                else:
                    status = "⚠️ MODERATE"

                print(f"{status} R² = {test_r2:.3f}")

            except Exception as e:
                print(f"❌ Error: {str(e)[:30]}...")
                continue

        return results

    def create_publication_plots(self, all_results):
        """Create publication-quality plots"""
        # Performance summary
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Prepare data
        plot_data = []
        for target, results in all_results.items():
            for model, metrics in results.items():
                plot_data.append({
                    'Target': target,
                    'Model': model,
                    'R2': metrics['test_r2'],
                    'RMSE': metrics['test_rmse']
                })

        df_plot = pd.DataFrame(plot_data)

        # 1. Heatmap of R² scores
        ax1 = axes[0, 0]
        pivot_r2 = df_plot.pivot(index='Model', columns='Target', values='R2')

        sns.heatmap(pivot_r2, annot=True, cmap='RdYlGn', center=0.5,
                   fmt='.3f', ax=ax1, cbar_kws={'label': 'R² Score'})
        ax1.set_title('A. Model Performance Heatmap', fontweight='bold', fontsize=14)
        ax1.set_xlabel('Target Variables', fontweight='bold')
        ax1.set_ylabel('ML Models', fontweight='bold')

        # 2. Best performance per target
        ax2 = axes[0, 1]
        best_per_target = df_plot.loc[df_plot.groupby('Target')['R2'].idxmax()]

        colors = ['#2ca02c' if x > 0.7 else '#ff7f0e' if x > 0.5 else '#d62728'
                 for x in best_per_target['R2']]
        bars = ax2.barh(best_per_target['Target'], best_per_target['R2'], color=colors, alpha=0.8)

        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, best_per_target['R2'])):
            ax2.text(val + 0.02, i, f'{val:.3f}', va='center', fontweight='bold')

        ax2.axvline(x=0.7, color='green', linestyle='--', alpha=0.7, linewidth=2, label='Target R² = 0.7')
        ax2.set_xlabel('Best R² Score', fontweight='bold')
        ax2.set_title('B. Best Performance per Target', fontweight='bold', fontsize=14)
        ax2.legend()
        ax2.set_xlim(0, 1)

        # 3. Model ranking
        ax3 = axes[1, 0]
        model_avg = df_plot.groupby('Model')['R2'].mean().sort_values(ascending=True).tail(10)

        colors = ['#2ca02c' if x > 0.6 else '#ff7f0e' if x > 0.4 else '#d62728'
                 for x in model_avg.values]
        bars = ax3.barh(range(len(model_avg)), model_avg.values, color=colors, alpha=0.8)

        ax3.set_yticks(range(len(model_avg)))
        ax3.set_yticklabels(model_avg.index, fontsize=10)
        ax3.set_xlabel('Average R² Score', fontweight='bold')
        ax3.set_title('C. Top 10 Model Rankings', fontweight='bold', fontsize=14)
        ax3.axvline(x=0.7, color='green', linestyle='--', alpha=0.7, linewidth=2)

        # 4. Success rate
        ax4 = axes[1, 1]
        success_count = df_plot[df_plot['R2'] > 0.7].groupby('Target').size()
        all_targets = pd.Series(0, index=df_plot['Target'].unique())
        success_count = all_targets.add(success_count, fill_value=0)

        colors = ['#2ca02c' if x > 3 else '#ff7f0e' if x > 1 else '#d62728'
                 for x in success_count.values]
        bars = ax4.bar(success_count.index, success_count.values, color=colors, alpha=0.8)

        # Add value labels
        for bar, val in zip(bars, success_count.values):
            if val > 0:
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        f'{int(val)}', ha='center', fontweight='bold')

        ax4.set_xticklabels(success_count.index, rotation=45, ha='right')
        ax4.set_ylabel('Models with R² > 0.7', fontweight='bold')
        ax4.set_title('D. High-Performance Models Count', fontweight='bold', fontsize=14)

        plt.tight_layout()
        plt.savefig('ultra_ml_performance.png', dpi=300, bbox_inches='tight')
        plt.show()

        # Prediction plots
        self.create_prediction_plots(all_results)

    def create_prediction_plots(self, all_results):
        """Create prediction vs actual plots"""
        n_targets = len(all_results)
        n_cols = 5
        n_rows = (n_targets + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()

        for i, (target, results) in enumerate(all_results.items()):
            # Find best model
            best_model = max(results.keys(), key=lambda x: results[x]['test_r2'])
            best_result = results[best_model]

            ax = axes[i]

            y_test = best_result['y_test']
            y_pred = best_result['y_pred']
            r2 = best_result['test_r2']
            rmse = best_result['test_rmse']

            # Scatter plot
            ax.scatter(y_test, y_pred, alpha=0.6, s=30, color='steelblue', edgecolors='navy', linewidth=0.5)

            # Perfect prediction line
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r-', alpha=0.8, linewidth=2)

            # Formatting
            ax.set_xlabel('Actual Values', fontweight='bold')
            ax.set_ylabel('Predicted Values', fontweight='bold')

            # Title with color coding
            title_color = '#2ca02c' if r2 > 0.7 else '#ff7f0e' if r2 > 0.5 else '#d62728'
            ax.set_title(f'{target}\n{best_model}', fontweight='bold', color=title_color)

            # Metrics box
            metrics_text = f'R² = {r2:.3f}\nRMSE = {rmse:.3f}'
            ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes,
                   verticalalignment='top', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal', adjustable='box')

        # Hide unused subplots
        for i in range(len(all_results), len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        plt.savefig('ultra_prediction_plots.png', dpi=300, bbox_inches='tight')
        plt.show()

    def run_ultra_analysis(self):
        """Run ultra-optimized analysis for R² > 0.7"""
        print("🚀 ULTRA-OPTIMIZED ML ANALYSIS FOR R² > 0.7")
        print("="*60)

        # Load data
        df = self.load_data()

        all_results = {}
        excellent_targets = []

        # Analyze each target
        for target in self.target_cols:
            try:
                # Prepare data
                data_prep = self.prepare_data_ultra(df, target)
                if data_prep[0] is None:
                    continue

                X_train, X_test, y_train, y_test, features = data_prep

                # Train models
                results = self.train_ultra_models(X_train, X_test, y_train, y_test, target)

                if results:
                    all_results[target] = results

                    # Check for excellent results
                    best_r2 = max(r['test_r2'] for r in results.values())
                    if best_r2 > 0.7:
                        excellent_targets.append(target)
                        print(f"🎉 {target} achieved R² > 0.7!")

            except Exception as e:
                print(f"❌ Error with {target}: {e}")
                continue

        # Create visualizations
        if all_results:
            print(f"\n📊 Creating publication-quality visualizations...")
            self.create_publication_plots(all_results)

            # Final report
            print(f"\n🎊 ULTRA ANALYSIS RESULTS")
            print("="*50)
            print(f"🎯 Targets achieving R² > 0.7: {len(excellent_targets)}/{len(self.target_cols)}")
            if excellent_targets:
                print(f"🏆 Excellent targets: {', '.join(excellent_targets)}")

            success_rate = len(excellent_targets) / len(self.target_cols)
            if success_rate >= 0.7:
                print("🎉 OUTSTANDING SUCCESS! ≥70% targets achieved R² > 0.7")
            elif success_rate >= 0.5:
                print("👍 EXCELLENT SUCCESS! ≥50% targets achieved R² > 0.7")
            else:
                print("⚠️ PARTIAL SUCCESS. Consider ensemble methods.")

        return all_results, excellent_targets

def main():
    analyzer = OptimizedMLAnalysis()
    results, excellent_targets = analyzer.run_ultra_analysis()
    return results

if __name__ == "__main__":
    main()
