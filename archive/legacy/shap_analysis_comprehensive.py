#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SHAP Explainability Analysis for Milk Modeling
Reference: https://github.com/shap/shap.git
Target Variables: Protein, Fat, Carbohydrate, Milky, Fatty, Cooked, Oxidized, Sweet, Fresh, Preference
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'Arial',
    'axes.linewidth': 1.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# SHAP color palette
SHAP_COLORS = {
    'positive': '#ff0051',
    'negative': '#008bfb', 
    'neutral': '#cccccc',
    'background': '#f7f7f7'
}

class ComprehensiveSHAPAnalysis:
    """Comprehensive SHAP analysis for all target variables"""
    
    def __init__(self, data_path='yc.csv'):
        self.data_path = data_path
        self.df = None
        self.target_variables = ['Protein', 'Fat', 'Carbohydrate', 'Milky', 'Fatty', 
                               'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
        self.models = {}
        self.scalers = {}
        self.feature_selectors = {}
        self.shap_explainers = {}
        self.shap_values = {}
        self.X_train_selected = {}
        self.X_test_selected = {}
        
    def load_and_preprocess_data(self):
        """Load and preprocess data"""
        print("=" * 60)
        print("Loading and Preprocessing Data")
        print("=" * 60)
        
        # Load data with multiple encoding attempts
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        for encoding in encodings:
            try:
                self.df = pd.read_csv(self.data_path, encoding=encoding)
                print(f"Successfully loaded data using {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        
        # Remove missing values
        self.df = self.df.dropna()
        print(f"Dataset shape after cleaning: {self.df.shape}")
        
        # Separate features (chemical compounds)
        chemical_features = [col for col in self.df.columns if col not in self.target_variables]
        self.X = self.df[chemical_features].copy()
        
        print(f"Number of chemical features: {len(chemical_features)}")
        print(f"Target variables: {self.target_variables}")
        
        return self.X
    
    def train_models_for_all_targets(self):
        """Train best models for all target variables"""
        print("\n" + "=" * 60)
        print("Training Models for All Target Variables")
        print("=" * 60)
        
        for target in self.target_variables:
            print(f"\nTraining model for {target}...")
            
            y = self.df[target].copy()
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, y, test_size=0.3, random_state=42, shuffle=True
            )
            
            # Feature scaling
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Feature selection (top 30 features based on our previous analysis)
            selector = SelectKBest(f_regression, k=30)
            X_train_selected = selector.fit_transform(X_train_scaled, y_train)
            X_test_selected = selector.transform(X_test_scaled)
            
            # Train SVR model (best performing from previous analysis)
            model = SVR(kernel='rbf', C=5.0, epsilon=0.2, gamma=0.01)
            model.fit(X_train_selected, y_train)
            
            # Evaluate model
            y_pred = model.predict(X_test_selected)
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            print(f"  {target}: R² = {r2:.4f}, RMSE = {rmse:.4f}")
            
            # Store everything
            self.models[target] = model
            self.scalers[target] = scaler
            self.feature_selectors[target] = selector
            self.X_train_selected[target] = X_train_selected
            self.X_test_selected[target] = X_test_selected
            
            # Get selected feature names
            selected_features = self.X.columns[selector.get_support()]
            
            # Create SHAP explainer
            explainer = shap.KernelExplainer(model.predict, X_train_selected[:50])  # Use subset for efficiency
            shap_values = explainer.shap_values(X_test_selected[:100])  # Analyze subset
            
            self.shap_explainers[target] = explainer
            self.shap_values[target] = {
                'values': shap_values,
                'data': X_test_selected[:100],
                'feature_names': selected_features.tolist()
            }
        
        print(f"\nSuccessfully trained models for all {len(self.target_variables)} targets!")
    
    def create_shap_summary_plots(self):
        """Create SHAP summary plots for all targets"""
        print("\n" + "=" * 60)
        print("Creating SHAP Summary Plots")
        print("=" * 60)

        for target in self.target_variables:
            print(f"Creating SHAP plots for {target}...")
            
            shap_data = self.shap_values[target]
            
            # Create figure with subplots
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle(f'SHAP Analysis for {target} Prediction', fontsize=16, fontweight='bold')
            
            # 1. Summary plot (beeswarm)
            plt.sca(ax1)
            shap.summary_plot(
                shap_data['values'], 
                shap_data['data'], 
                feature_names=shap_data['feature_names'],
                plot_type="dot",
                show=False,
                max_display=15
            )
            ax1.set_title('Feature Impact Summary (Beeswarm)', fontweight='bold', fontsize=12)
            
            # 2. Summary plot (bar)
            plt.sca(ax2)
            shap.summary_plot(
                shap_data['values'], 
                shap_data['data'], 
                feature_names=shap_data['feature_names'],
                plot_type="bar",
                show=False,
                max_display=15
            )
            ax2.set_title('Feature Importance (Bar)', fontweight='bold', fontsize=12)
            
            # 3. Partial dependence plot for top feature
            plt.sca(ax3)
            # Get top feature index
            mean_shap_abs = np.abs(shap_data['values']).mean(0)
            top_feature_idx = np.argmax(mean_shap_abs)
            top_feature_name = shap_data['feature_names'][top_feature_idx]

            # Create partial dependence plot
            feature_values = shap_data['data'][:, top_feature_idx]
            shap_values_feature = shap_data['values'][:, top_feature_idx]

            ax3.scatter(feature_values, shap_values_feature, alpha=0.6, s=30)
            ax3.set_xlabel(f'{top_feature_name} Value', fontsize=10)
            ax3.set_ylabel('SHAP Value', fontsize=10)
            ax3.set_title(f'Partial Dependence: {top_feature_name}', fontweight='bold', fontsize=12)
            ax3.grid(True, alpha=0.3)
            
            # 4. Feature interaction heatmap
            plt.sca(ax4)
            # Calculate mean absolute SHAP values for heatmap
            mean_shap = np.abs(shap_data['values']).mean(0)
            top_features_idx = np.argsort(mean_shap)[-10:]  # Top 10 features
            
            # Create correlation matrix of top features
            top_feature_data = shap_data['data'][:, top_features_idx]
            corr_matrix = np.corrcoef(top_feature_data.T)
            
            im = ax4.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
            ax4.set_xticks(range(len(top_features_idx)))
            ax4.set_yticks(range(len(top_features_idx)))
            ax4.set_xticklabels([shap_data['feature_names'][i] for i in top_features_idx], 
                               rotation=45, ha='right', fontsize=8)
            ax4.set_yticklabels([shap_data['feature_names'][i] for i in top_features_idx], 
                               fontsize=8)
            ax4.set_title('Top Features Correlation', fontweight='bold', fontsize=12)
            
            # Add colorbar
            plt.colorbar(im, ax=ax4, shrink=0.8)
            
            plt.tight_layout()
            plt.savefig(f'SHAP_Analysis_{target}.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            # Save individual plots
            self._save_individual_shap_plots(target, shap_data)
    
    def _save_individual_shap_plots(self, target, shap_data):
        """Save individual SHAP plots"""
        
        # Individual summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_data['values'], 
            shap_data['data'], 
            feature_names=shap_data['feature_names'],
            show=False,
            max_display=20
        )
        plt.title(f'SHAP Summary Plot - {target}', fontweight='bold', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'SHAP_Summary_{target}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Individual bar plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_data['values'], 
            shap_data['data'], 
            feature_names=shap_data['feature_names'],
            plot_type="bar",
            show=False,
            max_display=20
        )
        plt.title(f'SHAP Feature Importance - {target}', fontweight='bold', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'SHAP_Bar_{target}.png', dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    # Create analysis instance
    analyzer = ComprehensiveSHAPAnalysis()
    
    # Load and preprocess data
    X = analyzer.load_and_preprocess_data()
    
    # Train models for all targets
    analyzer.train_models_for_all_targets()
    
    # Create SHAP visualizations
    analyzer.create_shap_summary_plots()
    
    print("\n" + "=" * 60)
    print("SHAP Analysis Complete!")
    print("=" * 60)
    print("Generated files:")
    for target in analyzer.target_variables:
        print(f"- SHAP_Analysis_{target}.png (4-panel comprehensive analysis)")
        print(f"- SHAP_Summary_{target}.png (detailed summary plot)")
        print(f"- SHAP_Bar_{target}.png (feature importance bar plot)")
    
    print(f"\nTotal files generated: {len(analyzer.target_variables) * 3}")
    print("All SHAP analyses completed successfully!")
