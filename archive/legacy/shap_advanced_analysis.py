#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Advanced SHAP Analysis for All Target Variables
Including Force Plots and Feature Interaction Analysis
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

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'Arial',
    'axes.linewidth': 1.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

class AdvancedSHAPAnalysis:
    """Advanced SHAP analysis for all target variables with force plots and interactions"""
    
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
        self.selected_features = {}
        
    def load_and_preprocess_data(self):
        """Load and preprocess data"""
        print("=" * 80)
        print("Advanced SHAP Analysis for All Target Variables")
        print("=" * 80)
        
        # Load data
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
        
        # Separate features
        chemical_features = [col for col in self.df.columns if col not in self.target_variables]
        self.X = self.df[chemical_features].copy()
        
        print(f"Number of chemical features: {len(chemical_features)}")
        print(f"Target variables: {len(self.target_variables)}")
        
        return self.X
    
    def train_models_for_all_targets(self):
        """Train models for all target variables"""
        print("\n" + "=" * 80)
        print("Training Models for All Target Variables")
        print("=" * 80)
        
        for i, target in enumerate(self.target_variables):
            print(f"\n[{i+1}/{len(self.target_variables)}] Training model for {target}...")
            
            y = self.df[target].copy()
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, y, test_size=0.3, random_state=42, shuffle=True
            )
            
            # Feature scaling
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Feature selection (top 20 features for faster SHAP computation)
            selector = SelectKBest(f_regression, k=20)
            X_train_selected = selector.fit_transform(X_train_scaled, y_train)
            X_test_selected = selector.transform(X_test_scaled)
            
            # Get selected feature names
            selected_features = self.X.columns[selector.get_support()].tolist()
            
            # Train model (use RandomForest for faster SHAP computation)
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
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
            self.selected_features[target] = selected_features
            
            # Create SHAP explainer (TreeExplainer for RandomForest)
            explainer = shap.TreeExplainer(model)
            
            # Calculate SHAP values for test set (use smaller subset for visualization)
            test_subset = X_test_selected[:50]  # Use 50 samples for visualization
            shap_values = explainer.shap_values(test_subset)
            
            self.shap_explainers[target] = explainer
            self.shap_values[target] = {
                'values': shap_values,
                'data': test_subset,
                'feature_names': selected_features,
                'expected_value': explainer.expected_value
            }
        
        print(f"\nSuccessfully trained models for all {len(self.target_variables)} targets!")
    
    def create_force_plots_for_all_targets(self):
        """Create force plots for all target variables"""
        print("\n" + "=" * 80)
        print("Creating Force Plots for All Target Variables")
        print("=" * 80)
        
        for target in self.target_variables:
            print(f"Creating force plot for {target}...")
            
            shap_data = self.shap_values[target]
            
            # Create force plot for multiple predictions
            plt.figure(figsize=(16, 8))
            
            # Use first 20 samples for force plot
            force_plot_data = shap_data['values'][:20]
            test_data_subset = shap_data['data'][:20]
            
            # Create a custom force plot visualization
            self._create_custom_force_plot(
                force_plot_data, 
                test_data_subset,
                shap_data['expected_value'],
                shap_data['feature_names'],
                target
            )
            
            plt.tight_layout()
            plt.savefig(f'SHAP_Force_Plot_{target}.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def _create_custom_force_plot(self, shap_values, test_data, expected_value, feature_names, target):
        """Create custom force plot visualization"""
        
        # Calculate feature contributions for each sample
        n_samples = len(shap_values)
        n_features = len(feature_names)
        
        # Create stacked bar chart showing force plot concept
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
        
        # Top plot: Individual sample force plots
        sample_indices = range(min(10, n_samples))  # Show first 10 samples
        
        for i, sample_idx in enumerate(sample_indices):
            sample_shap = shap_values[sample_idx]
            
            # Sort features by absolute SHAP value
            sorted_idx = np.argsort(np.abs(sample_shap))[-8:]  # Top 8 features
            
            # Separate positive and negative contributions
            pos_values = np.maximum(sample_shap[sorted_idx], 0)
            neg_values = np.minimum(sample_shap[sorted_idx], 0)
            
            # Create horizontal stacked bar
            y_pos = i
            cumulative_pos = expected_value
            cumulative_neg = expected_value
            
            for j, (pos_val, neg_val) in enumerate(zip(pos_values, neg_values)):
                if pos_val > 0:
                    ax1.barh(y_pos, pos_val, left=cumulative_pos, 
                            color='red', alpha=0.7, height=0.6)
                    cumulative_pos += pos_val
                if neg_val < 0:
                    ax1.barh(y_pos, abs(neg_val), left=cumulative_neg + neg_val, 
                            color='blue', alpha=0.7, height=0.6)
                    cumulative_neg += neg_val
            
            # Add prediction value
            prediction = expected_value + sample_shap.sum()
            ax1.plot(prediction, y_pos, 'ko', markersize=8)
            ax1.text(float(prediction) + 0.1, y_pos, f'{float(prediction):.2f}',
                    va='center', fontweight='bold')
        
        # Add baseline
        ax1.axvline(x=expected_value, color='gray', linestyle='--', alpha=0.8, linewidth=2)
        ax1.text(float(expected_value), len(sample_indices), f'Base: {float(expected_value):.2f}',
                ha='center', va='bottom', fontweight='bold')
        
        ax1.set_yticks(range(len(sample_indices)))
        ax1.set_yticklabels([f'Sample {i+1}' for i in sample_indices])
        ax1.set_xlabel(f'{target} Prediction Value', fontsize=12)
        ax1.set_title(f'Force Plot Visualization - {target}\n(Red: Positive Impact, Blue: Negative Impact)', 
                     fontweight='bold', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # Bottom plot: Feature importance across all samples
        mean_abs_shap = np.abs(shap_values).mean(0)
        top_features_idx = np.argsort(mean_abs_shap)[-10:]  # Top 10 features
        
        feature_importance = mean_abs_shap[top_features_idx]
        feature_labels = [feature_names[i] for i in top_features_idx]
        
        bars = ax2.barh(range(len(feature_importance)), feature_importance, 
                       color='steelblue', alpha=0.7)
        ax2.set_yticks(range(len(feature_importance)))
        ax2.set_yticklabels(feature_labels)
        ax2.set_xlabel('Mean |SHAP Value|', fontsize=12)
        ax2.set_title(f'Feature Importance - {target}', fontweight='bold', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, feature_importance)):
            ax2.text(value + max(feature_importance) * 0.01, bar.get_y() + bar.get_height()/2,
                    f'{value:.3f}', va='center', fontsize=10)
    
    def create_feature_interaction_plots(self):
        """Create feature interaction plots for all targets"""
        print("\n" + "=" * 80)
        print("Creating Feature Interaction Plots")
        print("=" * 80)
        
        for target in self.target_variables:
            print(f"Creating interaction plot for {target}...")
            
            shap_data = self.shap_values[target]
            
            # Find top 2 most important features
            mean_abs_shap = np.abs(shap_data['values']).mean(0)
            top_2_idx = np.argsort(mean_abs_shap)[-2:]
            
            feature1_idx, feature2_idx = top_2_idx[1], top_2_idx[0]  # Most important first
            feature1_name = shap_data['feature_names'][feature1_idx]
            feature2_name = shap_data['feature_names'][feature2_idx]
            
            # Create interaction plot
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
            
            # Plot 1: Feature 1 vs SHAP values, colored by Feature 2
            feature1_values = shap_data['data'][:, feature1_idx]
            feature1_shap = shap_data['values'][:, feature1_idx]
            feature2_values = shap_data['data'][:, feature2_idx]
            
            scatter1 = ax1.scatter(feature1_values, feature1_shap, 
                                 c=feature2_values, cmap='viridis', alpha=0.7, s=50)
            ax1.set_xlabel(f'{feature1_name} Value', fontsize=12)
            ax1.set_ylabel(f'SHAP Value for {feature1_name}', fontsize=12)
            ax1.set_title(f'Feature Interaction: {feature1_name}\n(Colored by {feature2_name})', 
                         fontweight='bold', fontsize=12)
            ax1.grid(True, alpha=0.3)
            plt.colorbar(scatter1, ax=ax1, label=f'{feature2_name} Value')
            
            # Plot 2: Feature 2 vs SHAP values, colored by Feature 1
            feature2_shap = shap_data['values'][:, feature2_idx]
            
            scatter2 = ax2.scatter(feature2_values, feature2_shap, 
                                 c=feature1_values, cmap='plasma', alpha=0.7, s=50)
            ax2.set_xlabel(f'{feature2_name} Value', fontsize=12)
            ax2.set_ylabel(f'SHAP Value for {feature2_name}', fontsize=12)
            ax2.set_title(f'Feature Interaction: {feature2_name}\n(Colored by {feature1_name})', 
                         fontweight='bold', fontsize=12)
            ax2.grid(True, alpha=0.3)
            plt.colorbar(scatter2, ax=ax2, label=f'{feature1_name} Value')
            
            # Plot 3: 2D feature space colored by prediction
            predictions = shap_data['expected_value'] + shap_data['values'].sum(1)
            
            scatter3 = ax3.scatter(feature1_values, feature2_values, 
                                 c=predictions, cmap='RdYlBu_r', alpha=0.7, s=50)
            ax3.set_xlabel(f'{feature1_name} Value', fontsize=12)
            ax3.set_ylabel(f'{feature2_name} Value', fontsize=12)
            ax3.set_title(f'Feature Space: {feature1_name} vs {feature2_name}\n(Colored by {target} Prediction)', 
                         fontweight='bold', fontsize=12)
            ax3.grid(True, alpha=0.3)
            plt.colorbar(scatter3, ax=ax3, label=f'{target} Prediction')
            
            # Plot 4: SHAP interaction between top 2 features
            interaction_values = shap_data['values'][:, feature1_idx] * shap_data['values'][:, feature2_idx]
            
            scatter4 = ax4.scatter(feature1_values, feature2_values, 
                                 c=interaction_values, cmap='RdBu_r', alpha=0.7, s=50)
            ax4.set_xlabel(f'{feature1_name} Value', fontsize=12)
            ax4.set_ylabel(f'{feature2_name} Value', fontsize=12)
            ax4.set_title(f'SHAP Interaction Effect\n{feature1_name} × {feature2_name}', 
                         fontweight='bold', fontsize=12)
            ax4.grid(True, alpha=0.3)
            plt.colorbar(scatter4, ax=ax4, label='Interaction Strength')
            
            plt.suptitle(f'Feature Interaction Analysis - {target}', 
                        fontsize=16, fontweight='bold', y=0.98)
            plt.tight_layout()
            plt.savefig(f'SHAP_Interaction_{target}.png', dpi=300, bbox_inches='tight')
            plt.show()

if __name__ == "__main__":
    # Create analysis instance
    analyzer = AdvancedSHAPAnalysis()
    
    # Load and preprocess data
    X = analyzer.load_and_preprocess_data()
    
    # Train models for all targets
    analyzer.train_models_for_all_targets()
    
    # Create force plots for all targets
    analyzer.create_force_plots_for_all_targets()
    
    # Create feature interaction plots
    analyzer.create_feature_interaction_plots()
    
    print("\n" + "=" * 80)
    print("Advanced SHAP Analysis Complete!")
    print("=" * 80)
    print("Generated files for each target variable:")
    for target in analyzer.target_variables:
        print(f"- SHAP_Force_Plot_{target}.png (Force plot visualization)")
        print(f"- SHAP_Interaction_{target}.png (Feature interaction analysis)")
    
    print(f"\nTotal files generated: {len(analyzer.target_variables) * 2}")
    print("All advanced SHAP analyses completed successfully!")
