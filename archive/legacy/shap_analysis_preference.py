#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SHAP Explainability Analysis for Milk Preference Prediction
Focused analysis on the best performing model for Preference prediction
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

class PreferenceSHAPAnalysis:
    """SHAP analysis for Preference prediction"""
    
    def __init__(self, data_path='yc.csv'):
        self.data_path = data_path
        self.df = None
        self.model = None
        self.scaler = None
        self.feature_selector = None
        self.X_train_selected = None
        self.X_test_selected = None
        self.y_train = None
        self.y_test = None
        self.selected_features = None
        
    def load_and_preprocess_data(self):
        """Load and preprocess data"""
        print("=" * 60)
        print("SHAP Analysis for Preference Prediction")
        print("=" * 60)
        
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
        
        # Separate features and target
        target_variables = ['Protein', 'Fat', 'Carbohydrate', 'Milky', 'Fatty', 
                           'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
        chemical_features = [col for col in self.df.columns if col not in target_variables]
        
        self.X = self.df[chemical_features].copy()
        self.y = self.df['Preference'].copy()
        
        print(f"Number of chemical features: {len(chemical_features)}")
        print(f"Target variable: Preference (range: {self.y.min():.2f} - {self.y.max():.2f})")
        
        return self.X, self.y
    
    def train_best_model(self):
        """Train the best model based on previous analysis"""
        print("\nTraining Best Model (SVR with RBF kernel)...")
        
        # Split data (7:3 ratio)
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.3, random_state=42, shuffle=True
        )
        
        # Feature scaling
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Feature selection (top 30 features)
        self.feature_selector = SelectKBest(f_regression, k=30)
        self.X_train_selected = self.feature_selector.fit_transform(X_train_scaled, y_train)
        self.X_test_selected = self.feature_selector.transform(X_test_scaled)
        
        # Get selected feature names
        self.selected_features = self.X.columns[self.feature_selector.get_support()].tolist()
        
        # Train optimized SVR model
        self.model = SVR(kernel='rbf', C=5.0, epsilon=0.2, gamma=0.01)
        self.model.fit(self.X_train_selected, y_train)
        
        # Store train/test data
        self.y_train = y_train
        self.y_test = y_test
        
        # Evaluate model
        y_pred = self.model.predict(self.X_test_selected)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        print(f"Model Performance:")
        print(f"  Test R² = {r2:.4f}")
        print(f"  Test RMSE = {rmse:.4f}")
        print(f"  Selected Features: {len(self.selected_features)}")
        
        return self.model
    
    def create_shap_analysis(self):
        """Create comprehensive SHAP analysis"""
        print("\nCreating SHAP Analysis...")
        
        # Create SHAP explainer (using a subset for efficiency)
        background_data = self.X_train_selected[:50]  # Use 50 samples as background
        explainer = shap.KernelExplainer(self.model.predict, background_data)
        
        # Calculate SHAP values for test set (subset for visualization)
        test_subset = self.X_test_selected[:100]  # Analyze 100 test samples
        shap_values = explainer.shap_values(test_subset)
        
        print(f"SHAP values calculated for {len(test_subset)} samples")
        
        # Create comprehensive visualization
        self._create_shap_visualizations(shap_values, test_subset, explainer.expected_value)

        # Create additional advanced visualizations
        self._create_advanced_shap_plots(shap_values, test_subset, explainer.expected_value)

        return shap_values, explainer
    
    def _create_shap_visualizations(self, shap_values, test_data, expected_value):
        """Create SHAP visualizations"""
        
        # Figure 1: Comprehensive SHAP Analysis
        fig = plt.figure(figsize=(20, 16))
        
        # Panel A: Summary Plot (Beeswarm)
        plt.subplot(2, 3, 1)
        shap.summary_plot(
            shap_values, 
            test_data, 
            feature_names=self.selected_features,
            plot_type="dot",
            show=False,
            max_display=15
        )
        plt.title('A. Feature Impact Summary\n(Beeswarm Plot)', fontweight='bold', fontsize=14)
        
        # Panel B: Feature Importance (Bar)
        plt.subplot(2, 3, 2)
        shap.summary_plot(
            shap_values, 
            test_data, 
            feature_names=self.selected_features,
            plot_type="bar",
            show=False,
            max_display=15
        )
        plt.title('B. Feature Importance\n(Mean |SHAP Value|)', fontweight='bold', fontsize=14)
        
        # Panel C: Partial Dependence for Top Feature
        plt.subplot(2, 3, 3)
        mean_shap_abs = np.abs(shap_values).mean(0)
        top_feature_idx = np.argmax(mean_shap_abs)
        top_feature_name = self.selected_features[top_feature_idx]
        
        feature_values = test_data[:, top_feature_idx]
        shap_values_feature = shap_values[:, top_feature_idx]
        
        plt.scatter(feature_values, shap_values_feature, alpha=0.6, s=30, color='steelblue')
        plt.xlabel(f'{top_feature_name} Value', fontsize=12)
        plt.ylabel('SHAP Value', fontsize=12)
        plt.title(f'C. Partial Dependence\n{top_feature_name}', fontweight='bold', fontsize=14)
        plt.grid(True, alpha=0.3)
        
        # Panel D: Force Plot for Best Prediction
        plt.subplot(2, 3, 4)
        best_pred_idx = np.argmin(np.abs(self.model.predict(test_data) - self.y_test.iloc[:len(test_data)]))
        
        # Create a simple force plot visualization
        shap_vals_sample = shap_values[best_pred_idx]
        feature_vals_sample = test_data[best_pred_idx]
        
        # Sort by absolute SHAP value
        sorted_idx = np.argsort(np.abs(shap_vals_sample))[-10:]  # Top 10
        
        y_pos = np.arange(len(sorted_idx))
        colors = ['red' if val > 0 else 'blue' for val in shap_vals_sample[sorted_idx]]
        
        plt.barh(y_pos, shap_vals_sample[sorted_idx], color=colors, alpha=0.7)
        plt.yticks(y_pos, [self.selected_features[i] for i in sorted_idx])
        plt.xlabel('SHAP Value', fontsize=12)
        plt.title('D. Individual Prediction\nForce Plot (Top 10 Features)', fontweight='bold', fontsize=14)
        plt.grid(True, alpha=0.3)
        
        # Panel E: Feature Correlation Heatmap
        plt.subplot(2, 3, 5)
        top_10_idx = np.argsort(mean_shap_abs)[-10:]
        corr_matrix = np.corrcoef(test_data[:, top_10_idx].T)
        
        im = plt.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
        plt.xticks(range(len(top_10_idx)), [self.selected_features[i] for i in top_10_idx], 
                  rotation=45, ha='right', fontsize=10)
        plt.yticks(range(len(top_10_idx)), [self.selected_features[i] for i in top_10_idx], 
                  fontsize=10)
        plt.title('E. Top 10 Features\nCorrelation Matrix', fontweight='bold', fontsize=14)
        plt.colorbar(im, shrink=0.8)
        
        # Panel F: SHAP Value Distribution
        plt.subplot(2, 3, 6)
        shap_importance = np.abs(shap_values).mean(0)
        top_5_idx = np.argsort(shap_importance)[-5:]
        
        for i, idx in enumerate(top_5_idx):
            plt.hist(shap_values[:, idx], bins=20, alpha=0.6, 
                    label=self.selected_features[idx], density=True)
        
        plt.xlabel('SHAP Value', fontsize=12)
        plt.ylabel('Density', fontsize=12)
        plt.title('F. SHAP Value Distribution\n(Top 5 Features)', fontweight='bold', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.suptitle('SHAP Explainability Analysis for Milk Preference Prediction', 
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig('SHAP_Preference_Analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create individual detailed plots
        self._create_detailed_plots(shap_values, test_data)
    
    def _create_detailed_plots(self, shap_values, test_data):
        """Create detailed individual SHAP plots"""
        
        # Detailed Summary Plot
        plt.figure(figsize=(12, 10))
        shap.summary_plot(
            shap_values, 
            test_data, 
            feature_names=self.selected_features,
            show=False,
            max_display=20
        )
        plt.title('Detailed SHAP Summary Plot - Milk Preference Prediction', 
                 fontweight='bold', fontsize=16, pad=20)
        plt.tight_layout()
        plt.savefig('SHAP_Detailed_Summary.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Feature Importance Bar Plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values, 
            test_data, 
            feature_names=self.selected_features,
            plot_type="bar",
            show=False,
            max_display=20
        )
        plt.title('SHAP Feature Importance - Milk Preference Prediction', 
                 fontweight='bold', fontsize=16, pad=20)
        plt.tight_layout()
        plt.savefig('SHAP_Feature_Importance.png', dpi=300, bbox_inches='tight')
        plt.show()

if __name__ == "__main__":
    # Create analysis instance
    analyzer = PreferenceSHAPAnalysis()
    
    # Load and preprocess data
    X, y = analyzer.load_and_preprocess_data()
    
    # Train best model
    model = analyzer.train_best_model()
    
    # Create SHAP analysis
    shap_values, explainer = analyzer.create_shap_analysis()
    
    print("\n" + "=" * 60)
    print("SHAP Analysis Complete!")
    print("=" * 60)
    print("Generated files:")
    print("- SHAP_Preference_Analysis.png (6-panel comprehensive analysis)")
    print("- SHAP_Detailed_Summary.png (detailed summary plot)")
    print("- SHAP_Feature_Importance.png (feature importance bar plot)")
    print("\nAnalysis focused on Preference prediction with best performing model (SVR)")
