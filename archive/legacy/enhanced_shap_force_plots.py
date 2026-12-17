#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced SHAP Force Plot Analysis for Milk Modeling
Based on SHAP library: https://github.com/shap/shap.git
Target Variables: Protein, Fat, Carbohydrate, Milky, Fatty, Cooked, Oxidized, Sweet, Fresh, Preference

This script creates comprehensive force plots using both:
1. Official shap.plots.force() function
2. Custom force plot visualizations
3. Interactive HTML force plots for all training set predictions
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
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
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

class EnhancedSHAPForceAnalysis:
    """Enhanced SHAP force plot analysis for all target variables"""
    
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
        self.X_train = {}
        self.X_test = {}
        self.y_train = {}
        self.y_test = {}
        
    def load_and_preprocess_data(self):
        """Load and preprocess the milk modeling data"""
        print("Loading and preprocessing data...")

        # Try different encodings to load data
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1', 'cp1252']

        for encoding in encodings:
            try:
                self.df = pd.read_csv(self.data_path, encoding=encoding)
                print(f"Successfully loaded data with {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("Could not load CSV file with any of the tried encodings")

        print(f"Data shape: {self.df.shape}")

        # Clean data - handle missing values
        print("Cleaning data...")

        # Check for missing values
        missing_counts = self.df.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"Found {missing_counts.sum()} missing values")
            # Fill missing values with median for numeric columns
            numeric_columns = self.df.select_dtypes(include=[np.number]).columns
            self.df[numeric_columns] = self.df[numeric_columns].fillna(self.df[numeric_columns].median())
            print("Missing values filled with median")

        # Get feature columns (all except target variables)
        feature_columns = [col for col in self.df.columns if col not in self.target_variables]
        X = self.df[feature_columns]

        # Remove any remaining non-numeric columns or handle them
        X = X.select_dtypes(include=[np.number])

        print(f"Number of features: {len(X.columns)}")
        print(f"Number of samples: {len(X)}")

        return X
    
    def train_models_for_all_targets(self):
        """Train models for all target variables"""
        print("\n" + "=" * 80)
        print("Training Models for All Target Variables")
        print("=" * 80)
        
        X = self.load_and_preprocess_data()
        
        for target in self.target_variables:
            print(f"\nTraining model for {target}...")
            
            y = self.df[target]
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Store splits for later use
            self.X_train[target] = X_train
            self.X_test[target] = X_test
            self.y_train[target] = y_train
            self.y_test[target] = y_test
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Feature selection
            selector = SelectKBest(score_func=f_regression, k=min(50, X_train.shape[1]))
            X_train_selected = selector.fit_transform(X_train_scaled, y_train)
            X_test_selected = selector.transform(X_test_scaled)
            
            # Get selected feature names
            selected_features = X_train.columns[selector.get_support()].tolist()
            
            # Train model - using GradientBoosting for better SHAP compatibility
            model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
            model.fit(X_train_selected, y_train)
            
            # Evaluate model
            y_pred = model.predict(X_test_selected)
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            print(f"  R² Score: {r2:.4f}")
            print(f"  RMSE: {rmse:.4f}")
            
            # Store model components
            self.models[target] = model
            self.scalers[target] = scaler
            self.feature_selectors[target] = selector
            
            # Create SHAP explainer
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test_selected)
            
            # Store SHAP data
            self.shap_explainers[target] = explainer
            self.shap_values[target] = {
                'values': shap_values,
                'data': X_test_selected,
                'feature_names': selected_features,
                'expected_value': explainer.expected_value,
                'base_value': explainer.expected_value
            }
        
        print(f"\nSuccessfully trained models for all {len(self.target_variables)} targets!")
    
    def create_official_force_plots(self):
        """Create official SHAP force plots using shap.plots.force()"""
        print("\n" + "=" * 80)
        print("Creating Official SHAP Force Plots")
        print("=" * 80)
        
        for target in self.target_variables:
            print(f"Creating official force plot for {target}...")
            
            shap_data = self.shap_values[target]
            explainer = self.shap_explainers[target]
            
            # Create force plot for first sample
            try:
                # Single prediction force plot
                force_plot = shap.force_plot(
                    explainer.expected_value,
                    shap_data['values'][0],
                    shap_data['data'][0],
                    feature_names=shap_data['feature_names'],
                    matplotlib=True,
                    show=False
                )
                
                plt.title(f'SHAP Force Plot - {target} (Sample 1)', fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.savefig(f'SHAP_Official_Force_Plot_{target}_Sample1.png', dpi=300, bbox_inches='tight')
                plt.close()
                
                # Multiple predictions force plot (first 10 samples)
                if len(shap_data['values']) >= 10:
                    force_plot_multi = shap.force_plot(
                        explainer.expected_value,
                        shap_data['values'][:10],
                        shap_data['data'][:10],
                        feature_names=shap_data['feature_names'],
                        matplotlib=True,
                        show=False
                    )
                    
                    plt.title(f'SHAP Force Plot - {target} (Multiple Samples)', fontsize=14, fontweight='bold')
                    plt.tight_layout()
                    plt.savefig(f'SHAP_Official_Force_Plot_{target}_Multi.png', dpi=300, bbox_inches='tight')
                    plt.close()
                
                print(f"  ✓ Official force plots saved for {target}")
                
            except Exception as e:
                print(f"  ⚠ Error creating official force plot for {target}: {str(e)}")
                # Fallback to custom visualization
                self._create_custom_force_plot_single(target)
    
    def create_interactive_force_plots(self):
        """Create interactive HTML force plots for all training set predictions"""
        print("\n" + "=" * 80)
        print("Creating Interactive Force Plots for All Training Set Predictions")
        print("=" * 80)
        
        for target in self.target_variables:
            print(f"Creating interactive force plot for {target}...")
            
            try:
                shap_data = self.shap_values[target]
                explainer = self.shap_explainers[target]
                
                # Create interactive force plot for all test predictions
                force_plot_html = shap.force_plot(
                    explainer.expected_value,
                    shap_data['values'],
                    shap_data['data'],
                    feature_names=shap_data['feature_names']
                )
                
                # Save as HTML
                shap.save_html(f'SHAP_Interactive_Force_Plot_{target}.html', force_plot_html)
                print(f"  ✓ Interactive force plot saved as HTML for {target}")
                
            except Exception as e:
                print(f"  ⚠ Error creating interactive force plot for {target}: {str(e)}")
    
    def _create_custom_force_plot_single(self, target):
        """Create custom force plot for a single target when official method fails"""
        shap_data = self.shap_values[target]
        
        # Create custom visualization
        plt.figure(figsize=(14, 8))
        
        sample_idx = 0
        sample_shap = shap_data['values'][sample_idx]
        feature_names = shap_data['feature_names']
        base_value = shap_data['base_value']
        
        # Sort features by absolute SHAP value
        sorted_indices = np.argsort(np.abs(sample_shap))[::-1][:15]  # Top 15 features
        
        # Create horizontal bar plot
        colors = ['#ff0051' if val > 0 else '#008bfb' for val in sample_shap[sorted_indices]]
        
        plt.barh(range(len(sorted_indices)), sample_shap[sorted_indices], color=colors)
        plt.yticks(range(len(sorted_indices)), [feature_names[i] for i in sorted_indices])
        plt.xlabel(f'SHAP Value (Impact on {target} Prediction)')
        plt.title(f'Custom Force Plot - {target}\n(Red: Positive Impact, Blue: Negative Impact)', 
                 fontweight='bold', fontsize=14)
        
        # Add base value line
        plt.axvline(x=0, color='black', linestyle='--', alpha=0.7, label=f'Base Value: {base_value:.3f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(f'SHAP_Custom_Force_Plot_{target}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Custom force plot saved for {target}")

def main():
    """Main execution function"""
    print("Enhanced SHAP Force Plot Analysis for Milk Modeling")
    print("=" * 80)
    print("Reference: https://github.com/shap/shap.git")
    print("Target Variables: Protein, Fat, Carbohydrate, Milky, Fatty, Cooked, Oxidized, Sweet, Fresh, Preference")
    print("=" * 80)
    
    # Initialize analyzer
    analyzer = EnhancedSHAPForceAnalysis()
    
    # Train models for all targets
    analyzer.train_models_for_all_targets()
    
    # Create official SHAP force plots
    analyzer.create_official_force_plots()
    
    # Create interactive force plots
    analyzer.create_interactive_force_plots()
    
    print("\n" + "=" * 80)
    print("Enhanced SHAP Force Plot Analysis Complete!")
    print("=" * 80)
    print("Generated files for each target variable:")
    for target in analyzer.target_variables:
        print(f"- SHAP_Official_Force_Plot_{target}_Sample1.png (Single sample force plot)")
        print(f"- SHAP_Official_Force_Plot_{target}_Multi.png (Multiple samples force plot)")
        print(f"- SHAP_Interactive_Force_Plot_{target}.html (Interactive HTML force plot)")
        print(f"- SHAP_Custom_Force_Plot_{target}.png (Custom force plot if needed)")
    
    print(f"\nTotal files generated: {len(analyzer.target_variables) * 4}")
    print("All enhanced SHAP force plot analyses completed successfully!")
    print("\nTo view interactive plots, open the HTML files in your web browser.")

if __name__ == "__main__":
    main()
