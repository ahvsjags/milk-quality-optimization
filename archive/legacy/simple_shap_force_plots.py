#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple and Robust SHAP Force Plot Analysis
Learning from SHAP repository: https://github.com/shap/shap.git

This script creates force plots for all target variables:
Protein, Fat, Carbohydrate, Milky, Fatty, Cooked, Oxidized, Sweet, Fresh, Preference

Features:
1. Individual sample force plots using shap.plots.force()
2. Interactive HTML force plots for multiple samples
3. Custom matplotlib-based force plot visualizations
4. Robust error handling and data preprocessing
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'Arial',
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

class SimpleSHAPForceAnalysis:
    """Simple and robust SHAP force plot analysis"""
    
    def __init__(self, data_path='yc.csv'):
        self.data_path = data_path
        self.df = None
        self.target_variables = ['Protein', 'Fat', 'Carbohydrate', 'Milky', 'Fatty', 
                               'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
        self.results = {}
        
    def load_and_clean_data(self):
        """Load and clean the data"""
        print("Loading and cleaning data...")
        
        # Try different encodings
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                self.df = pd.read_csv(self.data_path, encoding=encoding)
                print(f"Successfully loaded data with {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("Could not load CSV file with any encoding")
        
        print(f"Original data shape: {self.df.shape}")
        
        # Clean data
        # Fill missing values with median
        numeric_columns = self.df.select_dtypes(include=[np.number]).columns
        self.df[numeric_columns] = self.df[numeric_columns].fillna(self.df[numeric_columns].median())
        
        # Get feature columns
        feature_columns = [col for col in self.df.columns if col not in self.target_variables]
        X = self.df[feature_columns].select_dtypes(include=[np.number])
        
        print(f"Cleaned data shape: {X.shape}")
        print(f"Number of features: {X.shape[1]}")
        
        return X
    
    def analyze_target(self, target):
        """Analyze a single target variable"""
        print(f"\nAnalyzing {target}...")
        
        X = self.load_and_clean_data()
        y = self.df[target]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Use only top 20 features to avoid overfitting
        feature_importance = np.abs(np.corrcoef(X_train_scaled.T, y_train)[:-1, -1])
        top_features = np.argsort(feature_importance)[-20:]
        
        X_train_selected = X_train_scaled[:, top_features]
        X_test_selected = X_test_scaled[:, top_features]
        selected_feature_names = X.columns[top_features].tolist()
        
        # Train model
        model = RandomForestRegressor(
            n_estimators=50,
            max_depth=8,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train_selected, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test_selected)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        print(f"  R² Score: {r2:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_selected)
        
        # Store results
        self.results[target] = {
            'model': model,
            'explainer': explainer,
            'shap_values': shap_values,
            'X_test': X_test_selected,
            'y_test': y_test,
            'feature_names': selected_feature_names,
            'expected_value': explainer.expected_value,
            'r2_score': r2,
            'rmse': rmse
        }
        
        return self.results[target]
    
    def create_individual_force_plots(self, target):
        """Create individual force plots for a target"""
        print(f"Creating individual force plots for {target}...")
        
        data = self.results[target]
        
        # Select interesting samples
        predictions = data['model'].predict(data['X_test'])
        high_idx = np.argmax(predictions)
        low_idx = np.argmin(predictions)
        
        samples = [
            (high_idx, 'Highest'),
            (low_idx, 'Lowest'),
            (0, 'First')  # Just use first sample as example
        ]
        
        for sample_idx, label in samples:
            try:
                # Create single sample force plot
                plt.figure(figsize=(14, 6))
                
                shap.plots.force(
                    data['expected_value'],
                    data['shap_values'][sample_idx],
                    data['X_test'][sample_idx],
                    feature_names=data['feature_names'],
                    matplotlib=True,
                    show=False
                )
                
                plt.title(f'SHAP Force Plot - {target} ({label} Prediction)\n'
                         f'Prediction: {predictions[sample_idx]:.3f}',
                         fontsize=12, fontweight='bold', pad=20)
                
                plt.tight_layout()
                plt.savefig(f'SHAP_Force_Plot_{target}_{label}.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
                print(f"  ✓ {label} force plot saved")
                
            except Exception as e:
                print(f"  ⚠ Error with {label} plot: {e}")
                # Create custom plot as fallback
                self._create_custom_force_plot(target, sample_idx, label, data)
    
    def create_interactive_force_plots(self, target):
        """Create interactive HTML force plots"""
        print(f"Creating interactive force plot for {target}...")
        
        data = self.results[target]
        
        try:
            # Create interactive force plot for first 50 samples
            n_samples = min(50, len(data['shap_values']))
            
            force_plot = shap.force_plot(
                data['expected_value'],
                data['shap_values'][:n_samples],
                data['X_test'][:n_samples],
                feature_names=data['feature_names']
            )
            
            # Save as HTML
            shap.save_html(f'SHAP_Interactive_Force_Plot_{target}.html', force_plot)
            print(f"  ✓ Interactive force plot saved for {target}")
            
        except Exception as e:
            print(f"  ⚠ Error creating interactive plot for {target}: {e}")
    
    def _create_custom_force_plot(self, target, sample_idx, label, data):
        """Create custom force plot as fallback"""
        plt.figure(figsize=(12, 8))
        
        shap_vals = data['shap_values'][sample_idx]
        feature_names = data['feature_names']
        expected_value = float(data['expected_value'])
        
        # Sort by absolute SHAP value
        sorted_indices = np.argsort(np.abs(shap_vals))[::-1][:15]
        
        # Create horizontal bar plot
        colors = ['#ff0051' if val > 0 else '#008bfb' for val in shap_vals[sorted_indices]]
        
        plt.barh(range(len(sorted_indices)), shap_vals[sorted_indices], color=colors)
        plt.yticks(range(len(sorted_indices)), [feature_names[i] for i in sorted_indices])
        plt.xlabel(f'SHAP Value (Impact on {target} Prediction)')
        plt.title(f'Custom Force Plot - {target} ({label})\n'
                 f'Base Value: {expected_value:.3f}',
                 fontweight='bold', fontsize=12)
        
        plt.axvline(x=0, color='black', linestyle='--', alpha=0.7)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(f'SHAP_Custom_Force_Plot_{target}_{label}.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Custom {label} force plot saved")
    
    def run_complete_analysis(self):
        """Run complete analysis for all targets"""
        print("Starting complete SHAP force plot analysis...")
        print("=" * 60)
        
        for target in self.target_variables:
            try:
                # Analyze target
                self.analyze_target(target)
                
                # Create force plots
                self.create_individual_force_plots(target)
                self.create_interactive_force_plots(target)
                
            except Exception as e:
                print(f"Error analyzing {target}: {e}")
                continue
        
        # Create summary
        self._create_summary()
    
    def _create_summary(self):
        """Create analysis summary"""
        print("\nCreating analysis summary...")
        
        summary_data = []
        for target, data in self.results.items():
            summary_data.append({
                'Target': target,
                'R2_Score': data['r2_score'],
                'RMSE': data['rmse'],
                'Features_Used': len(data['feature_names']),
                'Test_Samples': len(data['y_test'])
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv('SHAP_Force_Plot_Analysis_Summary.csv', index=False)
        
        print("Analysis Summary:")
        print(summary_df.to_string(index=False))
        print("\n✓ Summary saved to SHAP_Force_Plot_Analysis_Summary.csv")

def main():
    """Main execution function"""
    print("Simple SHAP Force Plot Analysis")
    print("=" * 50)
    print("Learning from: https://github.com/shap/shap.git")
    print("Targets: Protein, Fat, Carbohydrate, Milky, Fatty,")
    print("         Cooked, Oxidized, Sweet, Fresh, Preference")
    print("=" * 50)
    
    # Run analysis
    analyzer = SimpleSHAPForceAnalysis()
    analyzer.run_complete_analysis()
    
    print("\n" + "=" * 50)
    print("SHAP Force Plot Analysis Complete!")
    print("=" * 50)
    print("Generated files:")
    print("- Individual force plots: SHAP_Force_Plot_[Target]_[Sample].png")
    print("- Interactive plots: SHAP_Interactive_Force_Plot_[Target].html")
    print("- Custom plots: SHAP_Custom_Force_Plot_[Target]_[Sample].png")
    print("- Summary: SHAP_Force_Plot_Analysis_Summary.csv")
    print("\nOpen HTML files in browser for interactive exploration!")

if __name__ == "__main__":
    main()
