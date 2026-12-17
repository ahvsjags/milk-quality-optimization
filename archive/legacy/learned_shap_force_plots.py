#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SHAP Force Plots Implementation
Based on learning from SHAP repository: https://github.com/shap/shap.git

This script implements force plots for all target variables in yc.csv:
Protein, Fat, Carbohydrate, Milky, Fatty, Cooked, Oxidized, Sweet, Fresh, Preference

Key learnings from SHAP repository:
1. shap.plots.force() for individual and multiple predictions
2. shap.force_plot() for interactive HTML visualizations
3. TreeExplainer for tree-based models
4. Proper handling of expected_value and shap_values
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
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Set style for better plots
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'Arial',
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# Initialize SHAP for Jupyter notebooks (if available)
try:
    shap.initjs()
except:
    pass

class LearnedSHAPForceAnalysis:
    """SHAP Force Plot Analysis based on learning from official SHAP repository"""
    
    def __init__(self, data_path='yc.csv'):
        self.data_path = data_path
        self.df = None
        self.target_variables = ['Protein', 'Fat', 'Carbohydrate', 'Milky', 'Fatty', 
                               'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
        self.models = {}
        self.explainers = {}
        self.shap_results = {}
        
    def load_and_clean_data(self):
        """Load and clean the milk modeling data"""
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
        
        # Clean data - handle missing values
        numeric_columns = self.df.select_dtypes(include=[np.number]).columns
        self.df[numeric_columns] = self.df[numeric_columns].fillna(self.df[numeric_columns].median())
        
        # Get feature columns (exclude target variables)
        feature_columns = [col for col in self.df.columns if col not in self.target_variables]
        X = self.df[feature_columns].select_dtypes(include=[np.number])
        
        print(f"Cleaned data shape: {X.shape}")
        print(f"Number of features: {X.shape[1]}")
        
        return X
    
    def train_model_and_explain(self, target):
        """Train model and create SHAP explainer for a specific target"""
        print(f"\nTraining model and creating SHAP explainer for {target}...")
        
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
        
        # Select top features by correlation to avoid overfitting
        correlations = np.abs(np.corrcoef(X_train_scaled.T, y_train)[:-1, -1])
        top_features = np.argsort(correlations)[-25:]  # Top 25 features
        
        X_train_selected = X_train_scaled[:, top_features]
        X_test_selected = X_test_scaled[:, top_features]
        feature_names = X.columns[top_features].tolist()
        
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
        
        print(f"  Model Performance:")
        print(f"    R² Score: {r2:.4f}")
        print(f"    RMSE: {rmse:.4f}")
        
        # Create SHAP explainer (TreeExplainer for tree-based models)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_selected)
        
        # Store results
        self.models[target] = model
        self.explainers[target] = explainer
        self.shap_results[target] = {
            'explainer': explainer,
            'shap_values': shap_values,
            'X_test': X_test_selected,
            'y_test': y_test,
            'feature_names': feature_names,
            'expected_value': explainer.expected_value,
            'predictions': y_pred,
            'r2_score': r2,
            'rmse': rmse
        }
        
        return self.shap_results[target]
    
    def create_individual_force_plots(self, target):
        """Create individual force plots using shap.plots.force()"""
        print(f"Creating individual force plots for {target}...")
        
        if target not in self.shap_results:
            self.train_model_and_explain(target)
        
        data = self.shap_results[target]
        predictions = data['predictions']
        
        # Select interesting samples for visualization
        high_idx = np.argmax(predictions)
        low_idx = np.argmin(predictions)
        median_idx = np.argsort(predictions)[len(predictions)//2]
        
        samples = [
            (high_idx, 'Highest'),
            (median_idx, 'Median'),
            (low_idx, 'Lowest')
        ]
        
        for sample_idx, label in samples:
            try:
                plt.figure(figsize=(16, 6))
                
                # Key learning: Use shap.plots.force with matplotlib=True for static plots
                shap.plots.force(
                    data['expected_value'],
                    data['shap_values'][sample_idx],
                    data['X_test'][sample_idx],
                    feature_names=data['feature_names'],
                    matplotlib=True,
                    show=False
                )
                
                plt.title(f'SHAP Force Plot - {target} ({label} Prediction)\n'
                         f'Prediction: {predictions[sample_idx]:.3f}, '
                         f'Expected Value: {data["expected_value"]:.3f}',
                         fontsize=12, fontweight='bold', pad=20)
                
                plt.tight_layout()
                plt.savefig(f'Learned_Force_Plot_{target}_{label}.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
                print(f"  ✓ Saved force plot for {label} prediction")
                
            except Exception as e:
                print(f"  ⚠ Error creating force plot for {label}: {e}")
                # Create fallback visualization
                self._create_fallback_force_plot(target, sample_idx, label, data)
    
    def create_interactive_force_plots(self, target):
        """Create interactive HTML force plots using shap.force_plot()"""
        print(f"Creating interactive force plot for {target}...")
        
        if target not in self.shap_results:
            self.train_model_and_explain(target)
        
        data = self.shap_results[target]
        
        try:
            # Key learning: Use shap.force_plot for interactive HTML visualizations
            n_samples = min(50, len(data['shap_values']))
            
            force_plot = shap.force_plot(
                data['expected_value'],
                data['shap_values'][:n_samples],
                data['X_test'][:n_samples],
                feature_names=data['feature_names']
            )
            
            # Save as interactive HTML
            shap.save_html(f'Learned_Interactive_Force_Plot_{target}.html', force_plot)
            print(f"  ✓ Saved interactive force plot showing {n_samples} predictions")
            
        except Exception as e:
            print(f"  ⚠ Error creating interactive force plot: {e}")
    
    def create_training_set_visualization(self, target):
        """Demonstrate training set visualization concept"""
        print(f"Creating training set visualization concept for {target}...")
        
        if target not in self.shap_results:
            self.train_model_and_explain(target)
        
        data = self.shap_results[target]
        
        try:
            # Use test set as proxy for training set demonstration
            # In practice, you would compute SHAP values for the entire training set
            n_samples = min(100, len(data['shap_values']))
            
            print(f"  Note: This demonstrates visualizing {n_samples} predictions")
            print(f"  In practice, you would use the full training set for pattern analysis")
            
            force_plot = shap.force_plot(
                data['expected_value'],
                data['shap_values'][:n_samples],
                data['X_test'][:n_samples],
                feature_names=data['feature_names']
            )
            
            shap.save_html(f'Learned_Training_Set_Concept_{target}.html', force_plot)
            print(f"  ✓ Saved training set visualization concept")
            
        except Exception as e:
            print(f"  ⚠ Error creating training set visualization: {e}")
    
    def _create_fallback_force_plot(self, target, sample_idx, label, data):
        """Create fallback force plot when shap.plots.force fails"""
        plt.figure(figsize=(14, 8))
        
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
        plt.title(f'Fallback Force Plot - {target} ({label})\n'
                 f'Base Value: {expected_value:.3f} (Red: Positive, Blue: Negative)',
                 fontweight='bold', fontsize=12)
        
        plt.axvline(x=0, color='black', linestyle='--', alpha=0.7)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(f'Learned_Fallback_Force_Plot_{target}_{label}.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Created fallback force plot for {label}")
    
    def run_complete_analysis(self):
        """Run complete SHAP force plot analysis for all targets"""
        print("Starting Complete SHAP Force Plot Analysis")
        print("=" * 60)
        print("Based on learning from: https://github.com/shap/shap.git")
        print("Implementing: shap.plots.force() and shap.force_plot()")
        print("=" * 60)
        
        summary_data = []
        
        for target in self.target_variables:
            try:
                print(f"\n{'='*20} {target} {'='*20}")
                
                # Train model and create explainer
                result = self.train_model_and_explain(target)
                
                # Create various force plot visualizations
                self.create_individual_force_plots(target)
                self.create_interactive_force_plots(target)
                self.create_training_set_visualization(target)
                
                # Collect summary data
                summary_data.append({
                    'Target': target,
                    'R2_Score': result['r2_score'],
                    'RMSE': result['rmse'],
                    'Features_Used': len(result['feature_names']),
                    'Test_Samples': len(result['y_test'])
                })
                
            except Exception as e:
                print(f"Error analyzing {target}: {e}")
                continue
        
        # Create and save summary
        self._create_summary(summary_data)
        
        print("\n" + "=" * 60)
        print("Complete SHAP Force Plot Analysis Finished!")
        print("=" * 60)
        self._print_results_summary()
    
    def _create_summary(self, summary_data):
        """Create analysis summary"""
        print("\nCreating analysis summary...")
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv('Learned_SHAP_Force_Plot_Summary.csv', index=False)
        
        print("\nAnalysis Summary:")
        print(summary_df.to_string(index=False))
        print("\n✓ Summary saved to Learned_SHAP_Force_Plot_Summary.csv")
    
    def _print_results_summary(self):
        """Print summary of generated files"""
        print("Generated Files:")
        print("\n1. Individual Force Plots (PNG):")
        for target in self.target_variables:
            if target in self.shap_results:
                print(f"   - Learned_Force_Plot_{target}_[Highest/Median/Lowest].png")
        
        print("\n2. Interactive Force Plots (HTML):")
        for target in self.target_variables:
            if target in self.shap_results:
                print(f"   - Learned_Interactive_Force_Plot_{target}.html")
        
        print("\n3. Training Set Visualization Concepts (HTML):")
        for target in self.target_variables:
            if target in self.shap_results:
                print(f"   - Learned_Training_Set_Concept_{target}.html")
        
        print("\n4. Summary:")
        print("   - Learned_SHAP_Force_Plot_Summary.csv")
        
        print("\n" + "=" * 60)
        print("Key SHAP Techniques Implemented:")
        print("✓ shap.plots.force() for individual prediction explanations")
        print("✓ shap.force_plot() for interactive HTML visualizations")
        print("✓ TreeExplainer for tree-based model explanations")
        print("✓ Training set visualization concepts")
        print("✓ Proper handling of expected_value and shap_values")
        print("\nOpen HTML files in browser for interactive exploration!")

def main():
    """Main execution function"""
    analyzer = LearnedSHAPForceAnalysis()
    analyzer.run_complete_analysis()

if __name__ == "__main__":
    main()
