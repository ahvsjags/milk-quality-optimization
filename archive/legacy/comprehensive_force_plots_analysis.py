#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Force Plots Analysis using shap.plots.force
Learning from SHAP repository: https://github.com/shap/shap.git

This script demonstrates various force plot techniques:
1. shap.plots.force() for individual predictions
2. shap.plots.force() for multiple predictions (training set visualization)
3. Waterfall plots as alternative force plot representation
4. Decision plots for detailed feature contribution analysis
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Initialize SHAP
shap.initjs()

class ComprehensiveForceAnalysis:
    """Comprehensive force plot analysis using various SHAP visualization methods"""
    
    def __init__(self, data_path='yc.csv'):
        self.data_path = data_path
        self.df = None
        self.target_variables = ['Protein', 'Fat', 'Carbohydrate', 'Milky', 'Fatty', 
                               'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
        self.models = {}
        self.explainers = {}
        self.shap_data = {}
        
    def load_and_prepare_data(self):
        """Load and prepare data for analysis"""
        print("Loading data...")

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

        # Get feature columns
        feature_columns = [col for col in self.df.columns if col not in self.target_variables]
        X = self.df[feature_columns]

        print(f"Data shape: {self.df.shape}")
        print(f"Features: {len(feature_columns)}")

        return X, feature_columns
    
    def train_and_explain_models(self):
        """Train models and create SHAP explainers for all targets"""
        print("\nTraining models and creating SHAP explainers...")
        
        X, feature_columns = self.load_and_prepare_data()
        
        for target in self.target_variables:
            print(f"Processing {target}...")
            
            y = self.df[target]
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Feature selection
            selector = SelectKBest(score_func=f_regression, k=min(30, X_train.shape[1]))
            X_train_selected = selector.fit_transform(X_train_scaled, y_train)
            X_test_selected = selector.transform(X_test_scaled)
            
            # Get selected feature names
            selected_features = X_train.columns[selector.get_support()].tolist()
            
            # Train Random Forest model (good for SHAP TreeExplainer)
            model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train_selected, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test_selected)
            r2 = r2_score(y_test, y_pred)
            print(f"  R² Score: {r2:.4f}")
            
            # Create SHAP explainer
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test_selected)
            
            # Store everything
            self.models[target] = model
            self.explainers[target] = explainer
            self.shap_data[target] = {
                'explainer': explainer,
                'shap_values': shap_values,
                'X_test': X_test_selected,
                'y_test': y_test,
                'feature_names': selected_features,
                'expected_value': explainer.expected_value
            }
    
    def create_individual_force_plots(self):
        """Create force plots for individual predictions"""
        print("\nCreating individual force plots...")
        
        for target in self.target_variables:
            print(f"Creating individual force plot for {target}...")
            
            data = self.shap_data[target]
            
            # Select interesting samples (highest and lowest predictions)
            predictions = self.models[target].predict(data['X_test'])
            high_idx = np.argmax(predictions)
            low_idx = np.argmin(predictions)
            median_idx = np.argsort(predictions)[len(predictions)//2]
            
            sample_indices = [high_idx, median_idx, low_idx]
            sample_labels = ['Highest', 'Median', 'Lowest']
            
            for idx, (sample_idx, label) in enumerate(zip(sample_indices, sample_labels)):
                try:
                    # Create force plot
                    plt.figure(figsize=(16, 6))
                    
                    # Use shap.plots.force with matplotlib=True
                    shap.plots.force(
                        data['expected_value'],
                        data['shap_values'][sample_idx],
                        data['X_test'][sample_idx],
                        feature_names=data['feature_names'],
                        matplotlib=True,
                        show=False
                    )
                    
                    plt.title(f'Force Plot - {target} ({label} Prediction)\n'
                             f'Prediction: {predictions[sample_idx]:.3f}, '
                             f'Actual: {data["y_test"].iloc[sample_idx]:.3f}',
                             fontsize=14, fontweight='bold', pad=20)
                    
                    plt.tight_layout()
                    plt.savefig(f'Force_Plot_{target}_{label}.png', 
                               dpi=300, bbox_inches='tight')
                    plt.close()
                    
                except Exception as e:
                    print(f"  Error with {target} {label}: {e}")
                    # Create alternative visualization
                    self._create_alternative_force_plot(target, sample_idx, label, data)
    
    def create_multiple_force_plots(self):
        """Create force plots showing multiple predictions simultaneously"""
        print("\nCreating multiple prediction force plots...")
        
        for target in self.target_variables:
            print(f"Creating multiple force plot for {target}...")
            
            data = self.shap_data[target]
            
            try:
                # Select first 20 samples for visualization
                n_samples = min(20, len(data['shap_values']))
                
                # Create the multiple force plot
                plt.figure(figsize=(16, 10))
                
                shap.plots.force(
                    data['expected_value'],
                    data['shap_values'][:n_samples],
                    data['X_test'][:n_samples],
                    feature_names=data['feature_names'],
                    matplotlib=True,
                    show=False
                )
                
                plt.title(f'Multiple Force Plots - {target}\n'
                         f'Showing {n_samples} predictions from test set',
                         fontsize=14, fontweight='bold', pad=20)
                
                plt.tight_layout()
                plt.savefig(f'Multiple_Force_Plot_{target}.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
            except Exception as e:
                print(f"  Error with multiple force plot for {target}: {e}")
    
    def create_waterfall_plots(self):
        """Create waterfall plots as alternative force plot representation"""
        print("\nCreating waterfall plots...")
        
        for target in self.target_variables:
            print(f"Creating waterfall plot for {target}...")
            
            data = self.shap_data[target]
            
            # Select a representative sample
            predictions = self.models[target].predict(data['X_test'])
            median_idx = np.argsort(predictions)[len(predictions)//2]
            
            try:
                plt.figure(figsize=(12, 8))
                
                shap.plots.waterfall(
                    shap.Explanation(
                        values=data['shap_values'][median_idx],
                        base_values=data['expected_value'],
                        data=data['X_test'][median_idx],
                        feature_names=data['feature_names']
                    ),
                    show=False
                )
                
                plt.title(f'Waterfall Plot - {target}\n'
                         f'Feature contributions to prediction',
                         fontsize=14, fontweight='bold')
                
                plt.tight_layout()
                plt.savefig(f'Waterfall_Plot_{target}.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
            except Exception as e:
                print(f"  Error with waterfall plot for {target}: {e}")
    
    def create_decision_plots(self):
        """Create decision plots for detailed feature contribution analysis"""
        print("\nCreating decision plots...")
        
        for target in self.target_variables:
            print(f"Creating decision plot for {target}...")
            
            data = self.shap_data[target]
            
            try:
                # Select first 10 samples
                n_samples = min(10, len(data['shap_values']))
                
                plt.figure(figsize=(12, 8))
                
                shap.decision_plot(
                    data['expected_value'],
                    data['shap_values'][:n_samples],
                    data['feature_names'],
                    show=False
                )
                
                plt.title(f'Decision Plot - {target}\n'
                         f'Feature contribution paths for {n_samples} predictions',
                         fontsize=14, fontweight='bold')
                
                plt.tight_layout()
                plt.savefig(f'Decision_Plot_{target}.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
            except Exception as e:
                print(f"  Error with decision plot for {target}: {e}")
    
    def _create_alternative_force_plot(self, target, sample_idx, label, data):
        """Create alternative force plot when shap.plots.force fails"""
        plt.figure(figsize=(14, 8))
        
        shap_values = data['shap_values'][sample_idx]
        feature_names = data['feature_names']
        
        # Sort by absolute SHAP value
        sorted_indices = np.argsort(np.abs(shap_values))[::-1][:15]
        
        # Create horizontal bar plot
        colors = ['#ff0051' if val > 0 else '#008bfb' for val in shap_values[sorted_indices]]
        
        plt.barh(range(len(sorted_indices)), shap_values[sorted_indices], color=colors)
        plt.yticks(range(len(sorted_indices)), [feature_names[i] for i in sorted_indices])
        plt.xlabel(f'SHAP Value (Impact on {target} Prediction)')
        plt.title(f'Alternative Force Plot - {target} ({label})\n'
                 f'Red: Positive Impact, Blue: Negative Impact',
                 fontweight='bold', fontsize=14)
        
        plt.axvline(x=0, color='black', linestyle='--', alpha=0.7)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(f'Alternative_Force_Plot_{target}_{label}.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()

def main():
    """Main execution function"""
    print("Comprehensive Force Plots Analysis")
    print("=" * 60)
    print("Learning from SHAP: https://github.com/shap/shap.git")
    print("Target Variables: Protein, Fat, Carbohydrate, Milky, Fatty,")
    print("                  Cooked, Oxidized, Sweet, Fresh, Preference")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = ComprehensiveForceAnalysis()
    
    # Train models and create explainers
    analyzer.train_and_explain_models()
    
    # Create various types of force plots
    analyzer.create_individual_force_plots()
    analyzer.create_multiple_force_plots()
    analyzer.create_waterfall_plots()
    analyzer.create_decision_plots()
    
    print("\n" + "=" * 60)
    print("Comprehensive Force Plots Analysis Complete!")
    print("=" * 60)
    print("Generated files:")
    for target in analyzer.target_variables:
        print(f"- Force_Plot_{target}_[Highest/Median/Lowest].png")
        print(f"- Multiple_Force_Plot_{target}.png")
        print(f"- Waterfall_Plot_{target}.png")
        print(f"- Decision_Plot_{target}.png")
    
    print("\nAll force plot analyses completed successfully!")

if __name__ == "__main__":
    main()
