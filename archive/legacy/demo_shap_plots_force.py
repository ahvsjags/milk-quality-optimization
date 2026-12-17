#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demonstration of shap.plots.force functionality
Learning from: https://github.com/shap/shap.git

This script demonstrates the key shap.plots.force functionality for:
1. Individual predictions
2. Multiple predictions (training set visualization)
3. Interactive HTML exports

Focus on the most important target variables: Protein, Fat, Fresh, Preference
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

class SHAPForceDemo:
    """Demonstration of shap.plots.force functionality"""
    
    def __init__(self):
        self.target_variables = ['Protein', 'Fat', 'Fresh', 'Preference']
        self.models = {}
        self.explainers = {}
        self.shap_data = {}
        
    def load_and_prepare_data(self):
        """Load and prepare the milk modeling data"""
        print("Loading and preparing data...")
        
        # Load data with encoding handling
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        for encoding in encodings:
            try:
                df = pd.read_csv('yc.csv', encoding=encoding)
                print(f"Data loaded with {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        
        # Clean data
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
        
        # Get features
        feature_columns = [col for col in df.columns if col not in self.target_variables]
        X = df[feature_columns].select_dtypes(include=[np.number])
        
        print(f"Data shape: {df.shape}")
        print(f"Features: {X.shape[1]}")
        
        return X, df
    
    def train_model_for_target(self, target, X, df):
        """Train model for a specific target"""
        print(f"\nTraining model for {target}...")
        
        y = df[target]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Select top 15 features by correlation
        correlations = np.abs(np.corrcoef(X_train_scaled.T, y_train)[:-1, -1])
        top_features = np.argsort(correlations)[-15:]
        
        X_train_selected = X_train_scaled[:, top_features]
        X_test_selected = X_test_scaled[:, top_features]
        feature_names = X.columns[top_features].tolist()
        
        # Train model
        model = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42)
        model.fit(X_train_selected, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test_selected)
        r2 = r2_score(y_test, y_pred)
        print(f"R² Score: {r2:.3f}")
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_selected)
        
        # Store results
        self.models[target] = model
        self.explainers[target] = explainer
        self.shap_data[target] = {
            'shap_values': shap_values,
            'X_test': X_test_selected,
            'y_test': y_test,
            'feature_names': feature_names,
            'expected_value': explainer.expected_value,
            'predictions': y_pred
        }
        
        return r2
    
    def demo_individual_force_plots(self, target):
        """Demonstrate individual force plots using shap.plots.force"""
        print(f"\n=== Individual Force Plots for {target} ===")
        
        data = self.shap_data[target]
        
        # Select interesting samples
        predictions = data['predictions']
        high_idx = np.argmax(predictions)
        low_idx = np.argmin(predictions)
        
        samples = [
            (high_idx, 'Highest'),
            (low_idx, 'Lowest'),
            (0, 'Example')
        ]
        
        for sample_idx, label in samples:
            print(f"Creating {label} prediction force plot...")
            
            try:
                plt.figure(figsize=(14, 6))
                
                # Key demonstration: shap.plots.force for individual prediction
                shap.plots.force(
                    data['expected_value'],
                    data['shap_values'][sample_idx],
                    data['X_test'][sample_idx],
                    feature_names=data['feature_names'],
                    matplotlib=True,
                    show=False
                )
                
                plt.title(f'shap.plots.force Demo - {target} ({label})\n'
                         f'Prediction: {predictions[sample_idx]:.3f}',
                         fontsize=12, fontweight='bold', pad=20)
                
                plt.tight_layout()
                plt.savefig(f'Demo_Force_Plot_{target}_{label}.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
                print(f"  ✓ Saved Demo_Force_Plot_{target}_{label}.png")
                
            except Exception as e:
                print(f"  ⚠ Error: {e}")
    
    def demo_multiple_force_plots(self, target):
        """Demonstrate multiple predictions force plots"""
        print(f"\n=== Multiple Predictions Force Plot for {target} ===")
        
        data = self.shap_data[target]
        
        try:
            # Key demonstration: shap.plots.force for multiple predictions
            print("Creating interactive force plot for multiple predictions...")
            
            # Use first 30 samples for demonstration
            n_samples = min(30, len(data['shap_values']))
            
            force_plot = shap.force_plot(
                data['expected_value'],
                data['shap_values'][:n_samples],
                data['X_test'][:n_samples],
                feature_names=data['feature_names']
            )
            
            # Save as interactive HTML
            shap.save_html(f'Demo_Multiple_Force_Plot_{target}.html', force_plot)
            print(f"  ✓ Saved Demo_Multiple_Force_Plot_{target}.html")
            print(f"  📊 Shows {n_samples} predictions interactively")
            
        except Exception as e:
            print(f"  ⚠ Error creating multiple force plot: {e}")
    
    def demo_training_set_visualization(self, target):
        """Demonstrate training set visualization concept"""
        print(f"\n=== Training Set Visualization Concept for {target} ===")
        
        data = self.shap_data[target]
        
        print("Note: This demonstrates the concept of visualizing all training set predictions")
        print("In practice, you would use the full training set SHAP values")
        print("Here we show a subset for demonstration purposes")
        
        try:
            # Use test set as proxy for training set demonstration
            n_samples = min(50, len(data['shap_values']))
            
            print(f"Creating visualization for {n_samples} predictions...")
            
            # This would be the training set in real usage
            force_plot = shap.force_plot(
                data['expected_value'],
                data['shap_values'][:n_samples],
                data['X_test'][:n_samples],
                feature_names=data['feature_names']
            )
            
            shap.save_html(f'Demo_Training_Set_Concept_{target}.html', force_plot)
            print(f"  ✓ Saved Demo_Training_Set_Concept_{target}.html")
            print(f"  📊 Concept: Visualize all training predictions to see patterns")
            
        except Exception as e:
            print(f"  ⚠ Error: {e}")
    
    def run_complete_demo(self):
        """Run complete demonstration"""
        print("SHAP Force Plots Demonstration")
        print("=" * 50)
        print("Learning from: https://github.com/shap/shap.git")
        print("Demonstrating: shap.plots.force functionality")
        print("=" * 50)
        
        # Load data
        X, df = self.load_and_prepare_data()
        
        # Train models and create demonstrations
        for target in self.target_variables:
            try:
                # Train model
                r2 = self.train_model_for_target(target, X, df)
                
                # Create demonstrations
                self.demo_individual_force_plots(target)
                self.demo_multiple_force_plots(target)
                self.demo_training_set_visualization(target)
                
            except Exception as e:
                print(f"Error with {target}: {e}")
                continue
        
        # Summary
        print("\n" + "=" * 50)
        print("SHAP Force Plots Demo Complete!")
        print("=" * 50)
        print("Generated files:")
        print("1. Individual force plots (PNG):")
        for target in self.target_variables:
            if target in self.shap_data:
                print(f"   - Demo_Force_Plot_{target}_[Highest/Lowest/Example].png")
        
        print("\n2. Interactive multiple predictions (HTML):")
        for target in self.target_variables:
            if target in self.shap_data:
                print(f"   - Demo_Multiple_Force_Plot_{target}.html")
        
        print("\n3. Training set visualization concept (HTML):")
        for target in self.target_variables:
            if target in self.shap_data:
                print(f"   - Demo_Training_Set_Concept_{target}.html")
        
        print("\n" + "=" * 50)
        print("Key shap.plots.force features demonstrated:")
        print("✓ Individual prediction explanations")
        print("✓ Multiple prediction visualizations")
        print("✓ Interactive HTML exports")
        print("✓ Training set visualization concepts")
        print("\nOpen HTML files in browser for interactive exploration!")

def main():
    """Main execution"""
    demo = SHAPForceDemo()
    demo.run_complete_demo()

if __name__ == "__main__":
    main()
