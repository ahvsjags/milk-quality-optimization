#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training Set Force Plot Visualization
Demonstrates: shap.plots.force for visualizing all training set predictions

This script specifically focuses on the powerful capability of SHAP to visualize
all training set predictions using force plots, allowing you to see patterns
across the entire dataset.

Key Features:
1. Interactive HTML force plots for all training predictions
2. Static matplotlib force plots for subsets of training data
3. Clustered force plots to identify prediction patterns
4. Comparative force plots across different target variables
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
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.cluster import KMeans

# Initialize SHAP for Jupyter notebooks (if running in notebook)
try:
    shap.initjs()
except:
    pass

class TrainingSetForceVisualization:
    """Specialized class for training set force plot visualization"""
    
    def __init__(self, data_path='yc.csv'):
        self.data_path = data_path
        self.df = None
        self.target_variables = ['Protein', 'Fat', 'Carbohydrate', 'Milky', 'Fatty', 
                               'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
        self.models = {}
        self.explainers = {}
        self.training_data = {}
        
    def prepare_data_and_models(self):
        """Prepare data and train models for all target variables"""
        print("Preparing data and training models...")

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

        # Clean data - handle missing values
        print("Cleaning data...")
        numeric_columns = self.df.select_dtypes(include=[np.number]).columns
        self.df[numeric_columns] = self.df[numeric_columns].fillna(self.df[numeric_columns].median())

        feature_columns = [col for col in self.df.columns if col not in self.target_variables]
        X = self.df[feature_columns].select_dtypes(include=[np.number])

        print(f"Dataset shape: {self.df.shape}")
        print(f"Number of features: {X.shape[1]}")
        
        for target in self.target_variables:
            print(f"\nProcessing {target}...")
            
            y = self.df[target]
            
            # Use larger training set for better visualization
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Preprocessing
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            
            # Feature selection - keep more features for richer analysis
            selector = SelectKBest(score_func=f_regression, k=min(40, X_train.shape[1]))
            X_train_selected = selector.fit_transform(X_train_scaled, y_train)
            
            selected_features = X_train.columns[selector.get_support()].tolist()
            
            # Train model
            model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
            model.fit(X_train_selected, y_train)
            
            # Create SHAP explainer
            explainer = shap.TreeExplainer(model)
            
            # Calculate SHAP values for training set
            shap_values = explainer.shap_values(X_train_selected)
            
            # Store everything
            self.models[target] = model
            self.explainers[target] = explainer
            self.training_data[target] = {
                'X_train': X_train_selected,
                'y_train': y_train,
                'shap_values': shap_values,
                'feature_names': selected_features,
                'expected_value': explainer.expected_value,
                'predictions': model.predict(X_train_selected)
            }
            
            # Print model performance
            r2 = r2_score(y_train, self.training_data[target]['predictions'])
            print(f"  Training R² Score: {r2:.4f}")
    
    def create_full_training_set_force_plots(self):
        """Create force plots for the entire training set"""
        print("\nCreating force plots for entire training set...")
        
        for target in self.target_variables:
            print(f"Creating full training set force plot for {target}...")
            
            data = self.training_data[target]
            
            try:
                # Create interactive force plot for all training predictions
                force_plot = shap.force_plot(
                    data['expected_value'],
                    data['shap_values'],
                    data['X_train'],
                    feature_names=data['feature_names']
                )
                
                # Save as HTML for interactive viewing
                shap.save_html(f'Training_Set_Force_Plot_{target}.html', force_plot)
                print(f"  ✓ Interactive training set force plot saved for {target}")
                
            except Exception as e:
                print(f"  ⚠ Error creating interactive force plot for {target}: {e}")
    
    def create_clustered_force_plots(self):
        """Create force plots for clustered predictions"""
        print("\nCreating clustered force plots...")
        
        for target in self.target_variables:
            print(f"Creating clustered force plots for {target}...")
            
            data = self.training_data[target]
            
            # Cluster predictions into high, medium, low groups
            predictions = data['predictions']
            
            # Use quantiles to create clusters
            low_threshold = np.percentile(predictions, 33)
            high_threshold = np.percentile(predictions, 67)
            
            low_mask = predictions <= low_threshold
            medium_mask = (predictions > low_threshold) & (predictions <= high_threshold)
            high_mask = predictions > high_threshold
            
            clusters = {
                'Low': low_mask,
                'Medium': medium_mask,
                'High': high_mask
            }
            
            for cluster_name, mask in clusters.items():
                if np.sum(mask) > 0:
                    try:
                        # Create force plot for this cluster
                        cluster_shap = data['shap_values'][mask]
                        cluster_X = data['X_train'][mask]
                        
                        # Limit to first 50 samples for visualization
                        n_samples = min(50, len(cluster_shap))
                        
                        plt.figure(figsize=(16, 8))
                        
                        shap.plots.force(
                            data['expected_value'],
                            cluster_shap[:n_samples],
                            cluster_X[:n_samples],
                            feature_names=data['feature_names'],
                            matplotlib=True,
                            show=False
                        )
                        
                        plt.title(f'Force Plot - {target} ({cluster_name} Predictions)\n'
                                 f'Showing {n_samples} samples from {cluster_name.lower()} prediction cluster',
                                 fontsize=14, fontweight='bold', pad=20)
                        
                        plt.tight_layout()
                        plt.savefig(f'Clustered_Force_Plot_{target}_{cluster_name}.png', 
                                   dpi=300, bbox_inches='tight')
                        plt.close()
                        
                        print(f"  ✓ {cluster_name} cluster force plot saved for {target}")
                        
                    except Exception as e:
                        print(f"  ⚠ Error creating {cluster_name} cluster plot for {target}: {e}")
    
    def create_comparative_force_plots(self):
        """Create comparative force plots across different targets"""
        print("\nCreating comparative force plots...")
        
        # Select a few key targets for comparison
        comparison_targets = ['Protein', 'Fat', 'Preference', 'Fresh']
        
        # Find common samples (use same random indices for all targets)
        np.random.seed(42)
        n_samples = 20
        
        for i, target in enumerate(comparison_targets):
            if target in self.training_data:
                data = self.training_data[target]
                
                # Use same sample indices for all targets
                if i == 0:
                    sample_indices = np.random.choice(len(data['shap_values']), 
                                                    size=min(n_samples, len(data['shap_values'])), 
                                                    replace=False)
                
                try:
                    plt.figure(figsize=(16, 6))
                    
                    shap.plots.force(
                        data['expected_value'],
                        data['shap_values'][sample_indices],
                        data['X_train'][sample_indices],
                        feature_names=data['feature_names'],
                        matplotlib=True,
                        show=False
                    )
                    
                    plt.title(f'Comparative Force Plot - {target}\n'
                             f'Same {len(sample_indices)} samples across all targets for comparison',
                             fontsize=14, fontweight='bold', pad=20)
                    
                    plt.tight_layout()
                    plt.savefig(f'Comparative_Force_Plot_{target}.png', 
                               dpi=300, bbox_inches='tight')
                    plt.close()
                    
                    print(f"  ✓ Comparative force plot saved for {target}")
                    
                except Exception as e:
                    print(f"  ⚠ Error creating comparative plot for {target}: {e}")
    
    def create_summary_statistics(self):
        """Create summary statistics for the force plot analysis"""
        print("\nCreating summary statistics...")
        
        summary_data = []
        
        for target in self.target_variables:
            if target in self.training_data:
                data = self.training_data[target]
                
                # Calculate statistics
                shap_values = data['shap_values']
                predictions = data['predictions']
                
                stats = {
                    'Target': target,
                    'Training_Samples': len(predictions),
                    'Mean_Prediction': np.mean(predictions),
                    'Std_Prediction': np.std(predictions),
                    'Mean_Abs_SHAP': np.mean(np.abs(shap_values)),
                    'Max_SHAP_Impact': np.max(np.abs(shap_values)),
                    'Top_Feature': data['feature_names'][np.argmax(np.mean(np.abs(shap_values), axis=0))]
                }
                
                summary_data.append(stats)
        
        # Create summary DataFrame
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv('Training_Set_Force_Plot_Summary.csv', index=False)
        
        print("  ✓ Summary statistics saved to Training_Set_Force_Plot_Summary.csv")
        
        # Display summary
        print("\nSummary Statistics:")
        print(summary_df.to_string(index=False))

def main():
    """Main execution function"""
    print("Training Set Force Plot Visualization")
    print("=" * 70)
    print("Demonstrating shap.plots.force for all training set predictions")
    print("Learning from: https://github.com/shap/shap.git")
    print("=" * 70)
    
    # Initialize visualizer
    visualizer = TrainingSetForceVisualization()
    
    # Prepare data and train models
    visualizer.prepare_data_and_models()
    
    # Create various force plot visualizations
    visualizer.create_full_training_set_force_plots()
    visualizer.create_clustered_force_plots()
    visualizer.create_comparative_force_plots()
    visualizer.create_summary_statistics()
    
    print("\n" + "=" * 70)
    print("Training Set Force Plot Visualization Complete!")
    print("=" * 70)
    print("Generated files:")
    print("Interactive HTML files (open in browser):")
    for target in visualizer.target_variables:
        print(f"  - Training_Set_Force_Plot_{target}.html")
    
    print("\nStatic PNG files:")
    for target in visualizer.target_variables:
        print(f"  - Clustered_Force_Plot_{target}_[Low/Medium/High].png")
    
    comparison_targets = ['Protein', 'Fat', 'Preference', 'Fresh']
    for target in comparison_targets:
        print(f"  - Comparative_Force_Plot_{target}.png")
    
    print("\nSummary file:")
    print("  - Training_Set_Force_Plot_Summary.csv")
    
    print("\n" + "=" * 70)
    print("To view interactive force plots:")
    print("1. Open the HTML files in your web browser")
    print("2. Use mouse to hover over features for details")
    print("3. Interactive plots show all training predictions!")
    print("=" * 70)

if __name__ == "__main__":
    main()
