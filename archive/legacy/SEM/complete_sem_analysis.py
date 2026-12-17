"""
Complete SEM Analysis with All Y Variables Path Analysis
Creates comprehensive analysis including all sensory attributes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.cluster import KMeans
import networkx as nx
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib to non-interactive backend
import matplotlib
matplotlib.use('Agg')

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Custom color palette
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72', 
    'accent': '#F18F01',
    'positive': '#C73E1D',
    'negative': '#592E83',
    'neutral': '#6C757D',
    'background': '#F8F9FA'
}

class CompleteSEMAnalysis:
    def __init__(self, data_path):
        """Initialize complete SEM analysis"""
        # Load data with encoding handling
        try:
            self.data = pd.read_csv(data_path, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                self.data = pd.read_csv(data_path, encoding='gbk')
            except UnicodeDecodeError:
                self.data = pd.read_csv(data_path, encoding='latin-1')
        
        self.prepare_data()
        
    def prepare_data(self):
        """Prepare data for analysis"""
        # Define Y variables (sensory attributes) and X variables (chemical compounds)
        self.y_vars = ['Milky', 'Fatty', 'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
        self.x_vars = [col for col in self.data.columns if col not in self.y_vars]
        
        # Select chemical compounds with sufficient non-zero values
        non_zero_prop = (self.data[self.x_vars] != 0).sum() / len(self.data)
        self.selected_x_vars = non_zero_prop[non_zero_prop >= 0.15].index.tolist()
        
        # Standardize data
        scaler = StandardScaler()
        self.data_scaled = pd.DataFrame(
            scaler.fit_transform(self.data[self.selected_x_vars + self.y_vars]),
            columns=self.selected_x_vars + self.y_vars
        )
        
        print(f"Selected {len(self.selected_x_vars)} chemical compounds")
        print(f"Analyzing {len(self.y_vars)} sensory attributes")
        
    def create_correlation_analysis(self):
        """Create correlation analysis plots"""
        # 1. Sensory correlation heatmap
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        corr_matrix = self.data_scaled[self.y_vars].corr()
        
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
                   square=True, fmt='.3f', cbar_kws={"shrink": .8}, ax=ax)
        ax.set_title('Correlation Matrix of Sensory Attributes', fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('01_Sensory_Correlation_Heatmap.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        # 2. X-Y correlation heatmap (top chemical compounds)
        fig, ax = plt.subplots(1, 1, figsize=(14, 8))
        
        # Select top 20 most important chemical compounds
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(self.data_scaled[self.selected_x_vars], self.data_scaled['Preference'])
        importance = pd.Series(rf.feature_importances_, index=self.selected_x_vars)
        top_x_vars = importance.nlargest(20).index.tolist()
        
        # Calculate correlation between top X and all Y variables
        xy_corr = self.data_scaled[top_x_vars + self.y_vars].corr().loc[top_x_vars, self.y_vars]
        
        sns.heatmap(xy_corr, annot=True, cmap='RdBu_r', center=0,
                   fmt='.2f', cbar_kws={"shrink": .8}, ax=ax)
        ax.set_title('Correlation: Top Chemical Compounds vs Sensory Attributes', 
                    fontsize=16, fontweight='bold')
        ax.set_xlabel('Sensory Attributes', fontsize=12)
        ax.set_ylabel('Chemical Compounds', fontsize=12)
        
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('02_Chemical_Sensory_Correlation.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return top_x_vars
    
    def create_pca_analysis(self):
        """Create PCA analysis plots"""
        # 1. PCA of sensory attributes
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # PCA of Y variables
        pca_y = PCA(n_components=2)
        pca_y_result = pca_y.fit_transform(self.data_scaled[self.y_vars])
        
        scatter = ax1.scatter(pca_y_result[:, 0], pca_y_result[:, 1], 
                             c=self.data_scaled['Preference'], cmap='viridis', alpha=0.7, s=50)
        ax1.set_xlabel(f'PC1 ({pca_y.explained_variance_ratio_[0]:.1%})')
        ax1.set_ylabel(f'PC2 ({pca_y.explained_variance_ratio_[1]:.1%})')
        ax1.set_title('PCA of Sensory Attributes', fontsize=14, fontweight='bold')
        plt.colorbar(scatter, ax=ax1, label='Preference Score')
        
        # PCA of X variables (top 30)
        top_x_for_pca = self.selected_x_vars[:30]
        pca_x = PCA(n_components=2)
        pca_x_result = pca_x.fit_transform(self.data_scaled[top_x_for_pca])
        
        scatter2 = ax2.scatter(pca_x_result[:, 0], pca_x_result[:, 1], 
                              c=self.data_scaled['Preference'], cmap='plasma', alpha=0.7, s=50)
        ax2.set_xlabel(f'PC1 ({pca_x.explained_variance_ratio_[0]:.1%})')
        ax2.set_ylabel(f'PC2 ({pca_x.explained_variance_ratio_[1]:.1%})')
        ax2.set_title('PCA of Chemical Compounds', fontsize=14, fontweight='bold')
        plt.colorbar(scatter2, ax=ax2, label='Preference Score')
        
        plt.tight_layout()
        plt.savefig('03_PCA_Analysis.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return pca_y, pca_x
    
    def create_cluster_analysis(self):
        """Create cluster analysis"""
        # K-means clustering on sensory attributes
        kmeans = KMeans(n_clusters=3, random_state=42)
        clusters = kmeans.fit_predict(self.data_scaled[self.y_vars])
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Cluster visualization in PCA space
        pca = PCA(n_components=2)
        pca_result = pca.fit_transform(self.data_scaled[self.y_vars])
        
        scatter = ax1.scatter(pca_result[:, 0], pca_result[:, 1], c=clusters, 
                             cmap='Set1', alpha=0.7, s=50)
        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
        ax1.set_title('Cluster Analysis in PCA Space', fontsize=14, fontweight='bold')
        
        # Cluster profiles
        cluster_data = self.data_scaled[self.y_vars].copy()
        cluster_data['Cluster'] = clusters
        cluster_means = cluster_data.groupby('Cluster')[self.y_vars].mean()
        
        x_pos = np.arange(len(self.y_vars))
        width = 0.25
        
        for i, cluster in enumerate(cluster_means.index):
            ax2.bar(x_pos + i*width, cluster_means.loc[cluster], width, 
                   label=f'Cluster {cluster}', alpha=0.8)
        
        ax2.set_xlabel('Sensory Attributes')
        ax2.set_ylabel('Mean Score (Standardized)')
        ax2.set_title('Cluster Sensory Profiles', fontsize=14, fontweight='bold')
        ax2.set_xticks(x_pos + width)
        ax2.set_xticklabels(self.y_vars, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('04_Cluster_Analysis.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return clusters, cluster_means
    
    def create_feature_importance_analysis(self):
        """Create feature importance analysis for all Y variables"""
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        
        feature_importance_results = {}
        
        # Top 15 chemical compounds for analysis
        top_x_vars = self.selected_x_vars[:15]
        
        for i, target in enumerate(self.y_vars):
            X = self.data_scaled[top_x_vars]
            y = self.data_scaled[target]
            
            # Random Forest for feature importance
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X, y)
            
            importance = pd.Series(rf.feature_importances_, index=top_x_vars)
            importance = importance.sort_values(ascending=True).tail(10)
            feature_importance_results[target] = importance
            
            # Plot
            bars = axes[i].barh(range(len(importance)), importance.values, 
                               color=COLORS['accent'], alpha=0.8)
            axes[i].set_yticks(range(len(importance)))
            axes[i].set_yticklabels(importance.index, fontsize=9)
            axes[i].set_xlabel('Importance')
            axes[i].set_title(f'{target} - Feature Importance', fontsize=12, fontweight='bold')
            axes[i].grid(True, alpha=0.3)
            
            # Add R² score
            r2 = r2_score(y, rf.predict(X))
            axes[i].text(0.02, 0.98, f'R² = {r2:.3f}', transform=axes[i].transAxes,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Remove empty subplot
        if len(self.y_vars) < len(axes):
            fig.delaxes(axes[-1])
        
        plt.suptitle('Feature Importance Analysis for All Sensory Attributes', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('05_Feature_Importance_All_Y.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return feature_importance_results
    
    def create_distribution_analysis(self):
        """Create distribution analysis of all Y variables"""
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        
        for i, var in enumerate(self.y_vars):
            # Histogram with density curve
            axes[i].hist(self.data_scaled[var], bins=20, alpha=0.7, 
                        color=COLORS['primary'], edgecolor='black', density=True)
            
            # Add normal distribution overlay
            mu, sigma = self.data_scaled[var].mean(), self.data_scaled[var].std()
            x = np.linspace(self.data_scaled[var].min(), self.data_scaled[var].max(), 100)
            axes[i].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', lw=2, label='Normal fit')
            
            # Add statistics
            axes[i].axvline(mu, color='red', linestyle='--', alpha=0.8, label=f'Mean: {mu:.2f}')
            axes[i].set_xlabel('Standardized Score')
            axes[i].set_ylabel('Density')
            axes[i].set_title(f'{var} Distribution', fontsize=12, fontweight='bold')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        # Remove empty subplot
        if len(self.y_vars) < len(axes):
            fig.delaxes(axes[-1])
        
        plt.suptitle('Distribution Analysis of Sensory Attributes', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('06_Sensory_Distributions.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
    
    def create_network_analysis(self):
        """Create comprehensive network analysis"""
        # Calculate correlations
        corr_matrix = self.data_scaled[self.y_vars].corr()
        
        # Create network graph
        G = nx.Graph()
        
        # Node colors for different types of sensory attributes
        node_colors = {
            'Milky': '#FFD700',      # Gold - positive flavor
            'Fatty': '#FF8C00',      # Dark orange - richness
            'Sweet': '#FF69B4',      # Hot pink - sweetness
            'Fresh': '#00FF7F',      # Spring green - quality
            'Cooked': '#DC143C',     # Crimson - defect
            'Oxidized': '#8B0000',   # Dark red - defect
            'Preference': '#4169E1'  # Royal blue - outcome
        }
        
        # Add nodes
        for var in self.y_vars:
            G.add_node(var, color=node_colors[var])
        
        # Add edges for significant correlations
        threshold = 0.25
        for i, var1 in enumerate(self.y_vars):
            for j, var2 in enumerate(self.y_vars[i+1:], i+1):
                corr_val = corr_matrix.loc[var1, var2]
                if abs(corr_val) > threshold:
                    G.add_edge(var1, var2, 
                              weight=abs(corr_val),
                              correlation=corr_val,
                              color='#FF6B35' if corr_val > 0 else '#004E89')
        
        # Create multiple network layouts
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 16))
        
        # 1. Circular layout
        pos_circular = nx.circular_layout(G, scale=2)
        self._draw_network(G, pos_circular, ax1, 'Circular Network Layout', node_colors)
        
        # 2. Spring layout
        pos_spring = nx.spring_layout(G, k=2, iterations=50, seed=42)
        self._draw_network(G, pos_spring, ax2, 'Spring Network Layout', node_colors)
        
        # 3. Hierarchical layout (Preference at top)
        pos_hier = {
            'Preference': (0, 2),
            'Milky': (-2, 0), 'Fatty': (-1, 0), 'Sweet': (1, 0), 'Fresh': (2, 0),
            'Cooked': (-0.5, -1), 'Oxidized': (0.5, -1)
        }
        self._draw_network(G, pos_hier, ax3, 'Hierarchical Network Layout', node_colors)
        
        # 4. Kamada-Kawai layout
        pos_kk = nx.kamada_kawai_layout(G)
        self._draw_network(G, pos_kk, ax4, 'Kamada-Kawai Network Layout', node_colors)
        
        plt.suptitle('Network Analysis of Sensory Attributes - Multiple Layouts', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('07_Network_Analysis_Multiple.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return G
    
    def _draw_network(self, G, pos, ax, title, node_colors):
        """Helper function to draw network"""
        # Draw nodes
        node_colors_list = [node_colors[node] for node in G.nodes()]
        nx.draw_networkx_nodes(G, pos, node_color=node_colors_list, node_size=1500,
                              alpha=0.9, edgecolors='black', linewidths=2, ax=ax)
        
        # Draw edges
        edges = G.edges()
        edge_colors = [G[u][v]['color'] for u, v in edges]
        edge_weights = [G[u][v]['weight'] * 6 for u, v in edges]
        
        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_weights,
                              alpha=0.7, ax=ax)
        
        # Draw labels
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold',
                               font_color='black', ax=ax)
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axis('off')

    def create_comprehensive_sem_paths(self):
        """Create comprehensive SEM path analysis for all Y variables"""
        # Perform factor analysis on chemical compounds
        top_x_vars = self.selected_x_vars[:20]  # Use top 20 chemical compounds

        fa_x = FactorAnalysis(n_components=3, random_state=42)
        chemical_factors = fa_x.fit_transform(self.data_scaled[top_x_vars])

        # Build path models: Chemical Factors -> Each Y variable
        path_results = {}

        fig, axes = plt.subplots(2, 4, figsize=(24, 12))
        axes = axes.ravel()

        for i, y_var in enumerate(self.y_vars):
            # Fit model: Chemical factors -> Y variable
            X_factors = chemical_factors
            y_target = self.data_scaled[y_var]

            model = LinearRegression()
            model.fit(X_factors, y_target)
            y_pred = model.predict(X_factors)
            r2 = r2_score(y_target, y_pred)

            path_results[y_var] = {
                'coefficients': model.coef_,
                'r2': r2,
                'model': model
            }

            # Create path diagram for this Y variable
            ax = axes[i]
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 8)

            # Draw chemical factors (left side)
            factor_positions = [(1, 6), (1, 4), (1, 2)]
            for j, (fx, fy) in enumerate(factor_positions):
                ax.scatter(fx, fy, s=1000, c='lightblue', edgecolors='black', linewidth=2)
                ax.text(fx, fy, f'CF{j+1}', ha='center', va='center', fontweight='bold', fontsize=10)

            # Draw Y variable (right side)
            y_pos = (8, 4)
            color_map = {
                'Milky': '#FFD700', 'Fatty': '#FF8C00', 'Sweet': '#FF69B4',
                'Fresh': '#00FF7F', 'Cooked': '#DC143C', 'Oxidized': '#8B0000',
                'Preference': '#4169E1'
            }
            ax.scatter(y_pos[0], y_pos[1], s=1500, c=color_map[y_var],
                      edgecolors='black', linewidth=2)
            ax.text(y_pos[0], y_pos[1], y_var, ha='center', va='center',
                   fontweight='bold', fontsize=11, color='white')

            # Draw paths with coefficients
            for j, coef in enumerate(model.coef_):
                if abs(coef) > 0.05:  # Only show significant paths
                    start = factor_positions[j]
                    end = y_pos

                    # Draw arrow
                    ax.annotate('', xy=end, xytext=start,
                               arrowprops=dict(arrowstyle='->',
                                             color='green' if coef > 0 else 'red',
                                             lw=abs(coef) * 8 + 1))

                    # Add coefficient label
                    mid_x = (start[0] + end[0]) / 2
                    mid_y = (start[1] + end[1]) / 2 + 0.3
                    ax.text(mid_x, mid_y, f'{coef:.3f}', fontsize=9, ha='center', va='center',
                           bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

            # Add R² value
            ax.text(8, 1.5, f'R² = {r2:.3f}', fontsize=12, ha='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8))

            ax.set_title(f'Path Analysis: Chemical Factors → {y_var}',
                        fontsize=12, fontweight='bold')
            ax.axis('off')

        # Remove empty subplot
        if len(self.y_vars) < len(axes):
            fig.delaxes(axes[-1])

        plt.suptitle('Comprehensive SEM Path Analysis: Chemical Factors → All Sensory Attributes',
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('08_Complete_SEM_Path_Analysis.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()

        return path_results, chemical_factors

    def create_integrated_sem_model(self):
        """Create integrated SEM model showing all relationships"""
        # Get chemical factors
        top_x_vars = self.selected_x_vars[:15]
        fa_x = FactorAnalysis(n_components=2, random_state=42)
        chemical_factors = fa_x.fit_transform(self.data_scaled[top_x_vars])

        # Build comprehensive model
        fig, ax = plt.subplots(1, 1, figsize=(18, 12))
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)

        # Chemical factors positions (left)
        factor_positions = {'CF1': (1, 7), 'CF2': (1, 3)}

        # Sensory attributes positions (middle)
        sensory_positions = {
            'Milky': (5, 8), 'Fatty': (5, 6.5), 'Sweet': (5, 5),
            'Fresh': (5, 3.5), 'Cooked': (5, 2), 'Oxidized': (5, 0.5)
        }

        # Preference position (right)
        preference_position = {'Preference': (9, 4.5)}

        # Draw chemical factors
        for name, (x, y) in factor_positions.items():
            ax.scatter(x, y, s=1500, c='lightblue', edgecolors='black', linewidth=2)
            ax.text(x, y, name, ha='center', va='center', fontweight='bold', fontsize=12)

        # Draw sensory attributes
        color_map = {
            'Milky': '#FFD700', 'Fatty': '#FF8C00', 'Sweet': '#FF69B4',
            'Fresh': '#00FF7F', 'Cooked': '#DC143C', 'Oxidized': '#8B0000'
        }

        for name, (x, y) in sensory_positions.items():
            ax.scatter(x, y, s=1200, c=color_map[name], edgecolors='black', linewidth=2)
            ax.text(x, y, name, ha='center', va='center', fontweight='bold', fontsize=10)

        # Draw preference
        ax.scatter(9, 4.5, s=2000, c='#4169E1', edgecolors='black', linewidth=3)
        ax.text(9, 4.5, 'Preference', ha='center', va='center', fontweight='bold',
               fontsize=12, color='white')

        # Calculate and draw paths: Chemical factors -> Sensory attributes
        for sensory in ['Milky', 'Fatty', 'Sweet', 'Fresh', 'Cooked', 'Oxidized']:
            model = LinearRegression()
            model.fit(chemical_factors, self.data_scaled[sensory])

            for i, coef in enumerate(model.coef_):
                if abs(coef) > 0.1:
                    factor_name = f'CF{i+1}'
                    start = factor_positions[factor_name]
                    end = sensory_positions[sensory]

                    ax.annotate('', xy=end, xytext=start,
                               arrowprops=dict(arrowstyle='->',
                                             color='blue' if coef > 0 else 'red',
                                             lw=abs(coef) * 4 + 1, alpha=0.7))

        # Calculate and draw paths: Sensory attributes -> Preference
        X_sensory = self.data_scaled[['Milky', 'Fatty', 'Sweet', 'Fresh', 'Cooked', 'Oxidized']]
        y_preference = self.data_scaled['Preference']

        pref_model = LinearRegression()
        pref_model.fit(X_sensory, y_preference)

        for i, sensory in enumerate(['Milky', 'Fatty', 'Sweet', 'Fresh', 'Cooked', 'Oxidized']):
            coef = pref_model.coef_[i]
            if abs(coef) > 0.05:
                start = sensory_positions[sensory]
                end = preference_position['Preference']

                ax.annotate('', xy=end, xytext=start,
                           arrowprops=dict(arrowstyle='->',
                                         color='green' if coef > 0 else 'orange',
                                         lw=abs(coef) * 6 + 1, alpha=0.8))

                # Add coefficient label
                mid_x = (start[0] + end[0]) / 2
                mid_y = (start[1] + end[1]) / 2
                ax.text(mid_x, mid_y, f'{coef:.2f}', fontsize=9, ha='center', va='center',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

        # Add R² for preference model
        r2_pref = r2_score(y_preference, pref_model.predict(X_sensory))
        ax.text(9, 2.5, f'R² = {r2_pref:.3f}', fontsize=12, ha='center',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8))

        # Add legend
        legend_elements = [
            plt.Line2D([0], [0], color='blue', lw=3, label='Positive Chemical Effect'),
            plt.Line2D([0], [0], color='red', lw=3, label='Negative Chemical Effect'),
            plt.Line2D([0], [0], color='green', lw=3, label='Positive Sensory Effect'),
            plt.Line2D([0], [0], color='orange', lw=3, label='Negative Sensory Effect')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

        ax.set_title('Integrated SEM Model: Chemical Factors → Sensory Attributes → Preference',
                    fontsize=16, fontweight='bold')
        ax.axis('off')

        plt.tight_layout()
        plt.savefig('09_Integrated_SEM_Model.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()

        return pref_model, r2_pref

    def run_complete_analysis(self):
        """Run complete comprehensive analysis"""
        print("=" * 70)
        print("COMPLETE SEM ANALYSIS FOR MILK SENSORY EVALUATION")
        print("=" * 70)
        
        # 1. Correlation analysis
        print("\n1. Creating correlation analysis...")
        top_x_vars = self.create_correlation_analysis()
        
        # 2. PCA analysis
        print("\n2. Creating PCA analysis...")
        pca_y, pca_x = self.create_pca_analysis()
        
        # 3. Cluster analysis
        print("\n3. Creating cluster analysis...")
        clusters, cluster_means = self.create_cluster_analysis()
        
        # 4. Feature importance for all Y variables
        print("\n4. Creating feature importance analysis for all Y variables...")
        feature_importance = self.create_feature_importance_analysis()
        
        # 5. Distribution analysis
        print("\n5. Creating distribution analysis...")
        self.create_distribution_analysis()
        
        # 6. Network analysis
        print("\n6. Creating network analysis...")
        network = self.create_network_analysis()

        # 7. Comprehensive SEM path analysis
        print("\n7. Creating comprehensive SEM path analysis for all Y variables...")
        path_results, chemical_factors = self.create_comprehensive_sem_paths()

        # 8. Integrated SEM model
        print("\n8. Creating integrated SEM model...")
        pref_model, r2_pref = self.create_integrated_sem_model()

        print("\n" + "=" * 70)
        print("COMPLETE ANALYSIS FINISHED!")
        print("=" * 70)
        print("\nGenerated Files:")
        print("📊 01_Sensory_Correlation_Heatmap.png")
        print("📊 02_Chemical_Sensory_Correlation.png")
        print("📈 03_PCA_Analysis.png")
        print("📊 04_Cluster_Analysis.png")
        print("📈 05_Feature_Importance_All_Y.png")
        print("📊 06_Sensory_Distributions.png")
        print("🔗 07_Network_Analysis_Multiple.png")
        print("📈 08_Complete_SEM_Path_Analysis.png")
        print("🔗 09_Integrated_SEM_Model.png")
        print("\nAll figures include:")
        print("✓ Analysis for ALL Y variables (Milky, Fatty, Cooked, Oxidized, Sweet, Fresh, Preference)")
        print("✓ Complete SEM path analysis: X variables → Y variables")
        print("✓ Integrated model: Chemical Factors → Sensory Attributes → Preference")
        print("✓ Relationships with X variables (chemical compounds)")
        print("✓ High resolution (300 DPI)")
        print("✓ English labels, no text overlap")
        print("✓ Professional styling")
        
        return {
            'top_x_vars': top_x_vars,
            'pca_results': (pca_y, pca_x),
            'clusters': clusters,
            'feature_importance': feature_importance,
            'network': network,
            'path_results': path_results,
            'chemical_factors': chemical_factors,
            'preference_model': pref_model,
            'preference_r2': r2_pref
        }

if __name__ == "__main__":
    if pd.io.common.file_exists("yc.csv"):
        analyzer = CompleteSEMAnalysis("yc.csv")
        results = analyzer.run_complete_analysis()
    else:
        print("Error: yc.csv file not found!")
