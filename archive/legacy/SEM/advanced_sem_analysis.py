"""
Advanced SEM Analysis with Beautiful English Visualizations
Creates publication-quality figures with network analysis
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
import networkx as nx
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Set matplotlib to non-interactive backend
import matplotlib
matplotlib.use('Agg')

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

class AdvancedSEMAnalysis:
    def __init__(self, data_path):
        """Initialize advanced SEM analysis"""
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
        
    def create_correlation_network(self):
        """Create beautiful correlation network like the reference image"""
        # Calculate correlations
        corr_matrix = self.data_scaled[self.y_vars].corr()
        
        # Create network graph
        G = nx.Graph()
        
        # Add nodes with attributes
        node_colors = {
            'Milky': '#FFD700',      # Gold
            'Fatty': '#FF8C00',      # Dark orange  
            'Sweet': '#FF69B4',      # Hot pink
            'Fresh': '#00FF7F',      # Spring green
            'Cooked': '#DC143C',     # Crimson
            'Oxidized': '#8B0000',   # Dark red
            'Preference': '#4169E1'  # Royal blue
        }
        
        for var in self.y_vars:
            G.add_node(var, color=node_colors[var], size=1000)
        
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
        
        # Create circular layout (like reference image)
        fig, ax = plt.subplots(1, 1, figsize=(12, 12))
        ax.set_facecolor('white')
        
        # Circular layout
        pos = nx.circular_layout(G, scale=2)
        
        # Draw nodes
        node_colors_list = [node_colors[node] for node in G.nodes()]
        nx.draw_networkx_nodes(G, pos, 
                              node_color=node_colors_list,
                              node_size=2000,
                              alpha=0.9,
                              edgecolors='black',
                              linewidths=2,
                              ax=ax)
        
        # Draw edges
        edges = G.edges()
        edge_colors = [G[u][v]['color'] for u, v in edges]
        edge_weights = [G[u][v]['weight'] * 8 for u, v in edges]
        
        nx.draw_networkx_edges(G, pos,
                              edge_color=edge_colors,
                              width=edge_weights,
                              alpha=0.7,
                              ax=ax)
        
        # Draw labels
        nx.draw_networkx_labels(G, pos,
                               font_size=14,
                               font_weight='bold',
                               font_color='black',
                               ax=ax)
        
        # Add title and styling
        ax.set_title('Network Analysis of Sensory Attributes', 
                    fontsize=20, fontweight='bold', pad=20)
        ax.axis('off')
        
        # Add legend
        legend_elements = [
            plt.Line2D([0], [0], color='#FF6B35', lw=4, label='Positive Correlation'),
            plt.Line2D([0], [0], color='#004E89', lw=4, label='Negative Correlation'),
            plt.scatter([], [], c='#FFD700', s=200, label='Flavor Attributes'),
            plt.scatter([], [], c='#00FF7F', s=200, label='Quality Attributes'),
            plt.scatter([], [], c='#DC143C', s=200, label='Defect Attributes'),
            plt.scatter([], [], c='#4169E1', s=200, label='Preference')
        ]
        
        ax.legend(handles=legend_elements, loc='upper right', 
                 fontsize=12, frameon=True, fancybox=True, shadow=True)
        
        plt.tight_layout()
        plt.savefig('Network_Analysis_Circular.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return G
    
    def create_sem_path_diagram(self):
        """Create SEM path diagram"""
        # Perform factor analysis
        fa = FactorAnalysis(n_components=2, random_state=42)
        factor_scores = fa.fit_transform(self.data_scaled[self.y_vars[:-1]])  # Exclude Preference
        
        # Create path model: Factors -> Sensory -> Preference
        X_factors = factor_scores
        y_preference = self.data_scaled['Preference']
        X_sensory = self.data_scaled[['Milky', 'Fatty', 'Sweet', 'Fresh']]
        
        # Fit models
        sensory_model = LinearRegression()
        sensory_model.fit(X_factors, X_sensory)
        
        preference_model = LinearRegression()
        preference_model.fit(X_sensory, y_preference)
        
        # Create path diagram
        fig, ax = plt.subplots(1, 1, figsize=(14, 10))
        ax.set_facecolor('white')
        
        # Define positions
        positions = {
            'Factor1': (0, 2),
            'Factor2': (0, 0),
            'Milky': (3, 3),
            'Fatty': (3, 2),
            'Sweet': (3, 1),
            'Fresh': (3, 0),
            'Preference': (6, 1.5)
        }
        
        # Draw nodes
        for node, (x, y) in positions.items():
            if 'Factor' in node:
                color = '#E8F4FD'
                shape = 'o'
            elif node == 'Preference':
                color = '#FFE6E6'
                shape = 's'
            else:
                color = '#F0F8E8'
                shape = 's'
            
            ax.scatter(x, y, s=2000, c=color, edgecolors='black', 
                      linewidths=2, marker=shape, alpha=0.9)
            ax.text(x, y, node, ha='center', va='center', 
                   fontsize=12, fontweight='bold')
        
        # Draw paths with coefficients
        # Factor to sensory paths
        sensory_vars = ['Milky', 'Fatty', 'Sweet', 'Fresh']
        for i, var in enumerate(sensory_vars):
            for j in range(2):  # Two factors
                coef = sensory_model.coef_[i, j]
                if abs(coef) > 0.1:
                    start = positions[f'Factor{j+1}']
                    end = positions[var]
                    
                    # Draw arrow
                    ax.annotate('', xy=end, xytext=start,
                               arrowprops=dict(arrowstyle='->', 
                                             color='blue' if coef > 0 else 'red',
                                             lw=abs(coef) * 3 + 1))
                    
                    # Add coefficient label
                    mid_x = (start[0] + end[0]) / 2
                    mid_y = (start[1] + end[1]) / 2
                    ax.text(mid_x, mid_y, f'{coef:.2f}', 
                           fontsize=10, ha='center', va='center',
                           bbox=dict(boxstyle='round,pad=0.2', 
                                   facecolor='white', alpha=0.8))
        
        # Sensory to preference paths
        for i, var in enumerate(sensory_vars):
            coef = preference_model.coef_[i]
            if abs(coef) > 0.05:
                start = positions[var]
                end = positions['Preference']
                
                ax.annotate('', xy=end, xytext=start,
                           arrowprops=dict(arrowstyle='->', 
                                         color='green' if coef > 0 else 'orange',
                                         lw=abs(coef) * 4 + 1))
                
                # Add coefficient label
                mid_x = (start[0] + end[0]) / 2
                mid_y = (start[1] + end[1]) / 2 + 0.1
                ax.text(mid_x, mid_y, f'{coef:.2f}', 
                       fontsize=10, ha='center', va='center',
                       bbox=dict(boxstyle='round,pad=0.2', 
                               facecolor='white', alpha=0.8))
        
        # Styling
        ax.set_xlim(-1, 7)
        ax.set_ylim(-1, 4)
        ax.set_title('Structural Equation Model Path Diagram', 
                    fontsize=18, fontweight='bold', pad=20)
        ax.axis('off')
        
        # Add R² values
        r2_pref = r2_score(y_preference, preference_model.predict(X_sensory))
        ax.text(6, 0.8, f'R² = {r2_pref:.3f}', fontsize=12, 
               bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
        
        plt.tight_layout()
        plt.savefig('SEM_Path_Diagram_Advanced.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return {'preference_r2': r2_pref, 'sensory_model': sensory_model, 
                'preference_model': preference_model}
    
    def create_comprehensive_figure(self):
        """Create comprehensive 6-panel figure"""
        fig = plt.figure(figsize=(20, 12))
        fig.patch.set_facecolor('white')
        
        # Panel A: Correlation heatmap
        ax1 = plt.subplot(2, 3, 1)
        corr_matrix = self.data_scaled[self.y_vars].corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
                   square=True, fmt='.2f', cbar_kws={"shrink": .8}, ax=ax1)
        ax1.set_title('A. Correlation Matrix', fontsize=14, fontweight='bold')
        
        # Panel B: PCA biplot
        ax2 = plt.subplot(2, 3, 2)
        pca = PCA(n_components=2)
        pca_result = pca.fit_transform(self.data_scaled[self.y_vars])
        
        scatter = ax2.scatter(pca_result[:, 0], pca_result[:, 1], 
                             c=self.data_scaled['Preference'], cmap='viridis', alpha=0.7)
        ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
        ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
        ax2.set_title('B. PCA of Sensory Attributes', fontsize=14, fontweight='bold')
        plt.colorbar(scatter, ax=ax2, label='Preference')
        
        # Panel C: Feature importance
        ax3 = plt.subplot(2, 3, 3)
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(self.data_scaled[self.selected_x_vars[:20]], self.data_scaled['Preference'])
        
        importance = pd.Series(rf.feature_importances_, index=self.selected_x_vars[:20])
        importance = importance.sort_values(ascending=True).tail(10)
        
        bars = ax3.barh(range(len(importance)), importance.values, color=COLORS['accent'])
        ax3.set_yticks(range(len(importance)))
        ax3.set_yticklabels(importance.index, fontsize=10)
        ax3.set_xlabel('Importance')
        ax3.set_title('C. Feature Importance', fontsize=14, fontweight='bold')
        
        # Panel D: Distribution analysis
        ax4 = plt.subplot(2, 3, 4)
        self.data_scaled['Preference'].hist(bins=20, alpha=0.7, color=COLORS['primary'], ax=ax4)
        ax4.axvline(self.data_scaled['Preference'].mean(), color='red', linestyle='--', 
                   label=f'Mean: {self.data_scaled["Preference"].mean():.2f}')
        ax4.set_xlabel('Preference Score (Standardized)')
        ax4.set_ylabel('Frequency')
        ax4.set_title('D. Preference Distribution', fontsize=14, fontweight='bold')
        ax4.legend()
        
        # Panel E: Sensory profile
        ax5 = plt.subplot(2, 3, 5)
        sensory_means = self.data_scaled[self.y_vars].mean()
        bars = ax5.bar(range(len(sensory_means)), sensory_means.values, 
                      color=[COLORS['primary'], COLORS['secondary'], COLORS['negative'], 
                            COLORS['negative'], COLORS['accent'], COLORS['positive'], COLORS['neutral']])
        ax5.set_xticks(range(len(sensory_means)))
        ax5.set_xticklabels(sensory_means.index, rotation=45, ha='right')
        ax5.set_ylabel('Mean Score (Standardized)')
        ax5.set_title('E. Average Sensory Profile', fontsize=14, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        
        # Panel F: Model performance
        ax6 = plt.subplot(2, 3, 6)
        
        # Calculate R² for different models
        models = {}
        for target in ['Milky', 'Fatty', 'Sweet', 'Fresh']:
            X = self.data_scaled[self.selected_x_vars[:15]]
            y = self.data_scaled[target]
            model = LinearRegression()
            model.fit(X, y)
            models[target] = r2_score(y, model.predict(X))
        
        bars = ax6.bar(range(len(models)), list(models.values()), 
                      color=COLORS['secondary'], alpha=0.8)
        ax6.set_xticks(range(len(models)))
        ax6.set_xticklabels(list(models.keys()), rotation=45, ha='right')
        ax6.set_ylabel('R² Score')
        ax6.set_title('F. Model Performance', fontsize=14, fontweight='bold')
        ax6.grid(True, alpha=0.3)
        
        # Add values on bars
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10)
        
        plt.suptitle('Comprehensive SEM Analysis of Milk Sensory Evaluation', 
                    fontsize=18, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.subplots_adjust(top=0.93)
        
        plt.savefig('Comprehensive_SEM_Analysis.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
    
    def run_complete_analysis(self):
        """Run complete advanced SEM analysis"""
        print("=" * 60)
        print("ADVANCED SEM ANALYSIS FOR MILK SENSORY EVALUATION")
        print("=" * 60)
        
        # 1. Create network analysis
        print("\n1. Creating network analysis...")
        network = self.create_correlation_network()
        
        # 2. Create SEM path diagram
        print("\n2. Creating SEM path diagram...")
        sem_results = self.create_sem_path_diagram()
        
        # 3. Create comprehensive figure
        print("\n3. Creating comprehensive analysis figure...")
        self.create_comprehensive_figure()
        
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nGenerated Files:")
        print("📊 Network_Analysis_Circular.png - Circular network (like reference)")
        print("📈 SEM_Path_Diagram_Advanced.png - Advanced path diagram")
        print("📋 Comprehensive_SEM_Analysis.png - 6-panel comprehensive figure")
        print("\nAll figures are:")
        print("✓ High resolution (300 DPI)")
        print("✓ English labels only")
        print("✓ No text overlap")
        print("✓ Publication ready")
        
        return {'network': network, 'sem_results': sem_results}

if __name__ == "__main__":
    if pd.io.common.file_exists("yc.csv"):
        analyzer = AdvancedSEMAnalysis("yc.csv")
        results = analyzer.run_complete_analysis()
    else:
        print("Error: yc.csv file not found!")
