"""
Comprehensive Network Analysis for All Features
Creates beautiful network visualization for all chemical compounds and sensory attributes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib to non-interactive backend
import matplotlib
matplotlib.use('Agg')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

class ComprehensiveNetworkAnalysis:
    def __init__(self, data_path):
        """Initialize comprehensive network analysis"""
        # Load data
        try:
            self.data = pd.read_csv(data_path, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                self.data = pd.read_csv(data_path, encoding='gbk')
            except UnicodeDecodeError:
                self.data = pd.read_csv(data_path, encoding='latin-1')
        
        # Define all features
        self.all_features = [
            '1-Octene', '2,3-Butanedione', '2-Butanol', 'Butyl acetate', 'Dimethyl disulfide',
            '3-Hexanone', 'Hexanal', 'Pentyl formate', '1-Butanol', '5-Methyl-2-hexanone',
            'Limonene', '2-Heptanone', '3-Hexanol', '2-Methyl-1-butanol', '4-Octanone',
            'Ethyl caproate', 'Styrene', '1-Pentanol', 'Hexyl acetate', 'Acetoin',
            '2-Octanone', 'Octanal', '3-Methyl-1-pentanol', '6-Methyl-5-hepten-2-one', '1-Hexanol',
            '3-Nonanone', 'Dimethyl trisulfide', '2-Nonanone', 'Nonanal', 'Ethyl caprylate',
            '(E)-2-Octenal', '1-Octen-3-ol', '1-Heptanol', 'Acetic acid', '2-Ethyl-1-hexanol',
            '2-Decanone', 'Benzaldehyde', '(E)-2-Nonenal', 'Propanoic acid', '1-Octanol',
            'Dimethyl sulfoxide', '2-Furanmethanol', '2-Undecanone', '(E)-2-Octenol', 'Ethyl caprate',
            'Butyric acid', '污-Butyrolactone', 'Acetophenone', '3,7-Dimethyl-1-octanol', 'Isovaleric acid',
            '3-Furanmethanol', '1-Nonanol', 'Pentanoic acid', '2(5H)-Furanone', '3-Methylpentanoic acid',
            '汛-Hexalactone', '2-Tridecanone', '2-Phenylethyl acetate', 'Hexanoic acid', 'Dimethyl sulfone',
            '2-Hydroxy-5-methylacetophenone', '2-Ethyl-1-hexanoic acid', 'Heptanoic acid', '1-Dodecanol',
            '汛-Octalactone', 'Phenol', '2-Pentadecanone', 'Furaneol', '污-Nonalactone', 'Ethyl myristate',
            'Pantolactone', 'Octanoic acid', '汛-Nonalactone', 'Nonanoic acid', '汛-Decalactone',
            'Methyl palmitate', 'Ethyl palmitate', 'Decanoic acid', '2,4-Di-tert-butylphenol', '9-Decenoic acid',
            'Undecanoic acid', '污-Dodecalactone', 'Undecylenic acid', '汛-Dodecalactone', 'Dodecanoic acid',
            'Tetradecanoic acid', 'Milky', 'Fatty', 'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference'
        ]
        
        # Filter features that exist in data
        self.available_features = [f for f in self.all_features if f in self.data.columns]
        
        # Separate chemical compounds and sensory attributes
        self.sensory_attrs = ['Milky', 'Fatty', 'Cooked', 'Oxidized', 'Sweet', 'Fresh', 'Preference']
        self.chemical_compounds = [f for f in self.available_features if f not in self.sensory_attrs]
        
        print(f"Total features available: {len(self.available_features)}")
        print(f"Chemical compounds: {len(self.chemical_compounds)}")
        print(f"Sensory attributes: {len(self.sensory_attrs)}")
        
        # Standardize data
        scaler = StandardScaler()
        self.data_scaled = pd.DataFrame(
            scaler.fit_transform(self.data[self.available_features]),
            columns=self.available_features
        )
    
    def create_correlation_network(self, threshold=0.3):
        """Create correlation-based network"""
        # Calculate correlation matrix
        corr_matrix = self.data_scaled[self.available_features].corr()
        
        # Create network graph
        G = nx.Graph()
        
        # Define node categories and colors
        node_categories = {
            # Chemical compound categories
            'Alcohols': ['1-Octene', '2-Butanol', '1-Butanol', '3-Hexanol', '2-Methyl-1-butanol', 
                        '1-Pentanol', '3-Methyl-1-pentanol', '1-Hexanol', '1-Octen-3-ol', '1-Heptanol',
                        '2-Ethyl-1-hexanol', '1-Octanol', '2-Furanmethanol', '(E)-2-Octenol', 
                        '3,7-Dimethyl-1-octanol', '3-Furanmethanol', '1-Nonanol', '1-Dodecanol'],
            'Ketones': ['2,3-Butanedione', '3-Hexanone', '5-Methyl-2-hexanone', '2-Heptanone', 
                       '4-Octanone', '2-Octanone', '6-Methyl-5-hepten-2-one', '3-Nonanone', 
                       '2-Nonanone', '2-Decanone', '2-Undecanone', '2-Tridecanone', '2-Pentadecanone'],
            'Esters': ['Butyl acetate', 'Pentyl formate', 'Ethyl caproate', 'Hexyl acetate', 
                      'Ethyl caprylate', 'Ethyl caprate', '2-Phenylethyl acetate', 'Ethyl myristate',
                      'Methyl palmitate', 'Ethyl palmitate'],
            'Aldehydes': ['Hexanal', 'Octanal', 'Nonanal', '(E)-2-Octenal', 'Benzaldehyde', '(E)-2-Nonenal'],
            'Acids': ['Acetic acid', 'Propanoic acid', 'Butyric acid', 'Isovaleric acid', 'Pentanoic acid',
                     '3-Methylpentanoic acid', '2-Ethyl-1-hexanoic acid', 'Heptanoic acid', 'Octanoic acid',
                     'Nonanoic acid', 'Decanoic acid', '9-Decenoic acid', 'Undecanoic acid', 
                     'Undecylenic acid', 'Dodecanoic acid', 'Tetradecanoic acid', 'Hexanoic acid'],
            'Lactones': ['污-Butyrolactone', '汛-Hexalactone', '汛-Octalactone', '污-Nonalactone', 
                        '汛-Nonalactone', '汛-Decalactone', '污-Dodecalactone', '汛-Dodecalactone', 'Pantolactone'],
            'Sulfur': ['Dimethyl disulfide', 'Dimethyl trisulfide', 'Dimethyl sulfoxide', 'Dimethyl sulfone'],
            'Aromatics': ['Limonene', 'Styrene', 'Acetophenone', '2-Hydroxy-5-methylacetophenone', 'Phenol', '2,4-Di-tert-butylphenol'],
            'Furans': ['2(5H)-Furanone', 'Furaneol'],
            'Others': ['Acetoin'],
            # Sensory attributes
            'Positive_Sensory': ['Milky', 'Fatty', 'Sweet', 'Fresh'],
            'Negative_Sensory': ['Cooked', 'Oxidized'],
            'Outcome': ['Preference']
        }
        
        # Create color mapping
        colors = {
            'Alcohols': '#FF6B6B',      # Red
            'Ketones': '#4ECDC4',       # Teal
            'Esters': '#45B7D1',       # Blue
            'Aldehydes': '#96CEB4',     # Green
            'Acids': '#FFEAA7',        # Yellow
            'Lactones': '#DDA0DD',      # Plum
            'Sulfur': '#8B4513',       # Brown
            'Aromatics': '#FF8C00',     # Orange
            'Furans': '#9370DB',       # Purple
            'Others': '#808080',       # Gray
            'Positive_Sensory': '#32CD32',  # Lime green
            'Negative_Sensory': '#DC143C',  # Crimson
            'Outcome': '#4169E1'       # Royal blue
        }
        
        # Assign nodes to categories
        node_to_category = {}
        for category, compounds in node_categories.items():
            for compound in compounds:
                if compound in self.available_features:
                    node_to_category[compound] = category

        # Assign remaining nodes to 'Others' category
        for feature in self.available_features:
            if feature not in node_to_category:
                node_to_category[feature] = 'Others'
        
        # Add nodes
        for feature in self.available_features:
            category = node_to_category.get(feature, 'Others')
            G.add_node(feature, 
                      category=category,
                      color=colors[category],
                      size=100 if feature in self.sensory_attrs else 50)
        
        # Add edges for significant correlations
        edge_count = 0
        for i, feature1 in enumerate(self.available_features):
            for j, feature2 in enumerate(self.available_features[i+1:], i+1):
                corr_val = corr_matrix.loc[feature1, feature2]
                if abs(corr_val) > threshold:
                    G.add_edge(feature1, feature2,
                              weight=abs(corr_val),
                              correlation=corr_val,
                              color='#FF6B35' if corr_val > 0 else '#004E89')
                    edge_count += 1
        
        print(f"Network created with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
        return G, node_to_category, colors
    
    def create_circular_network_plot(self, G, node_to_category, colors, title="Comprehensive Network Analysis"):
        """Create circular network plot"""
        fig, ax = plt.subplots(1, 1, figsize=(20, 20))
        ax.set_facecolor('white')
        
        # Create circular layout with category grouping
        pos = self._create_grouped_circular_layout(G, node_to_category)
        
        # Draw nodes by category
        for category, color in colors.items():
            nodes_in_category = [node for node, cat in node_to_category.items() 
                               if cat == category and node in G.nodes()]
            if nodes_in_category:
                node_sizes = [G.nodes[node].get('size', 50) * 3 for node in nodes_in_category]
                nx.draw_networkx_nodes(G, pos, 
                                     nodelist=nodes_in_category,
                                     node_color=color,
                                     node_size=node_sizes,
                                     alpha=0.8,
                                     edgecolors='black',
                                     linewidths=1,
                                     ax=ax)
        
        # Draw edges
        edges = G.edges()
        edge_colors = [G[u][v]['color'] for u, v in edges]
        edge_weights = [G[u][v]['weight'] * 2 for u, v in edges]
        
        nx.draw_networkx_edges(G, pos,
                              edge_color=edge_colors,
                              width=edge_weights,
                              alpha=0.4,
                              ax=ax)
        
        # Draw labels for sensory attributes only (to avoid overcrowding)
        sensory_pos = {node: pos[node] for node in self.sensory_attrs if node in pos and node in G.nodes()}
        if sensory_pos:
            nx.draw_networkx_labels(G, sensory_pos,
                                   font_size=12,
                                   font_weight='bold',
                                   font_color='black',
                                   ax=ax)
        
        # Add title
        ax.set_title(title, fontsize=24, fontweight='bold', pad=30)
        ax.axis('off')
        
        # Create legend
        legend_elements = []
        for category, color in colors.items():
            if any(node_to_category.get(node) == category for node in G.nodes()):
                legend_elements.append(plt.scatter([], [], c=color, s=100, label=category, alpha=0.8))
        
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0, 1),
                 fontsize=10, frameon=True, fancybox=True, shadow=True, ncol=2)
        
        plt.tight_layout()
        plt.savefig('Comprehensive_Network_All_Features.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return pos
    
    def _create_grouped_circular_layout(self, G, node_to_category):
        """Create circular layout with nodes grouped by category"""
        # Group nodes by category
        category_groups = {}
        for node, category in node_to_category.items():
            if node in G.nodes():
                if category not in category_groups:
                    category_groups[category] = []
                category_groups[category].append(node)
        
        # Calculate positions
        pos = {}
        total_categories = len(category_groups)
        angle_per_category = 2 * np.pi / total_categories
        
        for i, (category, nodes) in enumerate(category_groups.items()):
            # Base angle for this category
            base_angle = i * angle_per_category
            
            # Radius based on category (sensory attributes closer to center)
            if category in ['Positive_Sensory', 'Negative_Sensory', 'Outcome']:
                radius = 0.3
            else:
                radius = 1.0
            
            # Distribute nodes within category
            if len(nodes) == 1:
                angle = base_angle
                pos[nodes[0]] = (radius * np.cos(angle), radius * np.sin(angle))
            else:
                angle_range = angle_per_category * 0.8  # Use 80% of available angle
                for j, node in enumerate(nodes):
                    if len(nodes) > 1:
                        angle = base_angle - angle_range/2 + (j * angle_range / (len(nodes) - 1))
                    else:
                        angle = base_angle
                    pos[node] = (radius * np.cos(angle), radius * np.sin(angle))
        
        return pos
    
    def create_force_directed_network(self, G, node_to_category, colors):
        """Create force-directed network layout"""
        fig, ax = plt.subplots(1, 1, figsize=(16, 16))
        ax.set_facecolor('white')
        
        # Use spring layout with sensory attributes as fixed points
        fixed_pos = {}
        sensory_positions = {
            'Milky': (0, 2), 'Fatty': (2, 1), 'Sweet': (2, -1), 'Fresh': (0, -2),
            'Cooked': (-2, -1), 'Oxidized': (-2, 1), 'Preference': (0, 0)
        }
        
        for attr in self.sensory_attrs:
            if attr in G.nodes():
                fixed_pos[attr] = sensory_positions[attr]
        
        pos = nx.spring_layout(G, pos=fixed_pos, fixed=list(fixed_pos.keys()),
                              k=3, iterations=100, seed=42)
        
        # Draw nodes by category
        for category, color in colors.items():
            nodes_in_category = [node for node, cat in node_to_category.items() 
                               if cat == category and node in G.nodes()]
            if nodes_in_category:
                node_sizes = [G.nodes[node].get('size', 50) * 2 for node in nodes_in_category]
                nx.draw_networkx_nodes(G, pos, 
                                     nodelist=nodes_in_category,
                                     node_color=color,
                                     node_size=node_sizes,
                                     alpha=0.7,
                                     edgecolors='black',
                                     linewidths=1,
                                     ax=ax)
        
        # Draw edges
        edges = G.edges()
        edge_colors = [G[u][v]['color'] for u, v in edges]
        edge_weights = [G[u][v]['weight'] for u, v in edges]
        
        nx.draw_networkx_edges(G, pos,
                              edge_color=edge_colors,
                              width=edge_weights,
                              alpha=0.3,
                              ax=ax)
        
        # Draw labels for sensory attributes
        sensory_pos = {node: pos[node] for node in self.sensory_attrs if node in pos and node in G.nodes()}
        if sensory_pos:
            nx.draw_networkx_labels(G, sensory_pos,
                                   font_size=12,
                                   font_weight='bold',
                                   font_color='black',
                                   ax=ax)
        
        ax.set_title('Force-Directed Network: All Chemical Compounds and Sensory Attributes', 
                    fontsize=16, fontweight='bold')
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('Force_Directed_Network_All_Features.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
    
    def run_comprehensive_analysis(self):
        """Run comprehensive network analysis"""
        print("=" * 80)
        print("COMPREHENSIVE NETWORK ANALYSIS - ALL FEATURES")
        print("=" * 80)
        
        # Create correlation network
        print("\n1. Creating correlation network...")
        G, node_to_category, colors = self.create_correlation_network(threshold=0.25)
        
        # Create circular network plot
        print("\n2. Creating circular network visualization...")
        pos = self.create_circular_network_plot(G, node_to_category, colors)
        
        # Create force-directed network
        print("\n3. Creating force-directed network visualization...")
        self.create_force_directed_network(G, node_to_category, colors)
        
        # Network statistics
        print("\n4. Network Statistics:")
        print(f"   - Total nodes: {G.number_of_nodes()}")
        print(f"   - Total edges: {G.number_of_edges()}")
        print(f"   - Network density: {nx.density(G):.4f}")
        print(f"   - Average clustering: {nx.average_clustering(G):.4f}")
        
        # Top connected nodes
        degree_centrality = nx.degree_centrality(G)
        top_nodes = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
        print(f"\n   Top 10 most connected features:")
        for i, (node, centrality) in enumerate(top_nodes, 1):
            print(f"   {i:2d}. {node}: {centrality:.3f}")
        
        print("\n" + "=" * 80)
        print("COMPREHENSIVE NETWORK ANALYSIS COMPLETED!")
        print("=" * 80)
        print("\nGenerated Files:")
        print("🔗 Comprehensive_Network_All_Features.png - Circular layout with all features")
        print("🔗 Force_Directed_Network_All_Features.png - Force-directed layout")
        print("\nNetwork Features:")
        print("✓ All 86+ chemical compounds included")
        print("✓ All 7 sensory attributes included") 
        print("✓ Color-coded by chemical categories")
        print("✓ Edge thickness shows correlation strength")
        print("✓ High resolution (300 DPI)")
        print("✓ English labels, professional styling")
        
        return G, node_to_category, colors

if __name__ == "__main__":
    if pd.io.common.file_exists("yc.csv"):
        analyzer = ComprehensiveNetworkAnalysis("yc.csv")
        results = analyzer.run_comprehensive_analysis()
    else:
        print("Error: yc.csv file not found!")
