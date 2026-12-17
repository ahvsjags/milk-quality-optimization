"""
Simple Comprehensive Network Analysis for All Features
Creates network visualization for all chemical compounds and sensory attributes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib to non-interactive backend
import matplotlib
matplotlib.use('Agg')

class SimpleComprehensiveNetwork:
    def __init__(self, data_path):
        """Initialize network analysis"""
        # Load data
        try:
            self.data = pd.read_csv(data_path, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                self.data = pd.read_csv(data_path, encoding='gbk')
            except UnicodeDecodeError:
                self.data = pd.read_csv(data_path, encoding='latin-1')
        
        # Define all requested features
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
    
    def create_network(self, threshold=0.3):
        """Create correlation network"""
        # Calculate correlation matrix
        corr_matrix = self.data_scaled[self.available_features].corr()
        
        # Create network graph
        G = nx.Graph()
        
        # Add all nodes
        for feature in self.available_features:
            # Determine node type and color
            if feature in self.sensory_attrs:
                if feature == 'Preference':
                    node_color = '#4169E1'  # Royal blue for preference
                    node_size = 800
                elif feature in ['Cooked', 'Oxidized']:
                    node_color = '#DC143C'  # Crimson for negative attributes
                    node_size = 400
                else:
                    node_color = '#32CD32'  # Lime green for positive attributes
                    node_size = 400
            else:
                node_color = '#FFB347'  # Peach for chemical compounds
                node_size = 200
            
            G.add_node(feature, color=node_color, size=node_size)
        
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
        return G
    
    def create_circular_layout_plot(self, G):
        """Create circular layout network plot"""
        fig, ax = plt.subplots(1, 1, figsize=(20, 20))
        ax.set_facecolor('white')
        
        # Create circular layout
        pos = nx.circular_layout(G, scale=3)
        
        # Draw nodes
        node_colors = [G.nodes[node]['color'] for node in G.nodes()]
        node_sizes = [G.nodes[node]['size'] for node in G.nodes()]
        
        nx.draw_networkx_nodes(G, pos,
                              node_color=node_colors,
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
        
        # Draw labels only for sensory attributes (to avoid overcrowding)
        sensory_labels = {node: node for node in G.nodes() if node in self.sensory_attrs}
        nx.draw_networkx_labels(G, pos,
                               labels=sensory_labels,
                               font_size=14,
                               font_weight='bold',
                               font_color='black',
                               ax=ax)
        
        # Add title
        ax.set_title('Comprehensive Network Analysis: All Chemical Compounds and Sensory Attributes', 
                    fontsize=20, fontweight='bold', pad=30)
        ax.axis('off')
        
        # Create legend
        legend_elements = [
            plt.scatter([], [], c='#4169E1', s=200, label='Preference (Outcome)', alpha=0.8),
            plt.scatter([], [], c='#32CD32', s=200, label='Positive Sensory Attributes', alpha=0.8),
            plt.scatter([], [], c='#DC143C', s=200, label='Negative Sensory Attributes', alpha=0.8),
            plt.scatter([], [], c='#FFB347', s=200, label='Chemical Compounds', alpha=0.8),
            plt.Line2D([0], [0], color='#FF6B35', lw=3, label='Positive Correlation'),
            plt.Line2D([0], [0], color='#004E89', lw=3, label='Negative Correlation')
        ]
        
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1, 1),
                 fontsize=12, frameon=True, fancybox=True, shadow=True)
        
        plt.tight_layout()
        plt.savefig('Comprehensive_Network_Circular_All_Features.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return pos
    
    def create_spring_layout_plot(self, G):
        """Create spring layout network plot"""
        fig, ax = plt.subplots(1, 1, figsize=(16, 16))
        ax.set_facecolor('white')
        
        # Create spring layout with sensory attributes positioned centrally
        # First, create positions for sensory attributes
        sensory_pos = {}
        if 'Preference' in G.nodes():
            sensory_pos['Preference'] = (0, 0)  # Center
        
        # Position other sensory attributes around preference
        other_sensory = [attr for attr in self.sensory_attrs if attr != 'Preference' and attr in G.nodes()]
        if other_sensory:
            angles = np.linspace(0, 2*np.pi, len(other_sensory), endpoint=False)
            for i, attr in enumerate(other_sensory):
                sensory_pos[attr] = (1.5 * np.cos(angles[i]), 1.5 * np.sin(angles[i]))
        
        # Use spring layout with fixed sensory positions
        pos = nx.spring_layout(G, pos=sensory_pos, fixed=list(sensory_pos.keys()),
                              k=2, iterations=100, seed=42)
        
        # Draw nodes
        node_colors = [G.nodes[node]['color'] for node in G.nodes()]
        node_sizes = [G.nodes[node]['size'] for node in G.nodes()]
        
        nx.draw_networkx_nodes(G, pos,
                              node_color=node_colors,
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
        sensory_labels = {node: node for node in G.nodes() if node in self.sensory_attrs}
        nx.draw_networkx_labels(G, pos,
                               labels=sensory_labels,
                               font_size=12,
                               font_weight='bold',
                               font_color='black',
                               ax=ax)
        
        ax.set_title('Spring Layout Network: Chemical Compounds and Sensory Attributes', 
                    fontsize=16, fontweight='bold')
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('Comprehensive_Network_Spring_All_Features.png', dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
    
    def create_summary_statistics(self, G):
        """Create network summary statistics"""
        print("\n" + "=" * 60)
        print("NETWORK STATISTICS")
        print("=" * 60)
        
        # Basic statistics
        print(f"Total nodes: {G.number_of_nodes()}")
        print(f"Total edges: {G.number_of_edges()}")
        print(f"Network density: {nx.density(G):.4f}")
        
        if G.number_of_edges() > 0:
            print(f"Average clustering coefficient: {nx.average_clustering(G):.4f}")
        
        # Degree centrality
        degree_centrality = nx.degree_centrality(G)
        top_nodes = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
        
        print(f"\nTop 10 most connected features:")
        for i, (node, centrality) in enumerate(top_nodes, 1):
            node_type = "Sensory" if node in self.sensory_attrs else "Chemical"
            print(f"{i:2d}. {node} ({node_type}): {centrality:.3f}")
        
        # Sensory attribute connections
        print(f"\nSensory attribute connections:")
        for attr in self.sensory_attrs:
            if attr in G.nodes():
                degree = G.degree(attr)
                print(f"   {attr}: {degree} connections")
    
    def run_analysis(self):
        """Run comprehensive network analysis"""
        print("=" * 80)
        print("COMPREHENSIVE NETWORK ANALYSIS - ALL FEATURES")
        print("=" * 80)
        
        # Create network
        print("\n1. Creating correlation network...")
        G = self.create_network(threshold=0.25)
        
        # Create visualizations
        print("\n2. Creating circular layout visualization...")
        self.create_circular_layout_plot(G)
        
        print("\n3. Creating spring layout visualization...")
        self.create_spring_layout_plot(G)
        
        # Statistics
        print("\n4. Generating network statistics...")
        self.create_summary_statistics(G)
        
        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETED!")
        print("=" * 80)
        print("\nGenerated Files:")
        print("🔗 Comprehensive_Network_Circular_All_Features.png")
        print("🔗 Comprehensive_Network_Spring_All_Features.png")
        print("\nNetwork Features:")
        print(f"✓ {len(self.chemical_compounds)} chemical compounds")
        print(f"✓ {len(self.sensory_attrs)} sensory attributes")
        print("✓ Color-coded by feature type")
        print("✓ Edge thickness shows correlation strength")
        print("✓ High resolution (300 DPI)")
        print("✓ English labels, professional styling")
        
        return G

if __name__ == "__main__":
    if pd.io.common.file_exists("yc.csv"):
        analyzer = SimpleComprehensiveNetwork("yc.csv")
        network = analyzer.run_analysis()
    else:
        print("Error: yc.csv file not found!")
