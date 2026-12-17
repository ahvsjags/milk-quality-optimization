#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced Network Visualization for Milk Flavor Compounds
Creates beautiful, publication-ready network diagrams
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

class EnhancedNetworkVisualizer:
    def __init__(self, data_file):
        """Initialize with data loading"""
        # Try different encodings
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                self.data = pd.read_csv(data_file, encoding=encoding)
                print(f"Successfully loaded data with {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        
        self.prepare_data()
        
    def prepare_data(self):
        """Prepare data for visualization"""
        # Get compound and attribute names
        self.compound_names = self.data.columns[:-7].tolist()
        self.attribute_names = self.data.columns[-7:].tolist()
        
        # Separate compounds and attributes
        self.compounds = self.data.iloc[:, :-7]
        self.attributes = self.data.iloc[:, -7:]
        
        # Clean compound names for better display
        self.clean_compound_names = {}
        for compound in self.compound_names:
            # Replace encoding artifacts with proper symbols
            clean_name = compound.replace('汛', 'δ').replace('污', 'γ')
            self.clean_compound_names[compound] = clean_name
        
        # Identify compound categories
        self.categorize_compounds()
        
    def categorize_compounds(self):
        """Categorize compounds for visualization"""
        self.primary_sweet = []
        self.secondary_sweet = []
        self.fatty_compounds = []
        self.milky_compounds = []
        self.other_compounds = []
        
        for compound in self.compound_names:
            compound_lower = compound.lower()
            clean_name = self.clean_compound_names[compound].lower()
            
            if 'lactone' in compound_lower:
                if any(x in clean_name for x in ['δ-octalactone', 'γ-dodecalactone', 'δ-dodecalactone']):
                    self.primary_sweet.append(compound)
                elif any(x in clean_name for x in ['δ-hexalactone', 'γ-butyrolactone']):
                    self.secondary_sweet.append(compound)
                else:
                    self.secondary_sweet.append(compound)
            elif any(keyword in compound_lower for keyword in ['acid', 'ester']):
                self.fatty_compounds.append(compound)
            elif any(keyword in compound_lower for keyword in ['alcohol', 'aldehyde']):
                self.milky_compounds.append(compound)
            else:
                self.other_compounds.append(compound)
    
    def calculate_correlations(self):
        """Calculate correlation matrices"""
        # Compound-attribute correlations
        self.compound_attr_corr = pd.DataFrame(
            index=self.compound_names,
            columns=self.attribute_names
        )
        
        for compound in self.compound_names:
            for attribute in self.attribute_names:
                corr, _ = pearsonr(self.compounds[compound], self.attributes[attribute])
                self.compound_attr_corr.loc[compound, attribute] = corr
        
        self.compound_attr_corr = self.compound_attr_corr.astype(float)
        
        # Compound-compound correlations
        self.compound_corr = self.compounds.corr()
    
    def create_stunning_network(self, threshold=0.3):
        """Create a stunning network visualization"""
        self.calculate_correlations()
        
        # Create network graph
        G = nx.Graph()
        
        # Define node categories and colors
        node_categories = {
            'Primary Sweet (Lactones)': {'compounds': self.primary_sweet, 'color': '#FF4757', 'size': 30},
            'Secondary Sweet (Lactones)': {'compounds': self.secondary_sweet, 'color': '#FF6B35', 'size': 25},
            'Fatty Compounds': {'compounds': self.fatty_compounds[:8], 'color': '#3742FA', 'size': 20},
            'Milky Compounds': {'compounds': self.milky_compounds[:8], 'color': '#2ED573', 'size': 20},
            'Other Compounds': {'compounds': self.other_compounds[:5], 'color': '#A4B0BE', 'size': 15},
            'Sensory Attributes': {'compounds': self.attribute_names, 'color': '#5F27CD', 'size': 35}
        }
        
        # Add nodes
        for category, info in node_categories.items():
            for compound in info['compounds']:
                node_type = 'attribute' if category == 'Sensory Attributes' else 'compound'
                G.add_node(compound, category=category, type=node_type, 
                          color=info['color'], size=info['size'])
        
        # Add edges based on correlations
        for compound in G.nodes():
            if G.nodes[compound]['type'] == 'compound':
                for attribute in self.attribute_names:
                    if attribute in G.nodes():
                        corr = abs(self.compound_attr_corr.loc[compound, attribute])
                        if corr > threshold:
                            G.add_edge(compound, attribute, weight=corr, 
                                     edge_type='compound_attribute')
        
        # Add strong compound-compound correlations
        compounds_in_graph = [n for n in G.nodes() if G.nodes[n]['type'] == 'compound']
        for i, comp1 in enumerate(compounds_in_graph):
            for comp2 in compounds_in_graph[i+1:]:
                if comp1 in self.compound_corr.index and comp2 in self.compound_corr.columns:
                    corr = abs(self.compound_corr.loc[comp1, comp2])
                    if corr > threshold + 0.2:  # Higher threshold for compound-compound
                        G.add_edge(comp1, comp2, weight=corr, 
                                 edge_type='compound_compound')
        
        return G
    
    def visualize_network(self, G, title="Milk Flavor Compound Network Analysis"):
        """Create beautiful network visualization"""
        # Calculate layout with better spacing
        pos = nx.spring_layout(G, k=5, iterations=100, seed=42)
        
        # Create traces for each category
        traces = []
        
        # Get unique categories
        categories = set(G.nodes[node]['category'] for node in G.nodes())
        
        for category in categories:
            nodes_in_category = [node for node in G.nodes() 
                               if G.nodes[node]['category'] == category]
            
            if not nodes_in_category:
                continue
                
            # Get positions and properties
            x_coords = [pos[node][0] for node in nodes_in_category]
            y_coords = [pos[node][1] for node in nodes_in_category]
            sizes = [G.nodes[node]['size'] for node in nodes_in_category]
            color = G.nodes[nodes_in_category[0]]['color']
            
            # Clean names for display
            display_names = []
            for node in nodes_in_category:
                if node in self.clean_compound_names:
                    display_names.append(self.clean_compound_names[node])
                else:
                    display_names.append(node)
            
            # Create trace
            trace = go.Scatter(
                x=x_coords, y=y_coords,
                mode='markers+text',
                marker=dict(
                    size=sizes,
                    color=color,
                    line=dict(width=3, color='white'),
                    opacity=0.8
                ),
                text=display_names,
                textposition="middle center",
                textfont=dict(size=10, color='white', family='Arial Black'),
                name=category,
                hovertemplate='<b>%{text}</b><br>Category: ' + category + '<extra></extra>'
            )
            traces.append(trace)
        
        # Create edge traces
        edge_x, edge_y = [], []
        edge_weights = []
        
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            weight = G.edges[edge]['weight']
            
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_weights.append(weight)
        
        # Create edge trace
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            mode='lines',
            line=dict(width=2, color='rgba(100,100,100,0.4)'),
            hoverinfo='none',
            showlegend=False
        )
        
        # Create figure
        fig = go.Figure(data=[edge_trace] + traces)
        
        fig.update_layout(
            title=dict(
                text=f'<b>{title}</b><br>' +
                     '<i>Focus on Sweet Lactones (δ-Octalactone, γ-Dodecalactone, δ-Dodecalactone)</i><br>' +
                     '<span style="font-size:12px">Node size indicates importance • Edge thickness shows correlation strength</span>',
                x=0.5,
                font=dict(size=18, family='Arial')
            ),
            showlegend=True,
            legend=dict(
                x=0.02, y=0.98,
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='rgba(0,0,0,0.2)',
                borderwidth=1
            ),
            hovermode='closest',
            margin=dict(b=20, l=5, r=5, t=100),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='white',
            paper_bgcolor='white',
            width=1400,
            height=900
        )
        
        return fig
    
    def create_comprehensive_visualization(self):
        """Create comprehensive visualization suite"""
        print("Creating enhanced network visualizations...")
        
        # Create main network
        G = self.create_stunning_network(threshold=0.25)
        main_fig = self.visualize_network(G, "Comprehensive Milk Flavor Network")
        
        # Create focused sweet compounds network
        G_sweet = self.create_focused_sweet_network(threshold=0.2)
        sweet_fig = self.visualize_network(G_sweet, "Sweet Lactone Compounds Network")
        
        # Save visualizations
        main_fig.write_html("enhanced_network_comprehensive.html")
        sweet_fig.write_html("enhanced_network_sweet_focus.html")
        
        print("✓ Enhanced network visualizations saved:")
        print("  • enhanced_network_comprehensive.html")
        print("  • enhanced_network_sweet_focus.html")
        
        return main_fig, sweet_fig
    
    def create_focused_sweet_network(self, threshold=0.2):
        """Create network focused on sweet compounds"""
        G = nx.Graph()
        
        # Focus on sweet compounds and key attributes
        focus_compounds = self.primary_sweet + self.secondary_sweet
        focus_attributes = ['Sweet', 'Milky', 'Fatty', 'Preference']
        
        # Add nodes
        for compound in focus_compounds:
            category = 'Primary Sweet' if compound in self.primary_sweet else 'Secondary Sweet'
            color = '#FF4757' if compound in self.primary_sweet else '#FF6B35'
            size = 35 if compound in self.primary_sweet else 25
            G.add_node(compound, category=category, type='compound', 
                      color=color, size=size)
        
        for attr in focus_attributes:
            G.add_node(attr, category='Key Attributes', type='attribute',
                      color='#5F27CD', size=40)
        
        # Add edges
        for compound in focus_compounds:
            for attr in focus_attributes:
                corr = abs(self.compound_attr_corr.loc[compound, attr])
                if corr > threshold:
                    G.add_edge(compound, attr, weight=corr)
        
        return G


def main():
    """Main execution function"""
    print("🎨 Creating Enhanced Network Visualizations")
    print("=" * 50)
    
    # Initialize visualizer
    visualizer = EnhancedNetworkVisualizer('../yc.csv')
    
    # Create visualizations
    main_fig, sweet_fig = visualizer.create_comprehensive_visualization()
    
    print(f"\n📊 Network Analysis Summary:")
    print(f"• Primary sweet compounds: {len(visualizer.primary_sweet)}")
    print(f"• Secondary sweet compounds: {len(visualizer.secondary_sweet)}")
    print(f"• Fatty compounds: {len(visualizer.fatty_compounds)}")
    print(f"• Milky compounds: {len(visualizer.milky_compounds)}")
    
    return visualizer, main_fig, sweet_fig


if __name__ == "__main__":
    visualizer, main_fig, sweet_fig = main()
