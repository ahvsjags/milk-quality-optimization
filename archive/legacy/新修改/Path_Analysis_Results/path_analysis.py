#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Path Analysis for Milk Flavor Compounds
Focus on Sweet, Fatty, and Milky attributes with emphasis on lactones
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import networkx as nx
from scipy.stats import pearsonr, spearmanr
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualization
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class MilkFlavorPathAnalysis:
    def __init__(self, data_file):
        """Initialize the path analysis with data loading and preprocessing"""
        # Try different encodings to handle the CSV file
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1', 'cp1252']

        for encoding in encodings:
            try:
                self.data = pd.read_csv(data_file, encoding=encoding)
                print(f"Successfully loaded data with {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("Could not decode the CSV file with any of the attempted encodings")

        self.prepare_data()
        
    def prepare_data(self):
        """Prepare and clean the data for analysis"""
        # Get compound names (all columns except the last 7 which are attributes)
        self.compound_names = self.data.columns[:-7].tolist()
        self.attribute_names = self.data.columns[-7:].tolist()
        
        # Separate compounds and attributes
        self.compounds = self.data.iloc[:, :-7]
        self.attributes = self.data.iloc[:, -7:]
        
        # Define key sweet compounds (lactones) - focus compounds
        # Note: The CSV file has encoding issues, so we'll search for lactone patterns
        self.primary_sweet_compounds = []
        self.secondary_sweet_compounds = []

        # Find lactone compounds by searching for lactone patterns
        for compound in self.compound_names:
            compound_lower = compound.lower()
            if 'lactone' in compound_lower:
                if 'octalactone' in compound_lower or 'dodecalactone' in compound_lower:
                    self.primary_sweet_compounds.append(compound)
                elif 'hexalactone' in compound_lower or 'butyrolactone' in compound_lower:
                    self.secondary_sweet_compounds.append(compound)
                else:
                    # Other lactones are also sweet-related
                    self.secondary_sweet_compounds.append(compound)
        
        print(f"Primary sweet compounds found: {self.primary_sweet_compounds}")
        print(f"Secondary sweet compounds found: {self.secondary_sweet_compounds}")
        
        # Identify fatty and milky related compounds
        self.fatty_milky_compounds = []
        fatty_keywords = ['acid', 'ester', 'alcohol', 'aldehyde']
        
        for compound in self.compound_names:
            if any(keyword in compound.lower() for keyword in fatty_keywords):
                self.fatty_milky_compounds.append(compound)
        
        print(f"Found {len(self.fatty_milky_compounds)} fatty/milky related compounds")
        
    def calculate_correlations(self):
        """Calculate correlations between compounds and attributes"""
        # Calculate correlation matrix between compounds and attributes
        self.compound_attribute_corr = pd.DataFrame(
            index=self.compound_names,
            columns=self.attribute_names
        )
        
        for compound in self.compound_names:
            for attribute in self.attribute_names:
                corr, p_value = pearsonr(self.compounds[compound], self.attributes[attribute])
                self.compound_attribute_corr.loc[compound, attribute] = corr
        
        # Convert to numeric
        self.compound_attribute_corr = self.compound_attribute_corr.astype(float)
        
        # Calculate compound-compound correlations
        self.compound_corr = self.compounds.corr()
        
        return self.compound_attribute_corr, self.compound_corr
    
    def create_network_graph(self, threshold=0.5):
        """Create network graph showing relationships between compounds and attributes"""
        G = nx.Graph()
        
        # Add nodes for compounds and attributes
        for compound in self.compound_names:
            node_type = 'primary_sweet' if compound in self.primary_sweet_compounds else \
                       'secondary_sweet' if compound in self.secondary_sweet_compounds else \
                       'fatty_milky' if compound in self.fatty_milky_compounds else 'other'
            G.add_node(compound, type='compound', category=node_type)
        
        for attribute in self.attribute_names:
            G.add_node(attribute, type='attribute', category='attribute')
        
        # Add edges based on correlation threshold
        for compound in self.compound_names:
            for attribute in self.attribute_names:
                corr = abs(self.compound_attribute_corr.loc[compound, attribute])
                if corr > threshold:
                    G.add_edge(compound, attribute, weight=corr, type='compound_attribute')
        
        # Add compound-compound edges for high correlations
        for i, compound1 in enumerate(self.compound_names):
            for compound2 in self.compound_names[i+1:]:
                corr = abs(self.compound_corr.loc[compound1, compound2])
                if corr > threshold:
                    G.add_edge(compound1, compound2, weight=corr, type='compound_compound')
        
        self.network_graph = G
        return G
    
    def visualize_network_plotly(self, threshold=0.5):
        """Create interactive network visualization using Plotly"""
        G = self.create_network_graph(threshold)
        
        # Calculate layout
        pos = nx.spring_layout(G, k=3, iterations=50, seed=42)
        
        # Prepare node traces
        node_traces = {}
        colors = {
            'primary_sweet': '#FF6B6B',      # Red for primary sweet compounds
            'secondary_sweet': '#FF9F43',     # Orange for secondary sweet compounds  
            'fatty_milky': '#54A0FF',        # Blue for fatty/milky compounds
            'other': '#C7ECEE',              # Light blue for other compounds
            'attribute': '#5F27CD'           # Purple for attributes
        }
        
        for category in colors.keys():
            node_traces[category] = go.Scatter(
                x=[], y=[], mode='markers+text',
                marker=dict(size=[], color=colors[category], line=dict(width=2, color='white')),
                text=[], textposition="middle center",
                name=category.replace('_', ' ').title(),
                hovertemplate='<b>%{text}</b><br>Category: ' + category + '<extra></extra>'
            )
        
        # Add nodes to traces
        for node in G.nodes():
            x, y = pos[node]
            node_data = G.nodes[node]
            
            if node_data['type'] == 'attribute':
                category = 'attribute'
                size = 25
            else:
                category = node_data['category']
                size = 20 if category in ['primary_sweet', 'secondary_sweet'] else 15
            
            node_traces[category]['x'] += (x,)
            node_traces[category]['y'] += (y,)
            node_traces[category]['text'] += (node,)
            node_traces[category]['marker']['size'] += (size,)
        
        # Create edge traces
        edge_x = []
        edge_y = []

        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]

            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y, mode='lines',
            line=dict(width=1, color='rgba(125,125,125,0.5)'),
            hoverinfo='none'
        )
        
        # Create figure
        fig = go.Figure(data=[edge_trace] + list(node_traces.values()),
                       layout=go.Layout(
                           title=dict(
                               text='<b>Milk Flavor Compound Network Analysis</b><br>' +
                                    '<i>Focus on Sweet Lactones, Fatty and Milky Compounds</i>',
                               x=0.5, font=dict(size=20)
                           ),
                           showlegend=True,
                           hovermode='closest',
                           margin=dict(b=20,l=5,r=5,t=80),
                           annotations=[
                               dict(
                                   text="Node size indicates importance<br>" +
                                        "Edge thickness shows correlation strength<br>" +
                                        f"Correlation threshold: {threshold}",
                                   showarrow=False,
                                   xref="paper", yref="paper",
                                   x=0.005, y=-0.002,
                                   xanchor="left", yanchor="bottom",
                                   font=dict(size=12)
                               )
                           ],
                           xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           plot_bgcolor='white',
                           width=1200, height=800
                       ))
        
        return fig

    def create_pathway_heatmap(self):
        """Create heatmap showing correlations between key compounds and attributes"""
        # Focus on sweet, fatty, and milky attributes
        key_attributes = ['Sweet', 'Fatty', 'Milky']

        # Combine primary and secondary sweet compounds with some fatty/milky compounds
        key_compounds = (self.primary_sweet_compounds +
                        self.secondary_sweet_compounds +
                        self.fatty_milky_compounds[:10])  # Top 10 fatty/milky compounds

        # Create subset correlation matrix
        subset_corr = self.compound_attribute_corr.loc[key_compounds, key_attributes]

        # Create heatmap
        fig, ax = plt.subplots(figsize=(12, 16))

        # Create custom colormap
        cmap = sns.diverging_palette(250, 10, as_cmap=True)

        # Plot heatmap
        sns.heatmap(subset_corr,
                   annot=True,
                   cmap=cmap,
                   center=0,
                   square=True,
                   fmt='.3f',
                   cbar_kws={"shrink": .8},
                   ax=ax)

        plt.title('Correlation Heatmap: Key Compounds vs Sweet/Fatty/Milky Attributes',
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Sensory Attributes', fontsize=14, fontweight='bold')
        plt.ylabel('Chemical Compounds', fontsize=14, fontweight='bold')

        # Rotate labels for better readability
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        plt.tight_layout()
        return fig

    def create_pca_analysis(self):
        """Perform PCA analysis on compounds and visualize"""
        # Standardize the data
        scaler = StandardScaler()
        compounds_scaled = scaler.fit_transform(self.compounds)

        # Perform PCA
        pca = PCA(n_components=3)
        pca_result = pca.fit_transform(compounds_scaled)

        # Create DataFrame for PCA results
        pca_df = pd.DataFrame(data=pca_result, columns=['PC1', 'PC2', 'PC3'])

        # Add attributes to PCA DataFrame
        for attr in self.attribute_names:
            pca_df[attr] = self.attributes[attr].values

        # Create 3D PCA plot
        fig = px.scatter_3d(pca_df, x='PC1', y='PC2', z='PC3',
                           color='Sweet', size='Fatty',
                           hover_data=['Milky', 'Preference'],
                           title='3D PCA Analysis: Compound Space Colored by Sweet Intensity',
                           labels={'Sweet': 'Sweet Intensity'})

        fig.update_layout(
            scene=dict(
                xaxis_title=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)',
                yaxis_title=f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)',
                zaxis_title=f'PC3 ({pca.explained_variance_ratio_[2]:.1%} variance)'
            ),
            width=900, height=700
        )

        return fig, pca, pca_df

    def analyze_sweet_pathways(self):
        """Detailed analysis of sweet compound pathways"""
        # Focus on sweet attribute correlations
        sweet_corr = self.compound_attribute_corr['Sweet'].sort_values(ascending=False)

        # Get top compounds correlated with sweetness
        top_sweet_compounds = sweet_corr.head(15)

        # Create pathway visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

        # Bar plot of top sweet correlations
        colors = ['#FF6B6B' if comp in self.primary_sweet_compounds else
                 '#FF9F43' if comp in self.secondary_sweet_compounds else
                 '#54A0FF' if comp in self.fatty_milky_compounds else '#C7ECEE'
                 for comp in top_sweet_compounds.index]

        bars = ax1.barh(range(len(top_sweet_compounds)), top_sweet_compounds.values, color=colors)
        ax1.set_yticks(range(len(top_sweet_compounds)))
        ax1.set_yticklabels(top_sweet_compounds.index, fontsize=10)
        ax1.set_xlabel('Correlation with Sweet Attribute', fontsize=12, fontweight='bold')
        ax1.set_title('Top 15 Compounds Correlated with Sweetness', fontsize=14, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)

        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, top_sweet_compounds.values)):
            ax1.text(value + 0.01 if value > 0 else value - 0.01, i, f'{value:.3f}',
                    va='center', ha='left' if value > 0 else 'right', fontsize=9)

        # Scatter plot: Sweet vs other attributes for key compounds
        key_sweet_data = self.compounds[self.primary_sweet_compounds + self.secondary_sweet_compounds]
        sweet_intensity = self.attributes['Sweet']

        # Calculate average concentration of sweet compounds for each sample
        avg_sweet_conc = key_sweet_data.mean(axis=1)

        scatter = ax2.scatter(avg_sweet_conc, sweet_intensity,
                            c=self.attributes['Preference'],
                            cmap='viridis', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)

        ax2.set_xlabel('Average Sweet Compound Concentration', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Sweet Attribute Score', fontsize=12, fontweight='bold')
        ax2.set_title('Sweet Compounds vs Sweet Perception', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax2)
        cbar.set_label('Preference Score', fontsize=11, fontweight='bold')

        plt.tight_layout()
        return fig, top_sweet_compounds

    def create_compound_clustering(self):
        """Cluster compounds based on their attribute correlations"""
        # Use correlation with attributes for clustering
        clustering_data = self.compound_attribute_corr.values

        # Determine optimal number of clusters
        silhouette_scores = []
        K_range = range(2, 8)

        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(clustering_data)
            silhouette_avg = silhouette_score(clustering_data, cluster_labels)
            silhouette_scores.append(silhouette_avg)

        optimal_k = K_range[np.argmax(silhouette_scores)]

        # Perform clustering with optimal k
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(clustering_data)

        # Create cluster visualization
        fig = px.scatter_matrix(
            pd.DataFrame(clustering_data,
                        columns=self.attribute_names,
                        index=self.compound_names),
            color=cluster_labels,
            title=f'Compound Clustering Based on Attribute Correlations (k={optimal_k})',
            width=1000, height=800
        )

        # Create cluster summary
        cluster_summary = {}
        for i in range(optimal_k):
            cluster_compounds = [self.compound_names[j] for j in range(len(self.compound_names))
                               if cluster_labels[j] == i]
            cluster_summary[f'Cluster_{i}'] = cluster_compounds

        return fig, cluster_summary, optimal_k

    def generate_comprehensive_report(self, output_dir='./'):
        """Generate comprehensive analysis report with all visualizations"""
        print("Starting comprehensive path analysis...")

        # Calculate correlations
        print("Calculating correlations...")
        self.calculate_correlations()

        # Create output directory if it doesn't exist
        import os
        os.makedirs(output_dir, exist_ok=True)

        # 1. Network Analysis
        print("Creating network visualization...")
        network_fig = self.visualize_network_plotly(threshold=0.4)
        network_fig.write_html(f"{output_dir}/network_analysis.html")
        print(f"✓ Network analysis saved to {output_dir}/network_analysis.html")

        # 2. Correlation Heatmap
        print("Creating correlation heatmap...")
        heatmap_fig = self.create_pathway_heatmap()
        heatmap_fig.savefig(f"{output_dir}/correlation_heatmap.png", dpi=300, bbox_inches='tight')
        plt.close(heatmap_fig)
        print(f"✓ Correlation heatmap saved to {output_dir}/correlation_heatmap.png")

        # 3. PCA Analysis
        print("Performing PCA analysis...")
        pca_fig, pca_model, pca_df = self.create_pca_analysis()
        pca_fig.write_html(f"{output_dir}/pca_analysis.html")
        print(f"✓ PCA analysis saved to {output_dir}/pca_analysis.html")

        # 4. Sweet Pathway Analysis
        print("Analyzing sweet pathways...")
        sweet_fig, top_sweet = self.analyze_sweet_pathways()
        sweet_fig.savefig(f"{output_dir}/sweet_pathway_analysis.png", dpi=300, bbox_inches='tight')
        plt.close(sweet_fig)
        print(f"✓ Sweet pathway analysis saved to {output_dir}/sweet_pathway_analysis.png")

        # 5. Compound Clustering
        print("Performing compound clustering...")
        cluster_fig, cluster_summary, optimal_k = self.create_compound_clustering()
        cluster_fig.write_html(f"{output_dir}/compound_clustering.html")
        print(f"✓ Compound clustering saved to {output_dir}/compound_clustering.html")

        # 6. Save detailed results to CSV
        print("Saving detailed results...")

        # Correlation matrices
        self.compound_attribute_corr.to_csv(f"{output_dir}/compound_attribute_correlations.csv")

        # Top sweet compounds
        top_sweet.to_csv(f"{output_dir}/top_sweet_compounds.csv")

        # PCA results
        pca_df.to_csv(f"{output_dir}/pca_results.csv", index=False)

        # Cluster assignments
        cluster_df = pd.DataFrame({
            'Compound': self.compound_names,
            'Cluster': [f'Cluster_{i}' for i in range(len(self.compound_names))]
        })
        cluster_df.to_csv(f"{output_dir}/compound_clusters.csv", index=False)

        print(f"✓ Detailed results saved to CSV files in {output_dir}/")

        # 7. Generate summary report
        self.generate_summary_report(output_dir, top_sweet, cluster_summary, optimal_k)

        print("\n🎉 Comprehensive path analysis completed!")
        print(f"📁 All results saved in: {output_dir}")

        return {
            'network_fig': network_fig,
            'pca_fig': pca_fig,
            'cluster_fig': cluster_fig,
            'top_sweet_compounds': top_sweet,
            'cluster_summary': cluster_summary
        }

    def generate_summary_report(self, output_dir, top_sweet, cluster_summary, optimal_k):
        """Generate a text summary report"""
        report_path = f"{output_dir}/analysis_summary_report.txt"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("COMPREHENSIVE MILK FLAVOR COMPOUND PATH ANALYSIS REPORT\n")
            f.write("=" * 80 + "\n\n")

            f.write("ANALYSIS OVERVIEW\n")
            f.write("-" * 40 + "\n")
            f.write(f"Total compounds analyzed: {len(self.compound_names)}\n")
            f.write(f"Total attributes analyzed: {len(self.attribute_names)}\n")
            f.write(f"Primary sweet compounds identified: {len(self.primary_sweet_compounds)}\n")
            f.write(f"Secondary sweet compounds identified: {len(self.secondary_sweet_compounds)}\n")
            f.write(f"Fatty/milky compounds identified: {len(self.fatty_milky_compounds)}\n\n")

            f.write("KEY SWEET COMPOUNDS (PRIMARY FOCUS)\n")
            f.write("-" * 40 + "\n")
            for compound in self.primary_sweet_compounds:
                f.write(f"• {compound}\n")
            f.write("\n")

            f.write("SECONDARY SWEET COMPOUNDS\n")
            f.write("-" * 40 + "\n")
            for compound in self.secondary_sweet_compounds:
                f.write(f"• {compound}\n")
            f.write("\n")

            f.write("TOP 10 COMPOUNDS CORRELATED WITH SWEETNESS\n")
            f.write("-" * 40 + "\n")
            for i, (compound, corr) in enumerate(top_sweet.head(10).items(), 1):
                f.write(f"{i:2d}. {compound:<30} (r = {corr:.3f})\n")
            f.write("\n")

            f.write(f"COMPOUND CLUSTERING RESULTS (k = {optimal_k})\n")
            f.write("-" * 40 + "\n")
            for cluster_name, compounds in cluster_summary.items():
                f.write(f"\n{cluster_name}:\n")
                for compound in compounds[:5]:  # Show first 5 compounds per cluster
                    f.write(f"  • {compound}\n")
                if len(compounds) > 5:
                    f.write(f"  ... and {len(compounds) - 5} more compounds\n")
            f.write("\n")

            f.write("ANALYSIS FILES GENERATED\n")
            f.write("-" * 40 + "\n")
            f.write("• network_analysis.html - Interactive network visualization\n")
            f.write("• correlation_heatmap.png - Correlation heatmap\n")
            f.write("• pca_analysis.html - Interactive PCA analysis\n")
            f.write("• sweet_pathway_analysis.png - Sweet pathway analysis\n")
            f.write("• compound_clustering.html - Interactive clustering results\n")
            f.write("• compound_attribute_correlations.csv - Detailed correlation data\n")
            f.write("• top_sweet_compounds.csv - Top sweet compounds ranking\n")
            f.write("• pca_results.csv - PCA analysis results\n")
            f.write("• compound_clusters.csv - Cluster assignments\n")
            f.write("• analysis_summary_report.txt - This summary report\n\n")

            f.write("=" * 80 + "\n")
            f.write("Analysis completed successfully!\n")
            f.write("=" * 80 + "\n")

        print(f"✓ Summary report saved to {report_path}")


def main():
    """Main execution function"""
    print("🧪 Starting Milk Flavor Compound Path Analysis")
    print("=" * 60)

    # Initialize analysis
    analyzer = MilkFlavorPathAnalysis('../yc.csv')

    # Generate comprehensive report
    results = analyzer.generate_comprehensive_report('./results/')

    print("\n📊 Analysis Summary:")
    print(f"• Primary sweet compounds: {len(analyzer.primary_sweet_compounds)}")
    print(f"• Secondary sweet compounds: {len(analyzer.secondary_sweet_compounds)}")
    print(f"• Fatty/milky compounds: {len(analyzer.fatty_milky_compounds)}")
    print(f"• Total compounds analyzed: {len(analyzer.compound_names)}")

    return analyzer, results


if __name__ == "__main__":
    analyzer, results = main()
