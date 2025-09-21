import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
from pyvis.network import Network
import plotly.graph_objects as go
from PIL import Image
import os
from io import StringIO

# Set page config
st.set_page_config(page_title="Researcher Influence Index (RII) Dashboard", layout="wide")

# Load data
@st.cache_data
def load_data():
    # Read all CSV files
    authors_df = pd.read_csv('data/authors_hepth_1991_2003.csv')
    pub_output = pd.read_csv('data/publication_output.csv')
    temp_productivity = pd.read_csv('data/temporal_productivity.csv')
    topical_diversity = pd.read_csv('data/topical_diversity_with_clustering.csv')
    collab_influence = pd.read_csv('data/collaboration_influence.csv')
    collab_diversity = pd.read_csv('data/collaborative_diversity.csv')
    community_scores = pd.read_csv('data/author_community_scores.csv')
    rii_scores = pd.read_csv('data/researcher_influence_index.csv')
    coauthorship_edges = pd.read_csv('data/filtered_coauthorship_edges.csv')

    # Convert Author Id to integer
    authors_df['Author Id'] = authors_df['Author Id'].astype(int)
    pub_output['Author Id'] = pub_output['Author Id'].astype(int)
    temp_productivity['Author Id'] = temp_productivity['Author Id'].astype(int)
    topical_diversity['Author Id'] = topical_diversity['Author Id'].astype(int)
    collab_influence['Author Id'] = collab_influence['Author Id'].astype(int)
    collab_diversity['Author Id'] = collab_diversity['Author Id'].astype(int)
    community_scores['Author Id'] = community_scores['Author Id'].astype(int)
    rii_scores['Author Id'] = rii_scores['Author Id'].astype(int)
    coauthorship_edges['Author1'] = coauthorship_edges['Author1'].astype(int)
    coauthorship_edges['Author2'] = coauthorship_edges['Author2'].astype(int)

    # Merge data
    dfs = [
        authors_df[['Author Id', 'Authors']].drop_duplicates(),
        pub_output,
        temp_productivity,
        topical_diversity,
        collab_influence,
        collab_diversity,
        community_scores[['Author Id', 'Community Id', 'Community Size', 'Community Size Score', 
                         'Within-Community Degree Score', 'Community Bridging Score', 'Total Collaboration Score']],
        rii_scores
    ]
    merged_df = dfs[0]
    for df in dfs[1:]:
        merged_df = merged_df.merge(df, on='Author Id', how='outer')

    # Fill NaN values
    numerical_cols = merged_df.select_dtypes(include=[np.number]).columns
    merged_df[numerical_cols] = merged_df[numerical_cols].fillna(0)
    merged_df['Authors'] = merged_df['Authors'].fillna('Unknown')

    return merged_df, coauthorship_edges, numerical_cols

merged_df, coauthorship_edges, numerical_cols = load_data()

# Sidebar for navigation
st.sidebar.title("RII Dashboard")
page = st.sidebar.radio("Navigate", ["Overview", "Author Search", "Visualizations", "Compare Authors", "Community Analysis"])

# Define component scores for radar charts
component_scores = [
    'Publication Productivity Score', 'Temporal Productivity Score', 'Topical Diversity Score',
    'Collaboration Influence Score', 'Collaborative Diversity Score', 'Community Collaboration Score'
]

# Function to create radar chart
def create_radar_chart(author_ids, df):
    categories = [c.replace(' Score', '') for c in component_scores]
    fig = go.Figure()
    for author_id in author_ids:
        author_data = df[df['Author Id'] == author_id][component_scores].values.flatten()
        author_name = df[df['Author Id'] == author_id]['Authors'].iloc[0]
        fig.add_trace(go.Scatterpolar(
            r=author_data,
            theta=categories,
            fill='toself',
            name=f'{author_name} (ID: {author_id})'
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        title='Component Scores Comparison'
    )
    return fig

# Function to create interactive network
def create_interactive_network(author_id=None, community_authors=None):
    G = nx.Graph()
    for _, row in coauthorship_edges.iterrows():
        if community_authors:
            if row['Author1'] in community_authors and row['Author2'] in community_authors:
                G.add_edge(row['Author1'], row['Author2'])
        else:
            G.add_edge(row['Author1'], row['Author2'])

    if author_id:
        # Create subgraph for the author and their neighbors
        neighbors = list(G.neighbors(author_id))
        nodes_to_keep = [author_id] + neighbors
        G = G.subgraph(nodes_to_keep)

    net = Network(height="500px", width="100%", notebook=True, directed=False)
    for node in G.nodes():
        node_str = str(node)  # Ensure node ID is string
        author_data = merged_df[merged_df['Author Id'] == node]
        name = author_data['Authors'].iloc[0] if not author_data.empty else node_str
        rii = author_data['RII Score'].iloc[0] if not author_data.empty else 0
        community = int(author_data['Community Id'].iloc[0]) if not author_data.empty else -1
        size = 10 + rii * 20
        net.add_node(node_str, label=f"{name} (RII: {rii:.2f})", size=size, color=f"hsl({community * 60 % 360}, 70%, 50%)")
    for u, v in G.edges():
        net.add_edge(str(u), str(v))

    net.show("network.html")
    return "network.html"

# Overview Page
if page == "Overview":
    st.title("Researcher Influence Index (RII) Overview")
    
    # Summary statistics
    st.subheader("Summary Statistics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Authors", len(merged_df))
    col2.metric("Average RII Score", f"{merged_df['RII Score'].mean():.3f}")
    col3.metric("Top Author", 
                f"{merged_df.loc[merged_df['RII Score'].idxmax(), 'Authors']} (ID: {merged_df.loc[merged_df['RII Score'].idxmax(), 'Author Id']})")

    # Display all authors
    st.subheader("All Authors")
    display_cols = ['Author Id', 'Authors', 'RII Score'] + component_scores + \
                   ['Number of Publications', 'Katz Centrality', 'Number of Topic Clusters']
    display_df = merged_df[display_cols]
    format_dict = {col: "{:.3f}" for col in display_df.columns if col in numerical_cols}
    st.dataframe(display_df.style.format(format_dict))

    # Top 10 authors
    st.subheader("Top 10 Authors by RII Score")
    top_10 = merged_df.nlargest(10, 'RII Score')[['Author Id', 'Authors', 'RII Score']]
    st.table(top_10)

    # Visualizations
    st.subheader("Key Visualizations")
    vis_files = ['rii_score_histogram.png', 'component_scores_violin.png', 'correlation_heatmap.png']
    for vis_file in vis_files:
        if os.path.exists(f'visualizations/{vis_file}'):
            st.image(f'visualizations/{vis_file}', caption=vis_file.replace('.png', '').replace('_', ' ').title())
        else:
            st.warning(f"Visualization {vis_file} not found.")

# Author Search Page
elif page == "Author Search":
    st.title("Author Search")
    
    # Search by ID or name
    search_option = st.radio("Search by", ["Author ID", "Author Name"])
    if search_option == "Author ID":
        author_id = st.text_input("Enter Author ID")
        try:
            # Convert author_id to integer
            author_id = int(author_id)
            author_data = merged_df[merged_df['Author Id'] == author_id]
        except ValueError:
            author_data = pd.DataFrame()  # Empty DataFrame if invalid ID
    else:
        author_name = st.selectbox("Select Author Name", merged_df['Authors'].unique())
        author_data = merged_df[merged_df['Authors'] == author_name]

    if not author_data.empty:
        st.subheader(f"Details for {author_data['Authors'].iloc[0]} (ID: {author_data['Author Id'].iloc[0]})")
        
        # Display RII and component scores
        st.write("**RII and Component Scores**")
        rii_cols = ['RII Score'] + component_scores
        st.table(author_data[rii_cols].style.format("{:.3f}", subset=[col for col in rii_cols if col in numerical_cols]))
        
        # Display key metrics
        st.write("**Key Metrics**")
        metric_cols = [
            'Number of Publications', 'Normalized Publication Count', 'Recency Score', 
            'Number of Topic Clusters', 'Topic Entropy', 'Katz Centrality', 
            'Closeness Centrality', 'Collaboration Frequency', 'Unique Co-authors', 
            'Clustering Coefficient', 'Community Id', 'Community Size', 
            'Total Collaboration Score'
        ]
        # Filter metric_cols to include only those present in merged_df
        metric_cols = [col for col in metric_cols if col in merged_df.columns]
        st.table(author_data[metric_cols].style.format("{:.3f}", subset=[col for col in metric_cols if col in numerical_cols]))

        # Radar chart
        st.write("**Component Scores Radar Chart**")
        st.plotly_chart(create_radar_chart([author_data['Author Id'].iloc[0]], merged_df))

        # Interactive network
        st.write("**Co-authorship Network (Author and Neighbors)**")
        net_file = create_interactive_network(author_data['Author Id'].iloc[0])
        with open(net_file, 'r', encoding='utf-8') as f:
            st.components.v1.html(f.read(), height=500)
    else:
        st.warning("Author not found. Please check the ID or name.")

# Visualizations Page
elif page == "Visualizations":
    st.title("Visualizations")
    
    vis_files = [
        ('rii_score_histogram.png', 'Distribution of RII Scores'),
        ('component_scores_violin.png', 'Distribution of Component Scores'),
        ('correlation_heatmap.png', 'Correlation Matrix of Metrics'),
        ('scatter_matrix.png', 'Scatter Plot Matrix of Key Metrics'),
        ('coauthorship_network_rii.png', 'Full Co-authorship Network'),
        ('coauthorship_network_top100.png', 'Co-authorship Network (Top 100 Authors by RII Score)'),
        ('stacked_bar_components.png', 'Component Contributions for Top Authors'),
        ('community_boxplots_selected.png', 'Metrics by Selected Communities')
    ]
    
    for file, title in vis_files:
        if os.path.exists(f'visualizations/{file}'):
            st.subheader(title)
            st.image(f'visualizations/{file}', caption=title)
        else:
            st.warning(f"{file} not found.")

    # Radar chart HTML
    if os.path.exists('visualizations/radar_chart_top5.html'):
        st.subheader("Radar Chart for Top 5 Authors")
        with open('visualizations/radar_chart_top5.html', 'r', encoding='utf-8') as f:
            st.components.v1.html(f.read(), height=600)

# Compare Authors Page
elif page == "Compare Authors":
    st.title("Compare Authors")
    
    selected_authors = st.multiselect("Select Authors to Compare", merged_df['Authors'].unique())
    selected_ids = merged_df[merged_df['Authors'].isin(selected_authors)]['Author Id'].tolist()
    
    if selected_ids:
        st.subheader("Comparison")
        comparison_cols = ['Author Id', 'Authors', 'RII Score'] + component_scores
        comparison_data = merged_df[merged_df['Author Id'].isin(selected_ids)][comparison_cols]
        st.table(comparison_data.style.format("{:.3f}", subset=[col for col in comparison_cols if col in numerical_cols]))
        
        # Radar chart
        st.write("**Component Scores Comparison**")
        st.plotly_chart(create_radar_chart(selected_ids, merged_df))
    else:
        st.info("Select at least one author to compare.")

# Community Analysis Page
elif page == "Community Analysis":
    st.title("Community Analysis")
    
    # Community selection
    community_ids = merged_df['Community Id'].unique()
    selected_community = st.selectbox("Select Community ID", community_ids)
    
    community_data = merged_df[merged_df['Community Id'] == selected_community]
    st.subheader(f"Community {selected_community} Statistics")
    st.write(f"Number of Authors: {len(community_data)}")
    st.write(f"Average RII Score: {community_data['RII Score'].mean():.3f}")
    
    # Top authors in community
    st.write("**Top 5 Authors in Community**")
    top_in_community = community_data.nlargest(5, 'RII Score')[['Author Id', 'Authors', 'RII Score']]
    st.table(top_in_community)
    
    # Community network
    st.write("**Community Co-authorship Network**")
    community_authors = community_data['Author Id'].tolist()
    net_file = create_interactive_network(community_authors=community_authors)
    with open(net_file, 'r', encoding='utf-8') as f:
        st.components.v1.html(f.read(), height=500)

# Export Data
st.sidebar.subheader("Export Data")
if st.sidebar.button("Download All Author Data"):
    csv = merged_df.to_csv(index=False)
    st.sidebar.download_button(
        label="Download CSV",
        data=csv,
        file_name="rii_all_authors.csv",
        mime="text/csv"
    )