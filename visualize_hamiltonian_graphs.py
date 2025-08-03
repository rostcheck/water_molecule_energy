import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path

def load_hamiltonian_matrices():
    """Load both symmetry-adapted and full Hamiltonian matrices"""
    # Find the matrix files
    files = list(Path('.').glob('h2o_fci_hamiltonian_*.npy'))
    
    sym_file = None
    full_file = None
    
    for file in files:
        if 'symmetry' in file.name:
            sym_file = file
        elif 'full' in file.name:
            full_file = file
    
    if sym_file is None or full_file is None:
        raise FileNotFoundError("Could not find both symmetry and full Hamiltonian matrices")
    
    sym_matrix = np.load(sym_file)
    full_matrix = np.load(full_file)
    
    print(f"Loaded symmetry-adapted matrix: {sym_matrix.shape} from {sym_file}")
    print(f"Loaded full matrix: {full_matrix.shape} from {full_file}")
    
    return sym_matrix, full_matrix

def create_graph_from_matrix(matrix, threshold=1e-10):
    """Create NetworkX graph from Hamiltonian matrix"""
    n = matrix.shape[0]
    G = nx.Graph()
    
    # Add nodes (wave functions)
    G.add_nodes_from(range(n))
    
    # Add edges for non-zero off-diagonal elements
    edges_added = 0
    for i in range(n):
        for j in range(i+1, n):  # Only upper triangle to avoid duplicates
            if abs(matrix[i, j]) > threshold:
                G.add_edge(i, j, weight=abs(matrix[i, j]))
                edges_added += 1
    
    print(f"Graph created: {n} nodes, {edges_added} edges")
    return G

def visualize_graph(G, title, filename):
    """Visualize the graph"""
    plt.figure(figsize=(12, 10))
    
    # Use spring layout for better visualization
    pos = nx.spring_layout(G, k=1, iterations=50)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                          node_size=20, alpha=0.7)
    
    # Draw edges with thickness based on coupling strength
    edges = G.edges()
    weights = [G[u][v]['weight'] for u, v in edges]
    
    if weights:
        # Normalize weights for visualization
        max_weight = max(weights)
        normalized_weights = [w/max_weight * 2 for w in weights]
        
        nx.draw_networkx_edges(G, pos, width=normalized_weights, 
                              alpha=0.5, edge_color='gray')
    
    plt.title(f"{title}\nNodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Graph saved as {filename}")

def analyze_graph_properties(G, name):
    """Analyze and print graph properties"""
    print(f"\n{name} Graph Properties:")
    print(f"  Nodes (wave functions): {G.number_of_nodes()}")
    print(f"  Edges (couplings): {G.number_of_edges()}")
    print(f"  Density: {nx.density(G):.4f}")
    print(f"  Average degree: {sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}")
    
    if G.number_of_edges() > 0:
        print(f"  Connected components: {nx.number_connected_components(G)}")
        if nx.is_connected(G):
            print(f"  Average path length: {nx.average_shortest_path_length(G):.2f}")
            print(f"  Diameter: {nx.diameter(G)}")

def main():
    # Load matrices
    sym_matrix, full_matrix = load_hamiltonian_matrices()
    
    # Create graphs
    print("\nCreating graphs...")
    sym_graph = create_graph_from_matrix(sym_matrix)
    full_graph = create_graph_from_matrix(full_matrix)
    
    # Analyze properties
    analyze_graph_properties(sym_graph, "Symmetry-Adapted")
    analyze_graph_properties(full_graph, "Full FCI")
    
    # Visualize graphs
    print("\nGenerating visualizations...")
    visualize_graph(sym_graph, 
                   f"H2O Symmetry-Adapted Hamiltonian Graph ({sym_matrix.shape[0]}×{sym_matrix.shape[1]})",
                   "h2o_symmetry_graph.png")
    
    visualize_graph(full_graph,
                   f"H2O Full FCI Hamiltonian Graph ({full_matrix.shape[0]}×{full_matrix.shape[1]})",
                   "h2o_full_graph.png")
    
    print("\nGraph analysis complete!")

if __name__ == "__main__":
    main()