import numpy as np
import networkx as nx
from pathlib import Path

def load_hamiltonian_matrices():
    """Load both symmetry-adapted and full Hamiltonian matrices"""
    files = list(Path('.').glob('h2o_fci_hamiltonian_*.npy'))
    
    sym_file = None
    full_file = None
    
    for file in files:
        if 'symmetry' in file.name:
            sym_file = file
        elif 'full' in file.name:
            full_file = file
    
    sym_matrix = np.load(sym_file)
    full_matrix = np.load(full_file)
    
    print(f"Loaded symmetry-adapted matrix: {sym_matrix.shape}")
    print(f"Loaded full matrix: {full_matrix.shape}")
    
    return sym_matrix, full_matrix

def hamiltonian_to_adjacency(H, threshold=1e-10, weighted=True, use_squared=False):
    """
    Convert Hamiltonian matrix to adjacency matrix
    
    Parameters:
    - H: Hamiltonian matrix
    - threshold: minimum value to consider as edge
    - weighted: if True, use weights; if False, binary (0/1)
    - use_squared: if True, use squared values as weights
    """
    n = H.shape[0]
    A = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i != j:  # No self-loops (zero diagonal)
                value = abs(H[i, j])
                if value > threshold:
                    if weighted:
                        if use_squared:
                            A[i, j] = value**2
                        else:
                            A[i, j] = value
                    else:
                        A[i, j] = 1  # Binary adjacency
    
    return A

def construct_line_graph_adjacency(A):
    """
    Construct line graph adjacency matrix A_edge (m×m)
    Two edges are adjacent in line graph if they share a vertex
    """
    G = nx.from_numpy_array(A)
    line_G = nx.line_graph(G)
    
    # Get adjacency matrix of line graph
    A_edge = nx.adjacency_matrix(line_G).toarray()
    
    return A_edge, line_G

def construct_non_backtracking_matrix(A):
    """
    Construct non-backtracking matrix B (2m×2m)
    B[e1,e2] = 1 if edge e1 ends where e2 starts and e1 ≠ reverse(e2)
    """
    G = nx.from_numpy_array(A)
    edges = list(G.edges())
    m = len(edges)
    
    # Create directed edge list (both directions for each undirected edge)
    directed_edges = []
    for u, v in edges:
        directed_edges.append((u, v))
        directed_edges.append((v, u))
    
    # Construct non-backtracking matrix
    B = np.zeros((2*m, 2*m))
    
    for i, (u1, v1) in enumerate(directed_edges):
        for j, (u2, v2) in enumerate(directed_edges):
            # Edge (u1,v1) connects to edge (u2,v2) if v1 == u2 and (u2,v2) ≠ (v1,u1)
            if v1 == u2 and not (u2 == v1 and v2 == u1):
                B[i, j] = 1
    
    return B, directed_edges

def analyze_matrix_properties(matrix, name):
    """Analyze and print matrix properties"""
    print(f"\n{name} Properties:")
    print(f"  Shape: {matrix.shape}")
    print(f"  Non-zero entries: {np.count_nonzero(matrix)}")
    print(f"  Density: {np.count_nonzero(matrix) / matrix.size:.4f}")
    print(f"  Symmetric: {np.allclose(matrix, matrix.T)}")
    print(f"  Max value: {np.max(matrix):.6f}")
    print(f"  Min non-zero: {np.min(matrix[matrix > 0]):.6f}" if np.any(matrix > 0) else "  Min non-zero: N/A")

def save_matrix(matrix, filename, format='both'):
    """Save matrix in specified format(s)"""
    if format in ['npy', 'both']:
        np.save(f"{filename}.npy", matrix)
    if format in ['csv', 'both']:
        np.savetxt(f"{filename}.csv", matrix, delimiter=',', fmt='%.10e')
    print(f"  Saved as {filename}.npy and {filename}.csv")

def main():
    # Load Hamiltonian matrices
    sym_H, full_H = load_hamiltonian_matrices()
    
    print("\n" + "="*60)
    print("CONSTRUCTING ADJACENCY MATRICES FROM HAMILTONIANS")
    print("="*60)
    
    # Process both matrices
    for H, prefix in [(sym_H, "symmetry"), (full_H, "full")]:
        print(f"\nProcessing {prefix} Hamiltonian ({H.shape[0]}×{H.shape[1]})...")
        
        # 1. Weighted adjacency matrix (absolute values)
        A_weighted = hamiltonian_to_adjacency(H, weighted=True, use_squared=False)
        analyze_matrix_properties(A_weighted, f"{prefix.title()} Weighted Adjacency (A)")
        save_matrix(A_weighted, f"h2o_{prefix}_adjacency_weighted")
        
        # 2. Squared-weight adjacency matrix
        A_squared = hamiltonian_to_adjacency(H, weighted=True, use_squared=True)
        analyze_matrix_properties(A_squared, f"{prefix.title()} Squared-Weight Adjacency")
        save_matrix(A_squared, f"h2o_{prefix}_adjacency_squared")
        
        # 3. Binary adjacency matrix (0/1)
        A_binary = hamiltonian_to_adjacency(H, weighted=False)
        analyze_matrix_properties(A_binary, f"{prefix.title()} Binary Adjacency")
        save_matrix(A_binary, f"h2o_{prefix}_adjacency_binary")
        
        # 4. Line graph adjacency matrix (A_edge)
        try:
            A_edge, line_G = construct_line_graph_adjacency(A_binary)
            analyze_matrix_properties(A_edge, f"{prefix.title()} Line Graph Adjacency (A_edge)")
            save_matrix(A_edge, f"h2o_{prefix}_line_graph_adjacency")
            
            # 5. Non-backtracking matrix (B)
            B, directed_edges = construct_non_backtracking_matrix(A_binary)
            analyze_matrix_properties(B, f"{prefix.title()} Non-Backtracking Matrix (B)")
            save_matrix(B, f"h2o_{prefix}_non_backtracking")
            
            print(f"  Line graph has {line_G.number_of_nodes()} nodes (edges in original)")
            print(f"  Non-backtracking matrix represents {len(directed_edges)} directed edges")
            
        except Exception as e:
            print(f"  Error constructing line graph matrices: {e}")
    
    print("\n" + "="*60)
    print("SUMMARY OF CONSTRUCTED MATRICES")
    print("="*60)
    print("For each Hamiltonian H (n×n), we constructed:")
    print("1. A_weighted (n×n) - adjacency with |H_ij| weights")
    print("2. A_squared (n×n) - adjacency with |H_ij|² weights") 
    print("3. A_binary (n×n) - binary adjacency (0/1)")
    print("4. A_edge (m×m) - line graph adjacency, m = number of edges")
    print("5. B (2m×2m) - non-backtracking matrix")
    print("\nAll matrices saved in both .npy and .csv formats")
    print("Your colleague can use these for graph-theoretic analysis!")

if __name__ == "__main__":
    main()