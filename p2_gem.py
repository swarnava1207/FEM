import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from mesh_uniform import edge2ele, node2edge, node2ele

def stima(tri):
    """
    Computes 6x6 stiffness matrix for P2 elements using 3-point quadrature.
    Exact for P2 elements on straight-sided triangles.
    """
    # Jacobian and Area
    J = np.array([tri[1] - tri[0], tri[2] - tri[0]]).T
    detJ = np.linalg.det(J)
    area = 0.5 * np.abs(detJ)
    invJ = np.linalg.inv(J)
    
    # Gradients of Barycentric coordinates (L1, L2, L3)
    # grad_L2, grad_L3 are rows of invJ
    grad_L2 = invJ[0, :]
    grad_L3 = invJ[1, :]
    grad_L1 = - (grad_L2 + grad_L3)
    grads = [grad_L1, grad_L2, grad_L3]
    G = np.vstack(grads) # 3x2 matrix

    # 3-Point Quadrature Rule (Edge Midpoints)
    # Weights = Area/3. Coordinates (L1, L2, L3):
    q_points = [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]]
    w = area / 3.0
    
    mat = np.zeros((6,6))
    
    for L in q_points:
        # 1. Evaluate Gradient of Basis Functions dphi/dL at this point
        # Basis order: Vertices (0,1,2), Midpoints (3,4,5)
        # phi_v = L(2L-1)  => dphi/dL = 4L-1
        # phi_m = 4LiLj    => dphi/dL = 4Lj (w.r.t Li)
        
        dphi_dL = np.zeros((6, 3))
        
        # Vertices
        dphi_dL[0, 0] = 4*L[0] - 1
        dphi_dL[1, 1] = 4*L[1] - 1
        dphi_dL[2, 2] = 4*L[2] - 1
        
        # Midpoints (Standard convention: 3 is edge 0-1, 4 is edge 1-2, 5 is edge 2-0)
        # Note: You must ensure this matches the assembly order!
        dphi_dL[3, 0] = 4*L[1]; dphi_dL[3, 1] = 4*L[0] # Edge 0-1
        dphi_dL[4, 1] = 4*L[2]; dphi_dL[4, 2] = 4*L[1] # Edge 1-2
        dphi_dL[5, 2] = 4*L[0]; dphi_dL[5, 0] = 4*L[2] # Edge 2-0
        
        # 2. Convert to physical gradients: dphi/dx = dphi/dL @ G
        grad_phi = dphi_dL @ G 
        
        # 3. Accumulate: w * (grad . grad^T)
        mat += w * (grad_phi @ grad_phi.T)
        
    return mat

def load(tri, f):
    """
    Computes 6x1 load vector using 3-point quadrature.
    """
    b_local = np.zeros(6)
    area = 0.5 * np.abs(np.linalg.det(np.array([tri[1]-tri[0], tri[2]-tri[0]]).T))
    w = area / 3.0
    
    # Midpoints of the triangle edges
    midpoints = [
        0.5 * (tri[0] + tri[1]), # Edge 0-1
        0.5 * (tri[1] + tri[2]), # Edge 1-2
        0.5 * (tri[2] + tri[0])  # Edge 2-0
    ]
    
    # Quadrature points are the midpoints
    # At edge midpoints, Vertex basis functions are ZERO.
    # At edge midpoints, Midpoint basis functions are ONE (at their own node) and ZERO (at others).
    
    # Therefore, for Edge 0-1 (Node 3):
    b_local[3] = w * f(*midpoints[0])
    
    # For Edge 1-2 (Node 4):
    b_local[4] = w * f(*midpoints[1])
    
    # For Edge 2-0 (Node 5):
    b_local[5] = w * f(*midpoints[2])
    
    # Vertices (0,1,2) get zero contribution from this quadrature rule
    # because the vertex basis functions vanish at all edge midpoints.
    
    return b_local

def P2(Coord, Elem, Db, Nb, f, u_D, u_N):
    Nd = Coord.shape[0]
    Ne = Elem.shape[0]
    n2ed = node2edge(Coord, Elem, node2ele(Coord, Elem))
    
    # Helper to get edge index from sparse/dense matrix
    def get_edge(n1, n2):
        return n2ed[n1, n2] # Assuming this returns the raw index 1..Ned
    
    ed2el = edge2ele(Coord, Elem, n2ed, node2ele(Coord, Elem))
    Ned = ed2el.shape[0]
    
    Ndof = Nd + Ned
    A = lil_matrix((Ndof, Ndof))
    b = np.zeros(Ndof)
    
    # Assembly
    for e in range(Ne):
        nodes = Elem[e, :] - 1 # Vertices 0, 1, 2
        
        # Find global indices of midpoints
        # Must match order in stima: 0-1, 1-2, 2-0
        m1 = get_edge(nodes[0], nodes[1]) + Nd - 1
        m2 = get_edge(nodes[1], nodes[2]) + Nd - 1
        m3 = get_edge(nodes[2], nodes[0]) + Nd - 1
        
        dofs = np.concatenate([nodes, [m1, m2, m3]])
        
        K_loc = stima(Coord[nodes, :])
        b_loc = load(Coord[nodes, :], f)
        
        # Add to global system
        A[np.ix_(dofs, dofs)] += K_loc
        b[dofs] += b_loc

    # Neumann BCs (FIXED WEIGHTS)
    for k in range(Nb.shape[0]):
        n1, n2 = Nb[k, 0]-1, Nb[k, 1]-1
        edge_len = np.linalg.norm(Coord[n1] - Coord[n2])
        edge_idx = get_edge(n1, n2) + Nd - 1
        
        mid_pt = (Coord[n1] + Coord[n2]) / 2.0
        
        # Simpson's Rule: L/6 for vertices, 4L/6 (2L/3) for midpoint
        b[n1] += (edge_len / 6.0) * u_N(*Coord[n1])
        b[n2] += (edge_len / 6.0) * u_N(*Coord[n2])
        b[edge_idx] += (2.0 * edge_len / 3.0) * u_N(*mid_pt) # <--- FIXED

    # Dirichlet BCs
    # (Your logic for finding fixed nodes is preserved)
    Db_nodes = np.unique(Db) - 1
    Db_edges = []
    for k in range(Db.shape[0]):
        Db_edges.append(get_edge(Db[k,0]-1, Db[k,1]-1) + Nd - 1)
    
    fixed_dofs = np.unique(np.concatenate([Db_nodes, Db_edges]))
    free_dofs = np.setdiff1d(np.arange(Ndof), fixed_dofs)
    
    # Apply Dirichlet values to solution vector
    uh = np.zeros(Ndof)
    for node in Db_nodes:
        uh[node] = u_D(*Coord[node])
    for edge in Db_edges:
        # Reconstruct midpoint coordinate
        idx = edge - Nd + 1 # back to 1-based index for ed2el? Check your indexing
        # Easier: find nodes from ed2el
        n1, n2 = ed2el[edge - Nd, 0]-1, ed2el[edge - Nd, 1]-1
        mid = (Coord[n1] + Coord[n2]) / 2.0
        uh[edge] = u_D(*mid)
        
    b -= A @ uh
    
    uh[free_dofs] = spsolve(A[free_dofs, :][:, free_dofs].tocsr(), b[free_dofs])
    
    return uh