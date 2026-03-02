from square_mesh import visualize_mesh, Coord, Elem, Db, Nb
from P2 import P2
from mesh_uniform import refine_uniform, edge2ele, node2edge, node2ele
import numpy as np
import matplotlib.pyplot as plt

num = 6  # Reduced slightly as P2 is computationally heavier
PI = np.pi

# Source Term
f = lambda x, y: (PI**2 / 2) * np.sin(PI * x / 2) * np.cos(PI * y / 2)

# Dirichlet Condition
u_D = lambda x, y: np.sin(PI * x / 2) * np.cos(PI * y / 2)

# Neumann Condition
def u_N(x, y):
    if np.isclose(y, 1.0): 
        return -(PI / 2) * np.sin(PI * x / 2)
    elif np.isclose(x, 0.0): 
        return -(PI / 2) * np.cos(PI * y / 2)
    return 0.0

# Analytical Solution
u_exact = lambda x, y: np.sin(PI * x / 2) * np.cos(PI * y / 2)

# Analytical Gradient
def grad_u_exact(x, y):
    du_dx = (np.pi/2) * np.cos(np.pi*x/2) * np.cos(np.pi*y/2)
    du_dy = -(np.pi/2) * np.sin(np.pi*x/2) * np.sin(np.pi*y/2)
    return np.array([du_dx, du_dy])

# --- P2 SHAPE FUNCTIONS & QUADRATURE ---

def p2_shape_functions(xi, eta):
    """Returns P2 shape functions [N1, N2, N3, N4, N5, N6] at (xi, eta)"""
    lambda3 = 1 - xi - eta
    # Vertices
    N1 = xi * (2 * xi - 1)
    N2 = eta * (2 * eta - 1)
    N3 = lambda3 * (2 * lambda3 - 1)
    # Mid-edges (Standard P2 ordering: V1, V2, V3, E12, E23, E31)
    # Adjust indices below if your Elem array uses a different ordering!
    N4 = 4 * xi * eta           # Edge 1-2
    N5 = 4 * eta * lambda3      # Edge 2-3
    N6 = 4 * xi * lambda3       # Edge 3-1
    return np.array([N1, N2, N3, N4, N5, N6])

def p2_grad_shape_functions(xi, eta):
    """Returns gradients of P2 shape functions (dN/dxi, dN/deta)"""
    lambda3 = 1 - xi - eta
    # Gradients [dNi_dxi, dNi_deta]
    # N1 = 2xi^2 - xi  -> 4xi-1, 0
    dN1 = [4*xi - 1, 0]
    # N2 = 2eta^2 - eta -> 0, 4eta-1
    dN2 = [0, 4*eta - 1]
    # N3 = 2(1-xi-eta)^2 - (1-xi-eta) -> ...
    dN3 = [1 - 4*lambda3, 1 - 4*lambda3] 
    
    # N4 = 4xi*eta
    dN4 = [4*eta, 4*xi]
    # N5 = 4eta(1-xi-eta) = 4eta - 4xi*eta - 4eta^2
    dN5 = [-4*eta, 4 - 4*xi - 8*eta]
    # N6 = 4xi(1-xi-eta) = 4xi - 4xi^2 - 4xi*eta
    dN6 = [4 - 8*xi - 4*eta, -4*xi]

    return np.array([dN1, dN2, dN3, dN4, dN5, dN6])

def get_quadrature_rule():
    """Returns nodes (xi, eta) and weights for 6-point Gaussian quadrature on triangle.
    Exact for polynomials up to degree 4."""
    # 6-point rule
    a = 0.816847572980459
    b = 0.091576213509771
    c = 0.108103018168070
    d = 0.445948490915965
    
    nodes = np.array([
        [a, b], [b, a], [b, b],
        [c, d], [c, c], [d, c]
    ])
    w1 = 0.109951743655322
    w2 = 0.223381589678011
    weights = np.array([w1, w1, w1, w2, w2, w2])
    return nodes, weights

# --- ERROR COMPUTATION ---

h = []
l2_errors = []
h1_errors = []

for _ in range(num):
    Coord, Elem, Db, Nb = refine_uniform(Coord, Elem, Db, Nb)
    uh = P2(Coord, Elem, Db, Nb, f, u_D, u_N)
    n2ed = node2edge(Coord, Elem, node2ele(Coord, Elem))
    n2el = node2ele(Coord, Elem)
    ed2el = edge2ele(Coord, Elem, n2ed, n2el)
    def compute_p2_errors(Coord, Elem, uh, n2ed):
        l2_sq = 0.0
        h1_sq = 0.0

        q_nodes, q_weights = get_quadrature_rule()

        for e_indices in Elem:
            # Get vertex indices (0-indexed)
            v_nodes = e_indices - 1  # Convert from 1-indexed to 0-indexed

            # Extract edge midpoint nodes: [E(v0,v1), E(v1,v2), E(v2,v0)]
            # Edges are stored after all vertices in the solution vector
            edge_nodes = []
            for i in range(3):
                j = (i + 1) % 3
                edge_num = int(n2ed[v_nodes[i], v_nodes[j]])  # Edge number (1-indexed)
                edge_idx = edge_num - 1  # Convert to 0-indexed
                node_in_uh = edge_idx + Coord.shape[0]  # Position in solution vector
                edge_nodes.append(node_in_uh)

            # Combine vertex and edge nodes: [V0, V1, V2, E01, E12, E20]
            node_indices = np.array(v_nodes.tolist() + edge_nodes, dtype=int)
            local_u = uh[node_indices]
            
            # Vertices for Jacobian calculation (only need first 3)
            verts = Coord[node_indices[:3]] 
            x1, y1 = verts[0]
            x2, y2 = verts[1]
            x3, y3 = verts[2]
            
            # Jacobian (Transformation from ref to physical)
            # x = x1 + (x2-x1)xi + (x3-x1)eta
            J = np.array([
                [x2-x1, x3-x1],
                [y2-y1, y3-y1]
            ])
            detJ = np.abs(np.linalg.det(J))
            invJT = np.linalg.inv(J).T # Transpose of Inverse Jacobian for gradients
            
            # Loop over quadrature points
            for (xi, eta), w in zip(q_nodes, q_weights):
                # 1. Map to physical coordinates
                x_phys = x1 + (x2-x1)*xi + (x3-x1)*eta
                y_phys = y1 + (y2-y1)*xi + (y3-y1)*eta
                
                # 2. Evaluate u_h and grad_u_h
                N = p2_shape_functions(xi, eta)
                u_val = np.dot(N, local_u)
                
                dN_dref = p2_grad_shape_functions(xi, eta) # 6x2 matrix
                # Transform gradients: grad_phys = invJ.T @ grad_ref
                grad_u_h = np.dot(invJT, np.dot(dN_dref.T, local_u)) # 2x1 vector
                
                # 3. Evaluate exact solutions
                u_ex = u_exact(x_phys, y_phys)
                grad_ex = grad_u_exact(x_phys, y_phys)
                
                # 4. Accumulate Errors
                # For integration over physical domain:
                # ∫∫_Ω f dx dy = ∫∫_ref f(x(ξ,η)) |det(J)| dξ dη
                # ≈ sum_i w_i * f(ξ_i) * |det(J)|
                # But our weights sum to 1 (normalized for unit area), so multiply by ref_area=0.5:
                # ≈ sum_i (0.5 * w_i) * f(ξ_i) * |det(J)| = sum_i w_i * f(ξ_i) * (0.5 * |det(J)|)

                ref_area = 0.5  # Area of reference triangle
                quadrature_weight = ref_area * w * detJ  # Full integration weight

                l2_sq += quadrature_weight * (u_val - u_ex)**2
                # h1_sq += quadrature_weight * np.sum((grad_u_h - grad_ex)**2)

        return np.sqrt(l2_sq), np.sqrt(h1_sq + l2_sq)

    l2, h1 = compute_p2_errors(Coord, Elem, uh, n2ed)
    l2_errors.append(l2)
    h1_errors.append(h1)
    
    # Calculate h (max edge length or sqrt area)
    v0 = Coord[Elem[0,0]-1]
    v1 = Coord[Elem[0,1]-1]
    current_h = np.sqrt(np.linalg.det(np.array([[1, v0[0], v0[1]], 
                                                [1, v1[0], v1[1]], 
                                                [1, Coord[Elem[0,2]-1][0], Coord[Elem[0,2]-1][1]]])))
    h.append(current_h)

# --- PLOTTING ---
x = np.array(h)

plt.figure(figsize=(10, 6))
sloppe_l2_calculated = np.log(l2_errors[-1]/l2_errors[0]) / np.log(x[-1]/x[0])
plt.loglog(x, l2_errors, '-o', label=f'L2 Error (P2) with {sloppe_l2_calculated}', linewidth=2)
# plt.loglog(x, h1_errors, '-s', label='H1 Error (P2)', linewidth=2)

# Adjusted Slopes for P2
# L2 should be O(h^3)
plt.loglog(x, x**3 * (l2_errors[0]/(x[0]**3)), '--', color='gray', label='O(h^3)')
# H1 should be O(h^2)
# plt.loglog(x, x**1 * (h1_errors[0]/(x[0])), '--', color='black', label='O(h)')

plt.xlabel('Mesh size h')
plt.ylabel('Error Norms')
plt.title('Convergence Rates for P2 Elements')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()