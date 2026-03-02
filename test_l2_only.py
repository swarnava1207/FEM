"""
Simplified L2 error test - check only the integration formula
"""
import numpy as np
from square_mesh import visualize_mesh, Coord, Elem, Db, Nb
from P2 import P2
from mesh_uniform import refine_uniform, node2edge, node2ele, edge2ele

PI = np.pi

# Problem setup
f = lambda x, y: (PI**2 / 2) * np.sin(PI * x / 2) * np.cos(PI * y / 2)
u_D = lambda x, y: np.sin(PI * x / 2) * np.cos(PI * y / 2)
u_exact = lambda x, y: np.sin(PI * x / 2) * np.cos(PI * y / 2)

def u_N(x, y):
    if np.isclose(y, 1.0):
        return -(PI / 2) * np.sin(PI * x / 2)
    elif np.isclose(x, 0.0):
        return -(PI / 2) * np.cos(PI * y / 2)
    return 0.0

# P2 Shape functions
def p2_shape_functions(xi, eta):
    lambda3 = 1 - xi - eta
    N1 = xi * (2 * xi - 1)
    N2 = eta * (2 * eta - 1)
    N3 = lambda3 * (2 * lambda3 - 1)
    N4 = 4 * xi * eta
    N5 = 4 * eta * lambda3
    N6 = 4 * xi * lambda3
    return np.array([N1, N2, N3, N4, N5, N6])

# Quadrature rule
def get_quadrature_rule():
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

# Simple L2 error computation
def compute_l2_error_simple(Coord, Elem, uh, n2ed):
    """Simplified L2 error - just check if the formula makes sense"""
    l2_sq = 0.0
    q_nodes, q_weights = get_quadrature_rule()

    num_elements = 0
    for e_indices in Elem:
        num_elements += 1
        v_nodes = e_indices - 1  # 0-indexed vertices

        # Get edge nodes correctly
        edge_nodes = []
        for i in range(3):
            j = (i + 1) % 3
            edge_num = int(n2ed[v_nodes[i], v_nodes[j]])
            edge_idx = edge_num - 1
            node_in_uh = edge_idx + Coord.shape[0]
            edge_nodes.append(node_in_uh)

        # Solution values at nodes
        node_indices = np.array(v_nodes.tolist() + edge_nodes, dtype=int)
        local_u = uh[node_indices]

        # Vertices
        verts = Coord[v_nodes]
        x1, y1 = verts[0]
        x2, y2 = verts[1]
        x3, y3 = verts[2]

        # Jacobian
        J = np.array([[x2-x1, x3-x1], [y2-y1, y3-y1]])
        detJ = np.abs(np.linalg.det(J))

        # Integrate over element
        for (xi, eta), w in zip(q_nodes, q_weights):
            # Physical coordinates
            x_phys = x1 + (x2-x1)*xi + (x3-x1)*eta
            y_phys = y1 + (y2-y1)*xi + (y3-y1)*eta

            # Solution value
            N = p2_shape_functions(xi, eta)
            u_val = np.dot(N, local_u)

            # Exact solution
            u_ex = u_exact(x_phys, y_phys)

            # Integrate with proper weight
            ref_area = 0.5
            quadrature_weight = ref_area * w * detJ
            l2_sq += quadrature_weight * (u_val - u_ex)**2

    print(f"Number of elements processed: {num_elements}")
    print(f"L2 error squared: {l2_sq}")
    print(f"L2 error: {np.sqrt(l2_sq)}")
    return np.sqrt(l2_sq)


# Test on first two mesh refinements
print("="*60)
print("Testing L2 error computation")
print("="*60)
l2_errors = []
x = []
for ref in range(6):
    print(f"\n--- Refinement {ref} ---")
    if ref > 0:
        Coord, Elem, Db, Nb = refine_uniform(Coord, Elem, Db, Nb)

    print(f"Mesh size: {Coord.shape[0]} vertices, {Elem.shape[0]} elements")

    # Solve
    uh = P2(Coord, Elem, Db, Nb, f, u_D, u_N)

    # Compute mesh info
    n2ed = node2edge(Coord, Elem, node2ele(Coord, Elem))
    v0 = Coord[Elem[0,0] - 1]
    v1 = Coord[Elem[0,1] - 1]
    v2 = Coord[Elem[0,2] - 1]
    h = np.sqrt(np.abs(np.linalg.det(np.array([[1, v0[0], v0[1]],
                                        [1, v1[0], v1[1]],
                                        [1, v2[0], v2[1]]]))))
    x.append(h)
    # Compute L2 error
    l2_err = compute_l2_error_simple(Coord, Elem, uh, n2ed)
    print(f"L2 error = {l2_err:.10f}")
    l2_errors.append(l2_err)


import matplotlib.pyplot as plt

x = np.array(x)
l2_errors = np.array(l2_errors)
l2_sq = [i**2 for i in l2_errors]
l2_sq = np.array(l2_sq)
plt.figure(figsize=(10, 6))
sloppe_l2_calculated = np.log(l2_errors[-1]/l2_errors[0]) / np.log(x[-1]/x[0])
plt.loglog(x, l2_errors, '-o', label=f'L2 Error (P2) with {sloppe_l2_calculated}', linewidth=2)
plt.loglog(x, x**3 * (l2_sq[0]/(x[0]**3)), '--', color='gray', label='O(h^3)')
plt.loglog(x, l2_sq, color='gray', label='O(h^3)')

plt.xlabel('Mesh size h')
plt.ylabel('Error Norms')
plt.title('Convergence Rates for P2 Elements')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()

