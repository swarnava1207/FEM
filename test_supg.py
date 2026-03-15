from square_mesh import visualize_mesh, Coord, Elem, Db, Nb
from SUPG import P1
from mesh_uniform import refine_uniform
import numpy as np
import matplotlib.pyplot as plt
import time
num = 6  # Number of refinement iterations

# Constants
PI = np.pi

# Parameters for the PDE: -ε*Δu - b·∇u - c*u = f
ep = 0.1      # diffusion
b = np.array([1.0, 0.5])   # advection
c = 0.1       # reaction

# Exact solution (vanishes on boundary)
u_exact = lambda x, y: np.sin(PI * x) * np.sin(PI * y)

# Dirichlet Condition (zero on entire boundary)
u_D = lambda x, y: 0.0

# Source Term derived from the PDE
# f = -ε*Δu + b·∇u + c*u
# Δu = -2π²*sin(πx)sin(πy)
# ∇u = (π*cos(πx)sin(πy), π*sin(πx)cos(πy))
def f(x, y):
    u = np.sin(PI * x) * np.sin(PI * y)
    grad_ux = PI * np.cos(PI * x) * np.sin(PI * y)
    grad_uy = PI * np.sin(PI * x) * np.cos(PI * y)
    laplace_u = -2 * (PI**2) * np.sin(PI * x) * np.sin(PI * y)
    
    return -ep * laplace_u + b[0] * grad_ux + b[1] * grad_uy + c * u

h = []
l2_errors = []
h1_errors = []
for _ in range(num):
    start = time.time()
    print(f"Refinement iteration: {_+1}")
    Coord, Elem, Db, Nb = refine_uniform(Coord, Elem, Db, Nb)
    Db = np.vstack([Db, Nb])  # Treat Neumann edges as Dirichlet for zero BC
    uh = P1(Coord, Elem, Db, f, u_D, b, c, ep)
    # print("Numerical Solution at Nodes:")
    # print(uh)
    # visualize_mesh(Coord, Elem, Db, Nb)
    import numpy as np

    def compute_errors(Coord, Elem, uh, u_exact, grad_u_exact):
        l2_error_sq = 0
        h1_semi_error_sq = 0
        
        for e in Elem:
            # Get coordinates of the 3 nodes (adjusting for 0-indexing)
            nodes = Elem[e-1] if isinstance(e, int) else e - 1
            vertices = Coord[nodes]
            
            # Calculate Area
            # Matrix: [[1, x1, y1], [1, x2, y2], [1, x3, y3]]
            area = 0.5 * abs(np.linalg.det(np.hstack([np.ones((3, 1)), vertices])))
            
            # 1. L2 Norm Calculation (Midpoint of Triangle)
            midpoint = np.mean(vertices, axis=0)
            u_h_mid = np.mean(uh[nodes]) # Linear interp at midpoint is just the average
            # 1. Higher-Order L2 Norm Calculation (3-point edge-midpoint rule)
            m1 = 0.5 * (vertices[0] + vertices[1])
            m2 = 0.5 * (vertices[1] + vertices[2])
            m3 = 0.5 * (vertices[2] + vertices[0])

            # Linear interpolation at edge midpoints is just the average of the two vertices
            uh_m1 = 0.5 * (uh[nodes[0]] + uh[nodes[1]])
            uh_m2 = 0.5 * (uh[nodes[1]] + uh[nodes[2]])
            uh_m3 = 0.5 * (uh[nodes[2]] + uh[nodes[0]])

            # Integrate using the 3 points
            l2_error_sq += (area / 3.0) * ( (uh_m1 - u_exact(*m1))**2 + 
                                            (uh_m2 - u_exact(*m2))**2 + 
                                            (uh_m3 - u_exact(*m3))**2 )
            
            # 2. H1 Semi-Norm Calculation (Gradients)
            # Gradient of P2 is constant: B * u_local
            # Shape function gradients matrix (B)
            M = np.hstack([np.ones((3, 1)), vertices])
            coeffs = np.linalg.solve(M, uh[nodes]) # [intercept, grad_x, grad_y]
            grad_uh = coeffs[1:]
            
            grad_ex = grad_u_exact(*midpoint)
            h1_semi_error_sq += area * np.sum((grad_uh - grad_ex)**2)

        l2_error = np.sqrt(l2_error_sq)
        h1_error = np.sqrt(l2_error_sq + h1_semi_error_sq)
        
        return l2_error, h1_error

    # Helper for the analytical gradient of sin(pi*x/2)cos(pi*y/2)
    def grad_u_exact(x, y):
        grad_ux = PI * np.cos(PI * x) * np.sin(PI * y)
        grad_uy = PI * np.sin(PI * x) * np.cos(PI * y)
        return np.array([grad_ux, grad_uy])

    l2_error, h1_error = compute_errors(Coord, Elem, uh, u_exact, grad_u_exact)
    l2_errors.append(l2_error)
    h1_errors.append(h1_error)
    h.append(np.sqrt(np.linalg.det(np.array([[1,Coord[Elem[0,0]-1,0],Coord[Elem[0,0]-1,1]],[1,Coord[Elem[0,1]-1,0],Coord[Elem[0,1]-1,1]],[1,Coord[Elem[0,2]-1,0],Coord[Elem[0,2]-1,1]]]))))
    print(f"Mesh size h: {h[-1]:.4f}, L2 Error: {l2_error:.4e}, H1 Error: {h1_error:.4e}, Time: {time.time() - start:.2f} seconds")
x = np.array(h)
# loglog plot
plt.figure()
plt.loglog(x, l2_errors, marker='o', label='L2 Error')
plt.loglog(x, h1_errors, marker='s', label='H1 Error')
plt.loglog(x, x**2 * (l2_errors[1]/(x[1]**2)), linestyle='--', color='gray', label='O(h^2)')
plt.loglog(x, x * (h1_errors[0]/(x[0])), linestyle='--', color='black', label='O(h)')
plt.xlabel('Mesh size h')
plt.ylabel('Error Norms')
plt.title('Error Norms vs Mesh Size')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()

import plotly.graph_objects as go

print("Generating interactive 3D plot...")

# Extract coordinates and 0-indexed elements
x = Coord[:, 0]
y = Coord[:, 1]
triangles = Elem - 1

# Create the 3D mesh figure
fig = go.Figure(data=[go.Mesh3d(
    x=x, y=y, z=uh,
    i=triangles[:, 0], j=triangles[:, 1], k=triangles[:, 2],
    colorscale='Viridis',
    intensity=uh,  # Color by the solution value
    showscale=True
)])

fig.update_layout(
    title=f'Interactive SUPG Solution (h = {h[-1]:.4f})',
    scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='u_h'),
    width=900, height=700
)

# Save as a standalone HTML file
html_filename = 'supg_solution_interactive.html'
fig.write_html(html_filename)
print(f"Successfully saved interactive plot to '{html_filename}'.")