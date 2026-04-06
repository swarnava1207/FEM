from square_mesh import visualize_mesh, Coord, Elem, Db, Nb
from P1 import P1
from mesh_uniform import refine_uniform
from mesh_adapt import adapt
import numpy as np
import matplotlib.pyplot as plt
num = 11  # Number of refinement iterations
# Constants
PI = np.pi

# Source Term
f = lambda x, y: (PI**2 / 2) * np.sin(PI * x / 2) * np.cos(PI * y / 2)

# Dirichlet Condition (Bottom and Right)
u_D = lambda x, y: np.sin(PI * x / 2) * np.cos(PI * y / 2)

# Neumann Condition (Top and Left)
def u_N(x, y):
    if np.isclose(y, 1.0): # Top edge
        return -(PI / 2) * np.sin(PI * x / 2)
    elif np.isclose(x, 0.0): # Left edge
        return -(PI / 2) * np.cos(PI * y / 2)
    return 0.0

# Analytical Solution for comparison
u_exact = lambda x, y: np.sin(PI * x / 2) * np.cos(PI * y / 2)
h = []
l2_errors = []
h1_errors = []
visualize_mesh(Coord,Elem,Db,Nb)

for _ in range(num):
    
    Coord, Elem, Db, Nb = adapt(Coord,Elem,Db,Nb,1,0.5, f, u_D, u_N)
    visualize_mesh(Coord,Elem,Db,Nb)

    uh = P1(Coord, Elem, Db, Nb, f, u_D, u_N)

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
            l2_error_sq += area * (u_h_mid - u_exact(*midpoint))**2
            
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
        du_dx = (np.pi/2) * np.cos(np.pi*x/2) * np.cos(np.pi*y/2)
        du_dy = -(np.pi/2) * np.sin(np.pi*x/2) * np.sin(np.pi*y/2)
        return np.array([du_dx, du_dy])

    l2_error, h1_error = compute_errors(Coord, Elem, uh, u_exact, grad_u_exact)
    l2_errors.append(l2_error)
    h1_errors.append(h1_error)
    h.append(np.sqrt(np.linalg.det(np.array([[1,Coord[Elem[0,0]-1,0],Coord[Elem[0,0]-1,1]],[1,Coord[Elem[0,1]-1,0],Coord[Elem[0,1]-1,1]],[1,Coord[Elem[0,2]-1,0],Coord[Elem[0,2]-1,1]]]))))

x = np.array(h)
# loglog plot
plt.figure()
plt.loglog(x, l2_errors, marker='o', label='L2 Error')
plt.loglog(x, h1_errors, marker='s', label='H1 Error')
plt.loglog(x, x**2 * (l2_errors[0]/(x[0]**2)), linestyle='--', color='gray', label='O(h^2)')
plt.loglog(x, x * (h1_errors[0]/(x[0])), linestyle='--', color='black', label='O(h)')
plt.xlabel('Mesh size h')
plt.ylabel('Error Norms')
plt.title('Error Norms vs Mesh Size')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()
visualize_mesh(Coord, Elem, Db,Nb)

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
    colorscale='Plasma',
    intensity=uh,  # Color by the solution value
    showscale=True
)])

fig.update_layout(
    title=f'Interactive P1-adaptive Solution (h = {h[-1]:.4f})',
    scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='u_h'),
    width=900, height=700
)

# Save as a standalone HTML file
html_filename = 'P1-adaptive_solution_interactive.html'
fig.write_html(html_filename)
print(f"Successfully saved interactive plot to '{html_filename}'.")