import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import matplotlib.style as mplstyle
mplstyle.use('fast')
import matplotlib as mpl
mpl.rcParams['path.simplify'] = True
mpl.rcParams['path.simplify_threshold'] = 1.0  # Increase for more speed
from mesh_uniform import refine_uniform
# Define the coordinates, elements, edges, and boundaries
Coord = np.array([
    [0,   0],
    [1,   0],
    [0,   1],
    [1,   1],
    [1/2, 1/2]
], dtype=float)*2 - 1

Elem = np.array([
    [5, 1, 2],
    [5, 3, 1],
    [5, 4, 3],
    [5, 2, 4]
], dtype=int)  # Adjust for zero-indexing

Db = np.array([
    [1, 2],
    [2, 4]
], dtype=int)  # Adjust for zero-indexing

Nb = np.array([
    [4, 3],
    [3, 1]
], dtype=int)  # Adjust for zero-indexing

# num = 4  # Number of refinement iterations
# for _ in range(num):
#     Coord, Elem, Db, Nb = refine_uniform(Coord, Elem, Db, Nb)

def visualize_mesh(Coord, Elem, Db, Nb):
    Elem = Elem - 1  # Adjust for zero-indexing
    Db = Db - 1    # Adjust for zero-indexing
    Nb = Nb - 1    # Adjust for zero-indexing

    # Create a plot
    plt.figure(figsize=(8, 8))

    # Plot the triangles
    triang = tri.Triangulation(Coord[:, 0], Coord[:, 1], Elem)
    plt.triplot(triang, color='blue', linewidth=1)

    # Plot the points
    plt.scatter(Coord[:, 0], Coord[:, 1], color='red', zorder=5)

    # Annotate points
    for i, (x, y) in enumerate(Coord):
        plt.text(x, y, f'{i+1}', fontsize=10, ha='right', color = 'black')

    # Highlight edges
    for edge in Db:
        plt.plot(Coord[edge, 0], Coord[edge, 1], color='green', linewidth=2, zorder=6)

    for edge in Nb:
        plt.plot(Coord[edge, 0], Coord[edge, 1], color='orange', linewidth=2, zorder=6)

    # Set limits and labels
    plt.xlim(-1.5, 1.5)
    plt.ylim(-1.5, 1.5)
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    plt.title('Visualization of Points, Edges, and Triangles')
    plt.grid()
    plt.gca().set_aspect('equal', adjustable='box')
    plt.show()
# visualize_mesh(Coord, Elem, Db, Nb)