import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------------------------
# 1. Neural Network Architecture (Section 2.1 & Alg 1)
# -----------------------------------------------------------
class DeepRitzNet(nn.Module):
    def __init__(self, layers=[2, 50, 50, 50, 50, 1]):
        super().__init__()
        self.linears = nn.ModuleList([nn.Linear(layers[i], layers[i+1]) for i in range(len(layers)-1)])
        self.activation = nn.Tanh() # Using hyperbolic tangent as noted in the text

    def forward(self, x):
        for i in range(len(self.linears)-1):
            x = self.activation(self.linears[i](x))
        x = self.linears[-1](x)
        return x

# -----------------------------------------------------------
# 2. Exact Solution & Boundary Data (Example 6.2)
# -----------------------------------------------------------
def exact_solution(x_tensor):
    """ Ground truth solution: u = r^(2/3) * sin(2/3 * theta) """
    x = x_tensor[:, 0]
    y = x_tensor[:, 1]
    
    r = torch.sqrt(x**2 + y**2)
    theta = torch.atan2(y, x)
    
    # Map theta to [0, 2pi] to properly cover the L-shape 
    # where the missing quadrant is [0, 1) x (-1, 0]
    theta = torch.where(theta < 0, theta + 2 * torch.pi, theta)
    
    u = (r**(2/3)) * torch.sin((2/3) * theta)
    return u.unsqueeze(1)

# -----------------------------------------------------------
# 3. Domain and Boundary Sampling (Monte Carlo - Section 2.2)
# -----------------------------------------------------------
def sample_domain(n):
    """ Sample X uniformly from L-shaped domain Omega """
    points = []
    while len(points) < n:
        # Sample uniformly from [-1, 1] x [-1, 1]
        pts = np.random.uniform(-1, 1, (n, 2))
        # Mask out the bottom-right quadrant [0, 1) x (-1, 0]
        mask = ~((pts[:, 0] >= 0) & (pts[:, 1] <= 0))
        valid_pts = pts[mask]
        points.append(valid_pts)
    
    points = np.vstack(points)[:n]
    # requires_grad=True is crucial for taking spatial derivatives via autograd
    return torch.tensor(points, dtype=torch.float32, requires_grad=True)

def sample_boundary(m):
    """ Sample Y uniformly from boundary partial-Omega """
    # Total perimeter = 2(Left) + 2(Top) + 1(Right_top) + 1(Inner_horiz) + 1(Inner_vert) + 1(Bottom_left) = 8
    points = []
    for _ in range(m):
        rand = np.random.rand() * 8
        if rand < 2:   # Left boundary (x = -1)
            pts = [-1, np.random.uniform(-1, 1)]
        elif rand < 4: # Top boundary (y = 1)
            pts = [np.random.uniform(-1, 1), 1]
        elif rand < 5: # Right boundary top part (x = 1)
            pts = [1, np.random.uniform(0, 1)]
        elif rand < 6: # Inner horizontal boundary (y = 0)
            pts = [np.random.uniform(0, 1), 0]
        elif rand < 7: # Inner vertical boundary (x = 0)
            pts = [0, np.random.uniform(-1, 0)]
        else:          # Bottom boundary left part (y = -1)
            pts = [np.random.uniform(-1, 0), -1]
        points.append(pts)
        
    return torch.tensor(points, dtype=torch.float32)

# -----------------------------------------------------------
# 4. Training Loop (Algorithm 1)
# -----------------------------------------------------------
def train_drm(epochs):
    # Hyperparameters
    n_colloc_domain = 3000  # n in Eq 3.4
    m_colloc_bdry = 750    # m in Eq 3.4
    lambda_param = 500.0    # Penalty parameter for boundary
    lr = 1e-3
    
    # Domain sizes for empirical loss (Eq 3.4)
    vol_Omega = 3.0    # Area of L-shape: 4 (full square) - 1 (missing quadrant)
    vol_dOmega = 8.0   # Length of the perimeter
    
    model = DeepRitzNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # Add a scheduler to decay the learning rate
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=400, gamma=0.5)
    print("Starting Training...")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        
        # --- 1. Sample collocation points ---
        X = sample_domain(n_colloc_domain)
        Y = sample_boundary(m_colloc_bdry)
        
        # --- 2. Compute Domain Loss (Variational/Energy functional) ---
        u_X = model(X)
        
        # Automatic differentiation to get gradients w.r.t input spatial coordinates (x)
        grad_u = torch.autograd.grad(
            outputs=u_X, 
            inputs=X, 
            grad_outputs=torch.ones_like(u_X), 
            create_graph=True
        )[0]
        
        # |nabla u|^2 = (du/dx)^2 + (du/dy)^2
        grad_u_sq = torch.sum(grad_u**2, dim=1, keepdim=True)
        
        # Integral over Omega approximation (Eq 3.4, first term). Note: f=0 in this example.
        loss_domain = vol_Omega * torch.mean(0.5 * grad_u_sq)
        
        # --- 3. Compute Boundary Loss ---
        u_Y = model(Y)
        g_Y = exact_solution(Y)
        
        # Integral over dOmega approximation (Eq 3.4, second term)
        loss_bdry = (lambda_param * vol_dOmega / 2.0) * torch.mean((u_Y - g_Y)**2)
        
        # Total empirical loss
        loss = loss_domain + loss_bdry
        
        # --- 4. Optimization Step ---
        loss.backward()
        optimizer.step()
        scheduler.step()  # Update learning rate
        if epoch % 20 == 0:
            print(f"Epoch: {epoch} | Loss: {loss.item():.4f} | Loss D: {loss_domain.item():.4f} | Loss B: {loss_bdry.item():.4f}")
            
    return model

# -----------------------------------------------------------
# 5. Execution and Visualization
# -----------------------------------------------------------
def main(epochs):
    trained_model = train_drm(epochs)
    
    # Generate points for plotting
    x_val = np.linspace(-1, 1, 100)
    y_val = np.linspace(-1, 1, 100)
    X_grid, Y_grid = np.meshgrid(x_val, y_val)
    
    pts = np.hstack((X_grid.flatten()[:, None], Y_grid.flatten()[:, None]))
    mask = ~((pts[:, 0] >= 0) & (pts[:, 1] <= 0))
    pts_tensor = torch.tensor(pts, dtype=torch.float32)
    
    # Predict and calculate exact solution
    with torch.no_grad():
        u_pred = trained_model(pts_tensor).numpy().flatten()
        u_exact = exact_solution(pts_tensor).numpy().flatten()
    
    # Apply mask for plotting L-shape
    u_pred[~mask] = np.nan
    u_exact[~mask] = np.nan
    
    # Plotting
    # fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    # ax1 = axes[0].contourf(X_grid, Y_grid, u_pred.reshape(100, 100), levels=50, cmap='viridis')
    # axes[0].set_title('DRM Prediction')
    # fig.colorbar(ax1, ax=axes[0])
    
    # ax2 = axes[1].contourf(X_grid, Y_grid, u_exact.reshape(100, 100), levels=50, cmap='viridis')
    # axes[1].set_title('Exact Solution')
    # fig.colorbar(ax2, ax=axes[1])
    
    # plt.show()


    # ... (previous code) ...
    
    # -----------------------------------------------------------
    # 6. Error Calculation (L2 Error)
    # -----------------------------------------------------------
    # Filter out the NaN values (the points outside our L-shaped domain)
    valid_indices = ~np.isnan(u_pred)
    u_pred_valid = u_pred[valid_indices]
    u_exact_valid = u_exact[valid_indices]
    # Calculate the area differential (dA = dx * dy)
    dx = x_val[1] - x_val[0]
    dy = y_val[1] - y_val[0]
    dA = dx * dy
    
    # Continuous Absolute L2 Error: sqrt( integral( (u - u_exact)^2 dA ) )
    l2_error_abs = np.sqrt(np.sum((u_pred_valid - u_exact_valid)**2) * dA)
    
    # Relative L2 Error (The standard metric for PDEs)
    l2_error_rel = np.linalg.norm(u_pred_valid - u_exact_valid) / np.linalg.norm(u_exact_valid)
    # print(f"Absolute L2 Error: {l2_error_abs:.6f}")
    # print(f"Relative L2 Error: {l2_error_rel:.6f}")
    # get 3d plot of the solution using plotly

    # import plotly.graph_objects as go
    # fig = go.Figure(data=[go.Surface(z=u_pred.reshape(100, 100), x=X_grid, y=Y_grid)])
    # fig.update_layout(title='DRM Solution Surface', autosize=True)
    
    # filename = "DRM_solution_surface.html"

    # fig.write_html(filename)
    return l2_error_abs, l2_error_rel

def test_fem(iter):
    from L_mesh import coordinates, elements, Nb, Db
    from mesh_uniform import refine_uniform
    from P1 import P1
    from P2 import P2
    import time
    p1_times = []
    p2_times = []
    p1_errors = []
    p2_errors = []
    start = time.time()
    Db = np.vstack([Db, Nb])
    Nb = np.array([])  # No Neumann boundary in this example
    for i in range(iter):
        start_refinement = time.time()
        coordinates, elements, Db, Nb = refine_uniform(coordinates, elements, Db, Nb)
        print(f"\n\nRefinement iteration {i} completed. Number of nodes: {coordinates.shape[0]}, Number of elements: {elements.shape[0]}")
        # "u = r^(2/3) * sin(2/3 * theta)"
        end_refinement = time.time()
        u_D = lambda x, y: (np.sqrt(x**2 + y**2)**(2/3)) * np.sin((2/3) * np.arctan2(y, x))
        start_p1 = time.time()
        f = lambda x, y: 0  # Source term is zero for this problem
        u_N = lambda x, y: 0  # No Neumann boundary condition in this example
        uh_p1 = P1(coordinates, elements, Db, Nb, f, u_D,u_N)
        end_p1 = time.time()
        start_p2 = time.time()
        uh_p2 = P2(coordinates, elements, Db, Nb, f, u_D,u_N)
        end_p2 = time.time()
        
        # get l2 error for P1 and P2 solutions
        def compute_l2_error(Coord, Elem, uh, u_exact):
            l2_error_sq = 0
            for e in Elem:
                nodes = Elem[e-1] if isinstance(e, int) else e - 1
                vertices = Coord[nodes]
                area = 0.5 * abs(np.linalg.det(np.hstack([np.ones((3, 1)), vertices])))
                midpoint = np.mean(vertices, axis=0)
                l2_error_sq += area * (u_exact(*midpoint) - uh[nodes].mean())**2
            return np.sqrt(l2_error_sq)
        u_exact = lambda x, y: (np.sqrt(x**2 + y**2)**(2/3)) * np.sin((2/3) * np.arctan2(y, x))
        l2_error_p1 = compute_l2_error(coordinates, elements, uh_p1, u_exact)
        l2_error_p2 = compute_l2_error(coordinates, elements, uh_p2, u_exact)
        print(f"\n\nL2 Error for P1: {l2_error_p1:.6e}")
        print(f"Time taken for P1: {(end_p1 - start_p1 + end_refinement - start_refinement):.2f} seconds")
        print(f"L2 Error for P2: {l2_error_p2:.6e}")
        print(f"Time taken for P2: {(end_p2 - start_p2 + end_refinement - start_refinement):.2f} seconds")
        time_p1 = end_p1 - start_p1 + end_refinement - start_refinement
        time_p2 = end_p2 - start_p2 + end_refinement - start_refinement
        p1_errors.append(l2_error_p1)
        p2_errors.append(l2_error_p2)
        p1_times.append(time_p1)
        p2_times.append(time_p2)
        
    return p1_errors, p2_errors, p1_times, p2_times




def test_adapt(iters):
    Coord = np.array([[0, 0], [0, -1],[-1,-1],[-1,0], [-1,1], [0,1], [1,1], [1,0]])
    Elem = np.array([[1,4,2],[3,2,4],[4,1,5],[6,5,1],[1,8,6],[7,6,8]])

    N = np.array([[8, 7],[7, 6],[6, 5],[5, 4],[4, 3],[3, 2]])
    D = np.array([[1, 8],[2, 1]])  
    from mesh_adapt import adapt
    from P1 import P1
    import time
    p1_times = []
    p1_errors = []
    start = time.time()
    D = np.vstack([D, N])
    N = np.array([])  # No Neumann boundary in this example
    f = lambda x, y: 0  # Source term is zero for this problem
    u_N = lambda x, y: 0  # No Neumann boundary condition in this example
    u_D = lambda x, y: (np.sqrt(x**2 + y**2)**(2/3)) * np.sin((2/3) * np.arctan2(y, x))
    for i in range(iters):
        start_refinement = time.time()
        Coord, Elem, D, N = adapt(Coord, Elem, D, N, 1, 0.5, f, u_D, u_N)
        print(f"\n\nAdaptation iteration {i} completed. Number of nodes: {Coord.shape[0]}, Number of elements: {Elem.shape[0]}")
        end_adaptation = time.time()
        start_p1 = time.time()
        uh_p1 = P1(Coord, Elem, D, N, f, u_D,u_N)
        end_p1 = time.time()
        
        def compute_l2_error(Coord, Elem, uh, u_exact):
            l2_error_sq = 0
            for e in Elem:
                nodes = Elem[e-1] if isinstance(e, int) else e - 1
                vertices = Coord[nodes]
                area = 0.5 * abs(np.linalg.det(np.hstack([np.ones((3, 1)), vertices])))
                midpoint = np.mean(vertices, axis=0)
                l2_error_sq += area * (u_exact(*midpoint) - uh[nodes].mean())**2
            return np.sqrt(l2_error_sq)
        u_exact = lambda x, y: (np.sqrt(x**2 + y**2)**(2/3)) * np.sin((2/3) * np.arctan2(y, x))
        l2_error_p1 = compute_l2_error(Coord, Elem, uh_p1, u_exact)
        print(f"\n\nL2 Error for Adaptive P1: {l2_error_p1:.6e}")
        print(f"Time taken for Adaptive P1: {(end_p1 - start_p1 + end_adaptation - start_refinement):.2f} seconds")
        time_p1 = end_p1 - start_p1 + end_adaptation - start_refinement
        p1_errors.append(l2_error_p1)
        p1_times.append(time_p1)
    return p1_errors, p1_times


def test_drm(epoch):
    import time
    start_drm = time.time()
    drm_errs = main(epoch)
    end_drm = time.time()
    print(f"DRM Absolute L2 Error: {drm_errs[0]:.6e}")
    # print(f"DRM Relative L2 Error: {drm_errs[1]:.6e}")
    print(f"Time taken for DRM: {(end_drm - start_drm):.2f} seconds")
    return drm_errs[0], end_drm - start_drm
    

iters = 6
epochs = [40, 60, 80,100, 120, 140, 160]

drm_errors = []

drm_times = []

p1_errors, p2_errors, p1_times, p2_times = test_fem(iters)
for epoch in epochs:
    print(f"\n\nStarting test for DRM with epochs: {epoch}")
    l2_drm, time_drm = test_drm(epoch)
    drm_errors.append(l2_drm)
    drm_times.append(time_drm)
iters = list(range(1, iters + 1))
adapt_i = 30
adapt_iters = list(range(1, adapt_i + 1))
adapt_errors, adapt_times = test_adapt(adapt_i)

# make subplots of errors for P1, P2 and DRM
plt.figure(figsize=(18, 10))
plt.subplot(3, 2, 1)
plt.plot(iters, p1_errors, marker='o', label='P1 L2 Error')
plt.plot(iters, p2_errors, marker='o', label='P2 L2 Error')
plt.xlabel('Refinement Iteration')
plt.ylabel('L2 Error')
plt.title('L2 Error vs Refinement Iteration')
plt.legend()
plt.grid(True)  
plt.subplot(3, 2, 2)
plt.plot(epochs, drm_errors, marker='o', label='DRM Absolute L2 Error')
plt.xlabel('Epochs')
plt.ylabel('Absolute L2 Error')
plt.title('DRM Absolute L2 Error vs Epochs')
plt.legend()
plt.grid(True)
plt.subplot(3, 2, 3)
plt.plot(iters, p1_times, marker='o', label='P1 Time')
plt.plot(iters, p2_times, marker='o', label='P2 Time')
plt.xlabel('Refinement Iteration')
plt.ylabel('Time (seconds)')
plt.title('Computation Time vs Refinement Iteration')
plt.legend()
plt.grid(True)
plt.subplot(3, 2, 4)
plt.plot(epochs, drm_times, marker='o', label='DRM Time')
plt.xlabel('Epochs')
plt.ylabel('Time (seconds)')
plt.title('DRM Computation Time vs Epochs')
plt.legend()
plt.grid(True)
# save the plot
plt.subplot(3, 2, 5)
plt.plot(adapt_iters, adapt_errors, marker='o', label='Adaptive P1 L2 Error')
plt.xlabel('Adaptation Iteration')
plt.ylabel('L2 Error')
plt.title('Adaptive P1 L2 Error vs Adaptation Iteration')
plt.legend()
plt.grid(True)
plt.subplot(3, 2, 6)
plt.plot(adapt_iters, adapt_times, marker='o', label='Adaptive P1 Time')
plt.xlabel('Adaptation Iteration')
plt.ylabel('Time (seconds)')
plt.title('Adaptive P1 Time vs Adaptation Iteration')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("DRM_FEM_Adaptive_Error_Time_Comparison.png")
plt.show()
iters = [i *10 for i in iters]
adapt_iters = [i *5 for i in adapt_iters]


# plot the errors of drm and fem together in one plot
plt.figure(figsize=(8, 6))
plt.plot(iters, p1_errors, marker='o', label='P1 L2 Error')
plt.plot(iters, p2_errors, marker='o', label='P2 L2 Error')
plt.plot(epochs, drm_errors, marker='o', label='DRM Absolute L2 Error')
plt.plot(adapt_iters, adapt_errors, marker='o', label='Adaptive P1 L2 Error')
plt.xlabel('Refinement Iteration / Epochs')
plt.ylabel('L2 Error')
plt.title('L2 Error Comparison: DRM vs FEM')
plt.legend()
plt.grid(True)
plt.savefig("DRM_vs_FEM_L2_Error_Comparison.png")
plt.show()

# plot the times of drm and fem together in one plot
plt.figure(figsize=(8, 6))
plt.plot(iters, p1_times, marker='o', label='P1 Time')
plt.plot(iters, p2_times, marker='o', label='P2 Time')
plt.plot(epochs, drm_times, marker='o', label='DRM Time')
plt.plot(adapt_iters, adapt_times, marker='o', label='Adaptive P1 Time')
plt.xlabel('Refinement Iteration / Epochs')
plt.ylabel('Time (seconds)')
plt.title('Computation Time Comparison: DRM vs FEM')
plt.legend()
plt.grid(True)
plt.savefig("DRM_vs_FEM_Time_Comparison.png")
plt.show()