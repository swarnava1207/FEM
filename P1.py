import numpy as np
from scipy.sparse import csr_matrix,lil_matrix, triu
from scipy.sparse.linalg import spsolve
# solving the variational problem
# - Delta u = f in Omega
# u = u_D on Gamma_D
# du/dn = u_N on Gamma_N
def stima(tri):
    mat = np.zeros((3,3))
    C = np.array([[1, tri[i,0],tri[i,1]] for i in range(3)])
    grad_1 = (np.linalg.inv(C)@np.array([1,0,0]))[1:]
    grad_2 = (np.linalg.inv(C)@np.array([0,1,0]))[1:]
    grad_3 = (np.linalg.inv(C)@np.array([0,0,1]))[1:]
    area = 0.5 * np.abs(np.linalg.det(C))
    grads = [grad_1, grad_2, grad_3]
    for i in range(3):
        for j in range(3):
            mat[i,j] = area * np.dot(grads[i], grads[j])
    return mat


def load(tri, f):
    b_local = np.zeros(3)
    C = np.array([[1, tri[i,0],tri[i,1]] for i in range(3)])
    area = 0.5 * np.abs(np.linalg.det(C))
    midpoints =[]
    for i in range(3):
        midpoints.append(0.5 * (tri[i,:] + tri[(i+1)%3,:]))
    midpoints = np.array(midpoints)
    for i in range(3):
        val = np.zeros(3)
        val[i] = 1
        basis = np.linalg.inv(C)@val
        b_local[i] = area / 3 * sum(f(*midpoints[k]) * np.dot(basis,np.array([1, midpoints[k,0], midpoints[k,1]])) for k in range(3))
    return b_local


def P1(Coord, Elem, Db, Nb, f, u_D, u_N):
    Nd = Coord.shape[0]
    Ne = Elem.shape[0]
    A = lil_matrix((Nd, Nd))
    b = np.zeros(Nd)
    all_nodes = np.arange(1, Nd+1)
    dirichlet_nodes = np.unique(Db)
    free_nodes = np.setdiff1d(all_nodes, dirichlet_nodes)
    for e in range(Ne):
        lstima = stima(Coord[Elem[e,:]-1,:])
        for i in range(3):
            for j in range(3):
                A[Elem[e,i]-1, Elem[e,j]-1] += lstima[i,j]
        lload = load(Coord[Elem[e,:]-1,:], f)
        b[Elem[e,:]-1] += lload
    for k in range(Nb.shape[0]):
        c1,c2 = Coord[Nb[k,0]-1,:], Coord[Nb[k,1]-1,:]
        edge_length = np.linalg.norm(c2 - c1, 2)
        midPoint = 0.5 * (c1 + c2)
        b[Nb[k,:]-1] += u_N(*midPoint) * edge_length * np.array([0.5, 0.5])
    
    uh = np.zeros(Nd)
    for node in dirichlet_nodes:
        uh[node-1] = u_D(Coord[node-1,0], Coord[node-1,1])
    b -= A @ uh
    A = A[free_nodes-1,:][:,free_nodes-1]
    b = b[free_nodes-1]
    # print(A)
    uh[free_nodes-1] = spsolve(A.tocsr(), b)
    return uh


        
