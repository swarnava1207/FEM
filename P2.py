import numpy as np
from scipy.sparse import csr_matrix,lil_matrix, triu
from scipy.sparse.linalg import spsolve
from mesh_uniform import edge2ele, node2edge, node2ele
# solving the variational problem
# - Delta u = f in Omega
# u = u_D on Gamma_D
# du/dn = u_N on Gamma_N
def stima(tri):
    mat = np.zeros((6,6))
    C = np.array([[1, tri[i,0],tri[i,1]] for i in range(3)])
    coeff1 = np.linalg.inv(C)@np.array([1,0,0])
    coeff2 = np.linalg.inv(C)@np.array([0,1,0])
    coeff3 = np.linalg.inv(C)@np.array([0,0,1])
    grad_1 = coeff1[1:]
    grad_2 = coeff2[1:]
    grad_3 = coeff3[1:]
    area = 0.5 * np.abs(np.linalg.det(C))
    grads = [grad_1, grad_2, grad_3]
    mids = 0.5 * (tri + np.roll(tri, -1, axis=0))
    lambda1 = lambda x,y : coeff1[0] + np.dot(grad_1, [x,y])
    lambda2 = lambda x,y : coeff2[0] + np.dot(grad_2, [x,y])
    lambda3 = lambda x,y : coeff3[0] + np.dot(grad_3, [x,y])
    lambdas = [lambda1, lambda2, lambda3]
    for i in range(3):
        for j in range(3):
            func = lambda x,y : (4*lambdas[i](x,y) - 1)*(4*lambdas[j](x,y) - 1)*np.dot(grads[i], grads[j])
            mat[i,j] = area/3 * sum(func(x,y) for x,y in mids)
            mat[j,i] = mat[i,j] # symmetric contribution
            func2 = lambda x,y : 16 * np.dot(lambdas[(i+1)%3](x,y)*grads[(i+2)%3] + lambdas[(i+2)%3](x,y)*grads[(i+1)%3], lambdas[(j+1)%3](x,y)*grads[(j+2)%3] + lambdas[(j+2)%3](x,y)*grads[(j+1)%3])
            mat[i + 3, j + 3] = area/3 * sum(func2(x,y) for x,y in mids)
            mat[j + 3, i + 3] = mat[i + 3, j + 3] # symmetric contribution
    
    for i in range(3):
        for j in range(3):
            func = lambda x,y : (4*lambdas[i](x,y) - 1) * 4*lambdas[(j+1)%3](x,y) * np.dot(grads[i], grads[(j+2)%3]) + (4*lambdas[i](x,y) - 1) * 4*lambdas[(j+2)%3](x,y) * np.dot(grads[i], grads[(j+1)%3]) 
            mat[i, j + 3] = area/3 * sum(func(x,y) for x,y in mids)
            mat[j + 3, i] = mat[i, j + 3] # symmetric contribution
    return mat

def load(tri, f):
    b_local = np.zeros(6)
    C = np.array([[1, tri[i,0],tri[i,1]] for i in range(3)])
    area = 0.5 * np.abs(np.linalg.det(C))
    midpoints =[]
    for i in range(3):
        midpoints.append(0.5 * (tri[i,:] + tri[(i+1)%3,:]))
    midpoints = np.array(midpoints)
    for i in range(3):
        b_local[i] = 0
        b_local[i + 3] = area/3 * (f(*midpoints[(i+1)%3]))
    return b_local


def P2(Coord, Elem, Db, Nb, f, u_D, u_N):
    Nd = Coord.shape[0]
    Ne = Elem.shape[0]
    n2ed = node2edge(Coord, Elem, node2ele(Coord, Elem))
    n2el = node2ele(Coord, Elem)
    ed2el = edge2ele(Coord, Elem, n2ed, n2el)
    Ned = ed2el.shape[0]
    A = lil_matrix((Nd + Ned, Nd + Ned))
    b = np.zeros(Nd + Ned)
    all_nodes = np.arange(1, Nd+Ned+1)
    dirichlet_nodes = np.unique(Db)
    midpoints = np.zeros((Ned, 2))
    for j in range(Ned):
        n1,n2 = ed2el[j,0]-1, ed2el[j,1]-1  # take care that edge numbering starts from 1
        c1 , c2 = Coord[n1,:], Coord[n2,:]
        midPoint = 0.5 * (c1 + c2)
        midpoints[j,:] = midPoint
    Db_mid = []
    for k in range(Db.shape[0]):
        edge = n2ed[Db[k,0]-1,:][:,Db[k,1]-1].diagonal()[0]  # take care that edge numbering starts from 1
        Db_mid.append(edge+Nd)
    Db_mid = np.array(Db_mid)
    dirichlet_nodes_mids = np.unique(np.concatenate((dirichlet_nodes, Db_mid)))
    free_nodes = np.setdiff1d(all_nodes, dirichlet_nodes_mids)
    for e in range(Ne):
        lstima = stima(Coord[Elem[e,:]-1,:])
        for i in range(3):
            for j in range(3):
                A[Elem[e,i]-1, Elem[e,j]-1] += lstima[i,j]
                edge_i = n2ed[Elem[e,(i+1)%3]-1,:][:,Elem[e,(i+2)%3]-1].diagonal()[0] + Nd # take care that edge numbering starts from 1
                edge_j = n2ed[Elem[e,(j+1)%3]-1,:][:,Elem[e,(j+2)%3]-1].diagonal()[0] + Nd # take care that edge numbering starts from 1
                A[edge_i - 1, edge_j - 1] += lstima[i + 3,j + 3]
                A[Elem[e,i]-1, edge_j - 1] += lstima[i,j + 3]
                A[edge_i - 1, Elem[e,j]-1] += lstima[i + 3,j]
        lload = load(Coord[Elem[e,:]-1,:], f)
        b[Elem[e,:]-1] += lload[:3] # contribution from vertices
        for i in range(3):
            edge_i = n2ed[Elem[e,(i+1)%3]-1,:][:,Elem[e,(i+2)%3]-1].diagonal()[0] + Nd # take care that edge numbering starts from 1
            b[edge_i - 1] += lload[i + 3]
    for k in range(Nb.shape[0]):
        c1,c2 = Coord[Nb[k,0]-1,:], Coord[Nb[k,1]-1,:]
        edge_length = np.linalg.norm(c2 - c1, 2)
        midPoint = 0.5 * (c1 + c2)
        # simpsons rule for Neumann contribution from edge
        b[Nb[k,:]-1] += 1/6 * edge_length * np.array([u_N(*c1), u_N(*c2)])
        edge = n2ed[Nb[k,0]-1,:][:,Nb[k,1]-1].diagonal()[0] + Nd # take care that edge numbering starts from
        b[edge - 1] += 2/3 * u_N(*midPoint) * edge_length # contribution from midpoint
    
    uh = np.zeros(Nd + Ned)
    for node in dirichlet_nodes:
        uh[node-1] = u_D(Coord[node-1,0], Coord[node-1,1])
    for edge in Db_mid:
        uh[edge - 1] = u_D(*midpoints[edge - Nd - 1,:]) # take care that edge numbering starts from 1
    b -= A @ uh
    A = A[free_nodes-1,:][:,free_nodes-1]
    b = b[free_nodes-1]
    uh[free_nodes-1] = spsolve(A.tocsr(), b)
    return uh


        
