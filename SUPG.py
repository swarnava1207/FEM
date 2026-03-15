import numpy as np
from scipy.sparse import csr_matrix,lil_matrix, triu
from scipy.sparse.linalg import spsolve
# solving the variational problem
# - epsilon* Delta u + b*grad(u) + c*u = f in Omega
# u = 0 on delta Omega

def stima_a(ep,b,c,tri):
    mat = np.zeros((3,3))
    C = np.array([[1, tri[i,0],tri[i,1]] for i in range(3)])
    coeffs = np.linalg.solve(C, np.eye(3))
    midpoints_arr = []
    for i in range(3):
        midpoints_arr.append(0.5 * (tri[i,:] + tri[(i+1)%3,:]))
    midpoints_arr = np.array(midpoints_arr)
    grad_1 = (np.linalg.inv(C)@np.array([1,0,0]))[1:]
    grad_2 = (np.linalg.inv(C)@np.array([0,1,0]))[1:]
    grad_3 = (np.linalg.inv(C)@np.array([0,0,1]))[1:]
    area = 0.5 * np.abs(np.linalg.det(C))
    grads = [grad_1, grad_2, grad_3]
    for i in range(3):
        for j in range(3):
            mat[i,j] = area * (ep* np.dot(grads[i], grads[j]) + np.dot(b, grads[j])/3)
            mat[i,j] += area * (c/3 * sum(np.dot(coeffs[:, i],[1,*midpoints_arr[k]]) * np.dot(coeffs[:,j],[1,*midpoints_arr[k]]) for k in range(3)))
    return mat


def stima_s(ep,b,c,tri,h):
    d0 = min(1/(2*np.linalg.norm(b)), h/(12*ep))
    mat = np.zeros((3,3))
    C = np.array([[1, tri[i,0],tri[i,1]] for i in range(3)])
    grad_1 = (np.linalg.inv(C)@np.array([1,0,0]))[1:]
    grad_2 = (np.linalg.inv(C)@np.array([0,1,0]))[1:]
    grad_3 = (np.linalg.inv(C)@np.array([0,0,1]))[1:]
    area = 0.5 * np.abs(np.linalg.det(C))
    grads = [grad_1, grad_2, grad_3]
    for i in range(3):
        for j in range(3):
            mat[i,j] = area * d0 * h* (np.dot(b, grads[i]) * np.dot(b, grads[j]) + c/3 * np.dot(b, grads[i]))
    return mat


def load(tri, f,h,b,c,ep):
    d0 = min(1/(2*np.linalg.norm(b)), h/(12*ep))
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
        b_local[i] = area / 3 * (sum(f(*midpoints[k]) * np.dot(basis,np.array([1, midpoints[k,0], midpoints[k,1]])) for k in range(3))
                                 + sum(f(*midpoints[k]) * d0*h*np.dot(b,basis[1:]) for k in range(3)))
    return b_local


def P1(Coord, Elem, Db, f, u_D,b,c,ep):
    Nd = Coord.shape[0]
    Ne = Elem.shape[0]
    A = lil_matrix((Nd, Nd))
    l = np.zeros(Nd)
    all_nodes = np.arange(1, Nd+1)
    dirichlet_nodes = np.unique(Db)
    free_nodes = np.setdiff1d(all_nodes, dirichlet_nodes)
    for e in range(Ne):
        h = np.sqrt(np.linalg.det(np.array([[1,Coord[Elem[e,0]-1,0],Coord[Elem[e,0]-1,1]],[1,Coord[Elem[e,1]-1,0],Coord[Elem[e,1]-1,1]],[1,Coord[Elem[e,2]-1,0],Coord[Elem[e,2]-1,1]]])))
        lstima = stima_a(ep,b,c,Coord[Elem[e,:]-1,:]) + stima_s(ep,b,c,Coord[Elem[e,:]-1,:],h)
        for i in range(3):
            for j in range(3):
                A[Elem[e,i]-1, Elem[e,j]-1] += lstima[i,j]
        lload = load(Coord[Elem[e,:]-1,:], f,h,b,c,ep)
        l[Elem[e,:]-1] += lload
    
    uh = np.zeros(Nd)
    for node in dirichlet_nodes:
        uh[node-1] = u_D(Coord[node-1,0], Coord[node-1,1])
    l -= A @ uh
    A = A[free_nodes-1,:][:,free_nodes-1]
    l = l[free_nodes-1]
    # print(A)
    uh[free_nodes-1] = spsolve(A.tocsr(), l)
    return uh