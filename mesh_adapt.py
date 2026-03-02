import numpy as np
from P1 import P1
from mesh_uniform import node2edge,node2ele,edge2ele,refine_uniform
from square_mesh import visualize_mesh
from L_mesh import coordinates, elements,Db,Nb

def local_grad(Coord,tri, u_h):
    # print(tri)
    a1,a2,a3 = Coord[tri[:] - 1, :]
    A = np.array([[1, *a1],
                  [1, *a2],
                  [1, *a3]])
    L = np.linalg.inv(A)
    gradx = grady = 0
    for i in range(3):
        gradx += u_h[tri[i]-1]*L.T[i,1]
        grady += u_h[tri[i]-1]*L.T[i,2]
    return np.array([gradx,grady])


def error_tri(Coord,tri,f):
    tri = tri - 1
    v1,v2,v3 = Coord[tri[0]],Coord[tri[1]], Coord[tri[2]]
    ht = np.linalg.norm(np.array(v2) - np.array(v3))
    area = np.linalg.det(np.array([1, v1[0], v1[1], 1, v2[0], v2[1], 1, v3[0], v3[1]]).reshape(3,3))/2
    error = ht**2 * sum((f(*v1)**2, f(*v2)**2, f(*v3)**2))/3
    return error

def error_edge(Coord,u_h, Elem,ed2el, n2ed,Nb,u_N):
    Ne = ed2el.shape[0]
    error = np.zeros(Ne)
    for i in range(Ne):
        c1,c2,E1,E2 = ed2el[i,:]
        if E2 != 0 :
            E1 = E1 - 1
            E2 = E2 - 1
            jump = local_grad(Coord,Elem[E1],u_h) - local_grad(Coord,Elem[E2],u_h)
            he = np.linalg.norm(Coord[c1-1] - Coord[c2-1])
            n = np.array([Coord[c2-1,1] - Coord[c1-1,1], Coord[c1-1,0] - Coord[c2-1,0]])/he
            error[i] += np.dot(n,jump)**2*he**2
    for i in range(len(Nb)):
        c1,c2 = Nb[i,:] -1
        E1 = ed2el[n2ed[c1,c2] - 1,2] -1
        mp = 0.5 * (Coord[c1] + Coord[c2])
        jump = local_grad(Coord,Elem[E1], u_h) - u_N(*mp)
        he = np.linalg.norm(Coord[c1-1] - Coord[c2-1])
        n = np.array([Coord[c2-1,1] - Coord[c1-1,1], Coord[c1-1,0] - Coord[c2-1,0]])/he
        error[n2ed[c1,c2] - 1] += np.dot(n,jump)**2*he**2

    return error


def error(tri, u_h, Coord,Elem, f, ed2el,n2ed,Nb,u_N):
    er_ed = error_edge(Coord,u_h,Elem,ed2el,n2ed,Nb,u_N)
    er_tri = error_tri(Coord,tri,f)
    e1,e2,e3 = n2ed[tri[0] - 1, tri[1] -1], n2ed[tri[1]-1, tri[2]-1], n2ed[tri[2]-1, tri[0]-1]
    return er_tri + er_ed[e1-1] + er_ed[e2-1] + er_ed[e3-1]



def divide(Elem, t, p):
    Elem = np.vstack((Elem, [p[3], p[2], p[0]]))
    Elem[t] = [p[3], p[0], p[1]]
    return Elem

def adapt(Coord,Elem,Db,Nb, num, theta,f,u_D,u_N):
    # visualize_mesh(Coord, Elem, Db, Nb)
    for i in range(num):
        Nt = Elem.shape[0]
        n2el = node2ele(Coord, Elem)
        n2ed = node2edge(Coord, Elem, n2el)
        ed2el = edge2ele(Coord, Elem,n2ed,n2el)
        Ne = ed2el.shape[0]
        u_h = P1(Coord,Elem,Db,Nb,f,u_D,u_N)
        eta = np.zeros(Nt)
        for j in range(Nt):
            eta[j] = error(Elem[j],u_h,Coord,Elem,f,ed2el,n2ed,Nb,u_N)
        eta_sort_id = np.argsort((-1)*eta)
        total = sum(eta)
        current = 0
        marker = np.zeros(Ne, dtype=int)
        for t in range(Nt):
            if current > theta*total :
                break
            index = 1
            ct = eta_sort_id[t]
            while index == 1:
                # print(ct)
                base = n2ed[Elem[ct,1] - 1, Elem[ct,2] - 1] - 1
                if marker[base] > 0:
                    index = 0
                else :
                    current += eta[ct]
                    N = Coord.shape[0] + 1
                    marker[base] = N
                    new = Coord[Elem[ct,1] - 1] + Coord[Elem[ct,2] - 1]
                    new = 0.5 * new
                    Coord = np.vstack((Coord, new)) 
                    ct = n2el[Elem[ct,2] - 1, Elem[ct,1] - 1] - 1
                    if ct == -1:
                        index = 0
        for t in range(Nt):
            base = n2ed[Elem[t,1] -1, Elem[t,2] -1] - 1
            # print(base, marker[base])
            if marker[base] > 0:
                p = list(Elem[t]) + [marker[base]]
                p = np.array([int(k) for k in p])
                Elem = divide(Elem, t, p)
                # print(p)
                left = n2ed[p[0] -1,p[1] -1] -1
                right = n2ed[p[2]-1, p[0]-1] -1
                if marker[right] > 0:
                    Elem = divide(Elem, Elem.shape[0] - 1, [p[3], p[2], p[0], marker[right]])
                if marker[left] > 0:
                    Elem = divide(Elem,t, [p[3],p[0],p[1],marker[left]])
        for e in range(len(Nb)):
            v1,v2 = Nb[e,:] - 1
            edge = n2ed[v1,v2] - 1
            if marker[edge] > 0:                
                Nb = np.vstack((Nb,[[v1+1, marker[edge]]]))
                Nb[e] = [marker[edge], v2+1]
                # Nb = np.array([[int(l[0]), int(l[1])] for l in Nb])
        for e in range(len(Db)):
            v1,v2 = Db[e,:] - 1
            edge = n2ed[v1,v2] - 1
            if marker[edge] > 0:           
                Db = np.vstack((Db,[[ marker[edge], v2+1]]))     
                Db[e] = [v1+1, marker[edge]]
             
                # Db = np.array([[int(l[0]), int(l[1])] for l in Db])
        # print(Coord, Elem)
        # visualize_mesh(Coord,Elem,Db,Nb)
        # print("Ran iteration", i+1)

    return Coord, Elem, Db, Nb


# C, E, D, N = adapt(coordinates,elements,Db,Nb,15,0.5,lambda x,y :1, lambda x,y :0, lambda x,y : 0)

# visualize_mesh(C, E, D, N)



