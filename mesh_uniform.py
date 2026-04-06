import numpy as np
from scipy.sparse import csr_matrix, triu

def node2ele(coordinates, elements):
    Nv = coordinates.shape[0]
    Ne = elements.shape[0]
    rows, cols, data = [], [], []
    for j in range(Ne):
        indices = elements[j, :] - 1 
        rows.extend([indices[0], indices[1], indices[2]])
        cols.extend([indices[1], indices[2], indices[0]])
        data.extend([j+1, j+1, j+1])
    # print(f"Node to Element mapping: {len(data)} entries", "rows:", len(rows), "cols:", len(cols))
    n2el = csr_matrix((data, (rows, cols)), shape=(Nv, Nv))  # take care that triangle numbering starts from 1
    return n2el

def node2edge(coordinates, elements, n2el):
    Nv = coordinates.shape[0]
    Ne = elements.shape[0]
    B = n2el + n2el.T
    I, J = triu(B, k=0).nonzero()
    n2ed = csr_matrix((np.arange(1, len(I)+1), (I, J)), shape=(Nv, Nv))  # take case that edge numbering starts from 1
    n2ed = n2ed + n2ed.T
    return n2ed

def edge2ele(coordinates, elements, n2ed, n2el):
    Nf = n2ed.nnz // 2
    ed2el = np.zeros((Nf, 4), dtype=int)
    Ne = elements.shape[0]
    for j in range(Ne):
        indices = elements[j, :] - 1  # take care that we used plus one for triangle numbering but in elements we start from zero
        cEdges = n2ed[indices,:][:,np.roll(indices, -1)].diagonal()
        # print(cEdges)
        for k in range(3):
            if ed2el[cEdges[k]-1,0] == 0:
                # take care that edge numbering starts from 1
                ed2el[cEdges[k]-1, :] = [elements[j,k], elements[j,(k+1)%3], n2el[elements[j,k] - 1 , elements[j,(k+1)%3] - 1], n2el[elements[j,(k+1)%3] - 1, elements[j,k] - 1]] 
    return ed2el

def refine_uniform(coordinates, elements, Db, Nb):
    n2el = node2ele(coordinates, elements)
    # print( n2el.toarray() )
    n2ed = node2edge(coordinates, elements, n2el)
    # print( n2ed.toarray() )
    ed2el = edge2ele(coordinates, elements, n2ed, n2el)
    # print( ed2el )
    Ned = len(ed2el)
    Ne = elements.shape[0]
    Nv = coordinates.shape[0]
    marker = np.zeros(Ned, dtype=int)
    for j in range(Ned):
        n1,n2 = ed2el[j,0]-1, ed2el[j,1]-1  # take care that edge numbering starts from 1
        c1 , c2 = coordinates[n1,:], coordinates[n2,:]
        midPoint = 0.5 * (c1 + c2)
        coordinates = np.vstack((coordinates, midPoint))
        marker[j] = len(coordinates) - 1  # new node index
    for j in range(Ne):
        indices = elements[j, :] - 1
        cEdges = n2ed[indices,:][:,np.roll(indices, -1)].diagonal()
        m1 = marker[cEdges[0]-1]  # new node index for edge 1
        m2 = marker[cEdges[1]-1]  # new node index for edge 2
        m3 = marker[cEdges[2]-1]  # new node index for edge 3
        elements[j , :] = np.array([m1 + 1, m2 + 1, m3 + 1])  # take care that triangle numbering starts from 1
        elements = np.vstack((elements, np.array([m3 + 1,indices[0]+1, m1 + 1])))
        elements = np.vstack((elements, np.array([m2 + 1, m1 + 1, indices[1]+1])))
        elements = np.vstack((elements, np.array([indices[2]+1, m3 + 1, m2 + 1])))
    for j in range(Nb.shape[0]):
        n1, n2 = Nb[j,0]-1, Nb[j,1]-1  # take care that edge numbering starts from 1
        edge = n2ed[n1, n2]
        m = marker[edge - 1]  # new node index for the boundary edge
        Nb[j, :] = np.array([n1 + 1, m + 1])  # take care that edge numbering starts from 1
        Nb = np.vstack((Nb, np.array([m + 1, n2 + 1])))
    for j in range(Db.shape[0]):
        n1, n2 = Db[j,0]-1, Db[j,1]-1  # take care that edge numbering starts from 1
        edge = n2ed[n1, n2]
        m = marker[edge - 1]  # new node index for the boundary edge
        Db[j, :] = np.array([n1 + 1, m + 1])  # take care that edge numbering starts from 1
        Db = np.vstack((Db, np.array([m + 1, n2 + 1])))
    return coordinates, elements, Db, Nb    

