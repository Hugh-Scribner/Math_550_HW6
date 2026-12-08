from icosphere import icosphere
import numpy as np
import numpy.linalg as npla
import scipy as sp
import matplotlib.pyplot as plt
from numba import njit, prange

from scipy.spatial.distance import pdist

def main():
    # Parameters
    nu = 3

    # Define Geometry
    V,F = meshBuilder(nu)
    S,M = getFEMats(V,F)
    print(S[0])
    print(M[0])

    return 0

def meshBuilder(n):
    V,F = icosphere(n)
    print(np.min(pdist(V)))
    return V,F

#@njit(parrallel=True)
def getFEMats(V,F):
    S, M = [],[]
    S_temp = np.zeros((3,3))
    for k in range(F.shape[0]):
        face = F[k]
        E = [V[face[2]]-V[face[1]], V[face[0]]-V[face[2]], V[face[1]]-V[face[0]]]
        A = 0.5 * npla.norm(np.cross(E[0],E[1]))
        for i in range(3):
            for j in range(3):
                S_temp[i,j] = np.dot(E[i],E[j])
        S_temp = S_temp * 1 / (4*A)
        M_temp = A / 12.0 * np.array([[2,1,1],[1,2,1],[1,1,2]])
        S.append(S_temp)
        M.append(M_temp)
    return S,M
        
if __name__ == "__main__":
    main()