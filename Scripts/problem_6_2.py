from icosphere import icosphere
import numpy as np
import numpy.linalg as npla
import scipy.sparse as spa
import matplotlib.pyplot as plt
from numba import njit, prange
import pyvista as pv

from scipy.spatial.distance import pdist
import numpy as np
import scipy.sparse as spa
import scipy.sparse.linalg as spla
import pyvista as pv

def main():
    n = 24
    k = 25

    V, F = meshBuilder(n)
    S, M = getFEMats(V, F)

    evals, evecs = spla.eigsh(S.tocsc(), k=k, M=M.tocsc(), sigma=-1e-6, which="LM")
    idx = np.argsort(evals)
    evals, evecs = evals[idx], evecs[:, idx]

    pv_visualize_spherical_harmonics(V, F, evecs, evals=evals, n_plots=16, shape=(4, 4))

def pv_visualize_spherical_harmonics(V, F, evecs, evals=None, n_plots=12,
                                     shape=(3, 4), window_size=(1920, 1080),
                                     cmap="coolwarm", title=None):
    """
    Radial plots of Laplacian eigenvectors on a sphere mesh (discrete spherical harmonics).
    Surface radius = |Y|, color = sign of Y (red positive, blue negative).

    V     : (nv, 3) vertices on the sphere
    F     : (nf, 3) triangles (0-based)
    evecs : (nv, k) eigenvectors, columns sorted by ascending eigenvalue
    evals : (k,) optional eigenvalues
    """
    # Make sure nodes lie on the unit sphere
    V = V / np.linalg.norm(V, axis=1, keepdims=True)

    faces = F.astype(np.int64)
    pv_faces = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()

    n_plots = min(n_plots, evecs.shape[1], shape[0] * shape[1])
    plotter = pv.Plotter(shape=shape, window_size=list(window_size))

    for i in range(n_plots):
        row, col = divmod(i, shape[1])
        plotter.subplot(row, col)

        y = np.real(evecs[:, i])
        y = y / np.abs(y).max()            # normalize each mode to [-1, 1]

        # f = |Y| .* V  (radial plot); np broadcasting replaces repmat
        pts = np.abs(y)[:, None] * V

        mesh = pv.PolyData(pts, pv_faces)
        mesh.point_data["Y"] = y

        plotter.add_mesh(
            mesh,
            scalars="Y",
            cmap=cmap,
            clim=(-1, 1),                  # symmetric so white = zero crossing
            smooth_shading=True,
            show_edges=False,
            show_scalar_bar=False,
        )

        l = int(np.floor(np.sqrt(i)))      # degree: modes 0 | 1-3 | 4-8 | 9-15 | ...
        label = f"Mode {i + 1}, l = {l}"
        if evals is not None:
            label += f"  (λ = {np.real(evals[i]):.2f})"
        plotter.add_text(label, position="upper_edge", font_size=10)

        plotter.show_axes()

    plotter.link_views()

    if title:
        plotter.add_text(title, position="upper_left", font_size=14)

    plotter.show()
    return plotter


def meshBuilder(n):
    V,F = icosphere(n)
    return V,F

def getFEMats(V,F):
    # Get local matricies
    S_local, M_local = [],[]
    num_nodes = V.shape[0]
    num_faces = F.shape[0]
    for face in F:
        E = [V[face[2]]-V[face[1]], V[face[0]]-V[face[2]], V[face[1]]-V[face[0]]]
        A = 0.5 * npla.norm(np.cross(E[0],E[1]))
        S_temp = np.zeros((3,3))
        for i in range(3):
            for j in range(3):
                S_temp[i,j] = np.dot(E[i],E[j])
        S_temp = S_temp * 1.0 / (4.0*A)
        M_temp = A / 12.0 * np.array([[2,1,1],[1,2,1],[1,1,2]])
        S_local.append(S_temp)
        M_local.append(M_temp)
    # Get Global matricies
    rows, cols, S_vals, M_vals = [],[],[],[]
    for k in range(num_faces):
        for i in range(3):
            for j in range(3):
                rows.append(F[k][i])
                cols.append(F[k][j])
                S_vals.append(S_local[k][i,j])
                M_vals.append(M_local[k][i,j])

    S_global = spa.coo_array((S_vals,(rows,cols)), shape=(num_nodes,num_nodes))
    M_global = spa.coo_array((M_vals,(rows,cols)), shape=(num_nodes,num_nodes))
    return S_global,M_global

if __name__ == "__main__":
    main()