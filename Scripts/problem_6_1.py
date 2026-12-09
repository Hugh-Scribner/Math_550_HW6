from icosphere import icosphere
import numpy as np
import numpy.linalg as npla
import scipy.sparse as spa
import matplotlib.pyplot as plt
from numba import njit, prange
import pyvista as pv

from scipy.spatial.distance import pdist

def main():
    # Parameters
    nu = np.arange(26)
    u_ex = lambda rho, phi, theta: np.cos(theta)
    f_func = lambda rho, phi, theta: -2.0*np.cos(theta)


    err = np.zeros_like(nu, dtype=float)
    dx = np.zeros_like(nu, dtype=float)
    for n in nu:
        sim = FESolve(f_func, u_ex, n)

        # calculate absolute error
        del_u = sim["u_ex"] - sim["u"]
        dx[n] = min(pdist(sim["V"]))
        err[n] = np.sqrt(del_u.T @ sim["M"] @ del_u)

    plt.figure(figsize=(8, 6))
    plt.loglog(dx, err, '-xk', label="FE error")
    plt.loglog(dx, dx**2, '--r', label="Quadratic Reference")
    plt.xlabel("Step Size", fontsize=16)
    plt.ylabel("Absolute Error", fontsize=16)
    plt.title("Convergence Plot for FE Laplace Solver", fontsize=18)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.legend(fontsize=14)
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()
    plt.savefig("figures//convergence_plot.png")

    err_vec = np.abs(sim["u"] - sim["u_ex"])
    pv_visualize_boundary(sim["V"],sim["F"],err_vec, show_edges=True)

    return 0

def FESolve(f_func, u_ex, nu):
    eps = 1e-8

    # Define Geometry
    V,F = meshBuilder(nu)
    S,M = getFEMats(V,F)
    rho, phi, theta = cart2Sphere(V[:,0], V[:,1], V[:,2])

    # Evaluate forcing function/exact solution
    exact_sol = u_ex(rho,phi,theta)
    f = f_func(rho,phi,theta)

    # Solve for u
    A = -(S + eps*spa.eye(V.shape[0])).tocsr()
    b = M @ f

    u_fem, exit_code = spa.linalg.gmres(A, b, rtol=1e-12)

    results = {"V": V,
               "F": F,
               "M": M,
               "S": S,
               "u": u_fem,
               "u_ex": exact_sol
               }

    return results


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

def cart2Sphere(x,y,z):
    # This function will dis is Rho is zero
    rho = np.sqrt(x**2 + y**2 + z**2)
    phi = np.atan2(y,x)
    theta = np.acos(z / rho) 
    return rho, phi, theta

def pv_visualize_boundary(V,F,u, colormap="inferno", window_size=(1280, 960),
                          show_edges=False, title=None, scalar_title="u"):
    faces = F.astype(np.int64)
    pv_faces = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
    mesh = pv.PolyData(V, pv_faces)
    mesh.point_data['u'] = u

    plotter = pv.Plotter(window_size=list(window_size))
    plotter.add_mesh(
        mesh,
        scalars='u',
        cmap=colormap,
        smooth_shading=True,
        show_edges=show_edges,
        scalar_bar_args=dict(
            title=scalar_title,
            vertical=True,
            position_x=0.88,      # fraction of window width (left edge of bar)
            position_y=0.15,      # fraction of window height (bottom edge of bar)
            height=0.7,
            width=0.06,
            fmt="%.1e",
            title_font_size=36,
            label_font_size=30,
        ),
    )
    if title:
        plotter.add_text(title, position="upper_edge", font_size=36)
    plotter.show_axes()
    plotter.show()

    return mesh

if __name__ == "__main__":
    main()