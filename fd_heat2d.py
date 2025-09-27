import time
import numpy as np

def fd_heat2d(nx=81, ny=81, iters=20000, tol=1e-6, Lx=1.0, Ly=1.0,
              T_left=1.0, T_right=0.0, T_top=None, T_bottom=None,
              relax=1.0):
    """
    2D steady heat conduction (Laplace): u_xx + u_yy = 0 on [0,Lx]x[0,Ly]
    Dirichlet BCs on all sides. If T_top/bottom is None, set to linear ramp.
    Returns dict with: X,Y,U,time_sec,iters,converged
    """
    t0 = time.perf_counter()

    # grid
    x = np.linspace(0, Lx, nx)
    y = np.linspace(0, Ly, ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing="xy")

    # boundary conditions
    if T_top is None:
        T_top = np.linspace(T_left, T_right, nx)  # mild gradient across top
    if T_bottom is None:
        T_bottom = np.linspace(T_left, T_right, nx)  # mild gradient across bottom

    U = np.zeros((ny, nx))
    # Apply BCs
    U[:, 0]   = T_left
    U[:, -1]  = T_right
    U[0, :]   = T_bottom if np.ndim(T_bottom)>0 else T_bottom*np.ones(nx)
    U[-1, :]  = T_top    if np.ndim(T_top)>0    else T_top*np.ones(nx)

    # Gauss–Seidel / Jacobi with SOR relaxation
    converged = False
    for k in range(iters):
        U_old = U.copy()
        # interior update (5-point Laplacian)
        U[1:-1, 1:-1] = ( (U[1:-1, 2:] + U[1:-1, :-2]) * dy*dy
                        + (U[2:, 1:-1] + U[:-2, 1:-1]) * dx*dx ) / (2*(dx*dx + dy*dy))
        # SOR relaxation
        U = relax*U + (1.0-relax)*U_old

        # Re-apply BCs
        U[:, 0]   = T_left
        U[:, -1]  = T_right
        U[0, :]   = T_bottom if np.ndim(T_bottom)>0 else T_bottom*np.ones(nx)
        U[-1, :]  = T_top    if np.ndim(T_top)>0    else T_top*np.ones(nx)

        # check convergence
        diff = np.linalg.norm(U - U_old, ord=np.inf)
        if diff < tol:
            converged = True
            iters_done = k+1
            break
    else:
        iters_done = iters

    elapsed = time.perf_counter() - t0
    return {
        "X": X, "Y": Y, "U": U,
        "time_sec": elapsed, "iters": iters_done, "converged": converged
    }
