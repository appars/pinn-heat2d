import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from fd_heat2d import fd_heat2d
from pinn_heat2d import pinn_heat2d
from scipy.interpolate import griddata

st.set_page_config(page_title="PINN vs CFD — 2D Heat Plate", layout="wide")
st.title("PINN vs CFD (2D Heat Conduction) — Contours, Time & Error")

with st.sidebar:
    st.header("Domain & BCs")
    Lx = st.number_input("Length Lx", value=1.0, step=0.1)
    Ly = st.number_input("Height Ly", value=1.0, step=0.1)
    T_left  = st.number_input("Left wall T_left",  value=1.0, step=0.1)
    T_right = st.number_input("Right wall T_right", value=0.0, step=0.1)
    gradient_top = st.checkbox("Top gradient (left→right)", value=True)
    gradient_bottom = st.checkbox("Bottom gradient (left→right)", value=True)

    st.header("CFD (FD) Settings")
    nx = st.slider("Grid Nx", 41, 161, 81, step=10)
    ny = st.slider("Grid Ny", 41, 161, 81, step=10)
    iters = st.slider("Max iterations", 1000, 40000, 15000, step=1000)
    relax = st.slider("SOR Relaxation ω", 0.8, 1.9, 1.5, step=0.1)
    tol = 1e-6

    st.header("PINN Settings")
    width = st.slider("Hidden width", 16, 256, 64, step=16)
    depth = st.slider("Hidden depth", 2, 8, 5, step=1)
    nc = st.slider("Collocation points", 1000, 20000, 6000, step=1000)
    nb_side = st.slider("Boundary samples per side", 50, 1000, 300, step=50)
    epochs = st.slider("Epochs", 1000, 15000, 5000, step=1000)
    lr = 1e-3

def bc_vector(val_left, val_right, n):
    return np.linspace(val_left, val_right, n)

T_top_vec = bc_vector(T_left, T_right, nx) if gradient_top else T_right
T_bottom_vec = bc_vector(T_left, T_right, nx) if gradient_bottom else T_left

run = st.button("Run comparison")

if run:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("CFD (Finite Difference)")
        fd = fd_heat2d(nx=nx, ny=ny, iters=iters, tol=tol, Lx=Lx, Ly=Ly,
                       T_left=T_left, T_right=T_right,
                       T_top=T_top_vec, T_bottom=T_bottom_vec,
                       relax=relax)
        st.write({"time_sec": round(fd["time_sec"], 3),
                  "iters": fd["iters"],
                  "converged": fd["converged"]})

    with c2:
        st.subheader("PINN (Mesh-Free)")
        pinn = pinn_heat2d(Lx=Lx, Ly=Ly,
                           T_left=T_left, T_right=T_right,
                           T_top=T_top_vec, T_bottom=T_bottom_vec,
                           nc=nc, nb_side=nb_side,
                           width=width, depth=depth, epochs=epochs, lr=lr)
        st.write({"time_sec": round(pinn["time_sec"], 3),
                  "params": pinn["params"]})

    # Interpolate FD solution onto PINN plotting grid for error map
    pts_fd = np.column_stack([fd["X"].ravel(), fd["Y"].ravel()])
    vals_fd = fd["U"].ravel()
    Xi = np.column_stack([pinn["X"].ravel(), pinn["Y"].ravel()])
    Ui_fd_on_pinn = griddata(pts_fd, vals_fd, Xi, method="cubic")
    Ui_fd_on_pinn = Ui_fd_on_pinn.reshape(pinn["U"].shape)
    err = np.abs(pinn["U"] - Ui_fd_on_pinn)
    mse = np.nanmean((pinn["U"] - Ui_fd_on_pinn)**2)

    st.markdown("### Contour Plots (compare fields)")
    cc1, cc2, cc3 = st.columns(3)

    def contour(ax, X, Y, Z, title):
        cs = ax.contourf(X, Y, Z, levels=30)
        ax.set_title(title)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        return cs

    import matplotlib.pyplot as plt
    fig1, ax1 = plt.subplots()
    cs1 = ax1.contourf(fd["X"], fd["Y"], fd["U"], levels=30)
    fig1.colorbar(cs1, ax=ax1); cc1.pyplot(fig1)

    fig2, ax2 = plt.subplots()
    cs2 = contour(ax2, pinn["X"], pinn["Y"], pinn["U"], "PINN")
    fig2.colorbar(cs2, ax=ax2); cc2.pyplot(fig2)

    fig3, ax3 = plt.subplots()
    cs3 = contour(ax3, pinn["X"], pinn["Y"], err, "|PINN − FD|")
    fig3.colorbar(cs3, ax=ax3); cc3.pyplot(fig3)

    st.markdown("### Metrics & Takeaways")
    m1, m2, m3 = st.columns(3)
    m1.metric("FD time (s)", f"{fd['time_sec']:.3f}")
    m1.metric("FD iters", f"{fd['iters']}")
    m2.metric("PINN time (s)", f"{pinn['time_sec']:.3f}")
    m2.metric("PINN params", f"{pinn['params']}")
    m3.metric("MSE (PINN vs FD grid)", f"{mse:.6f}")

    st.info(
        "- **CFD (FD)**: accuracy improves as grid refines, but time & iterations increase.\n"
        "- **PINN**: mesh-free, continuous field; accuracy improves with more collocation points & epochs.\n"
        "- **Engineering takeaway**: For quick what-ifs and sparse sensor fusion, PINNs shine; for strict accuracy on stiff physics, FD/CFD remains the workhorse — hybrids are powerful."
    )
else:
    st.caption("Configure settings in the sidebar and click **Run comparison**.")

st.caption("Tip: Start small (Nx=81, epochs=3000) for fast demos; scale up live if you have time.")
