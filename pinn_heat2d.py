import time
import numpy as np
import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, in_dim=2, out_dim=1, width=64, depth=5, act=nn.Tanh):
        super().__init__()
        layers = [nn.Linear(in_dim, width), act()]
        for _ in range(depth-1):
            layers += [nn.Linear(width, width), act()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

def sample_collocation(nc, Lx, Ly, device):
    xy = torch.rand(nc, 2, dtype=torch.float64, device=device)
    xy[:, 0] = xy[:, 0]*Lx
    xy[:, 1] = xy[:, 1]*Ly
    xy.requires_grad_(True)
    return xy

def sample_boundary(nb_side, Lx, Ly, device, T_left, T_right, T_top, T_bottom):
    # Left (x=0)
    yL = torch.rand(nb_side, 1, dtype=torch.float64, device=device)*Ly
    xL = torch.zeros_like(yL)
    TL = torch.full_like(yL, float(T_left)) if np.ndim(T_left)==0 else          torch.tensor(np.interp(np.zeros(nb_side), np.linspace(0,Lx,len(T_bottom)), T_bottom), dtype=torch.float64, device=device).view(-1,1)

    # Right (x=Lx)
    yR = torch.rand(nb_side, 1, dtype=torch.float64, device=device)*Ly
    xR = torch.full_like(yR, Lx)
    TR = torch.full_like(yR, float(T_right)) if np.ndim(T_right)==0 else          torch.tensor(np.interp(np.full(nb_side, Lx), np.linspace(0,Lx,len(T_top)), T_top), dtype=torch.float64, device=device).view(-1,1)

    # Bottom (y=0)
    xB = torch.rand(nb_side, 1, dtype=torch.float64, device=device)*Lx
    yB = torch.zeros_like(xB)
    TB = torch.tensor(T_bottom if np.ndim(T_bottom)>0 else np.full(nb_side, T_bottom),
                      dtype=torch.float64, device=device).view(-1,1)

    # Top (y=Ly)
    xT = torch.rand(nb_side, 1, dtype=torch.float64, device=device)*Lx
    yT = torch.full_like(xT, Ly)
    TT = torch.tensor(T_top if np.ndim(T_top)>0 else np.full(nb_side, T_top),
                      dtype=torch.float64, device=device).view(-1,1)

    x_bc = torch.cat([xL, xR, xB, xT], dim=0)
    y_bc = torch.cat([yL, yR, yB, yT], dim=0)
    T_bc = torch.cat([TL, TR, TB, TT], dim=0).to(torch.float64)

    XY_bc = torch.cat([x_bc, y_bc], dim=1).to(torch.float64).requires_grad_(True)
    return XY_bc, T_bc

def pinn_heat2d(Lx=1.0, Ly=1.0,
                T_left=1.0, T_right=0.0,
                T_top=None, T_bottom=None,
                nc=5000, nb_side=400,
                width=64, depth=5, epochs=4000, lr=1e-3,
                seed=42, device="cpu"):
    """
    Solve Laplace u_xx + u_yy = 0 with Dirichlet BCs using a PINN.
    Returns dict with grid samples and predictions for plotting + metrics.
    """
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    device = torch.device(device)

    # Default mild gradients on top/bottom if not provided (vector BCs)
    if T_top is None:
        T_top = np.linspace(T_left, T_right, 101)
    if T_bottom is None:
        T_bottom = np.linspace(T_left, T_right, 101)

    model = MLP(2, 1, width=width, depth=depth, act=nn.Tanh).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    XY_c = sample_collocation(nc, Lx, Ly, device)
    XY_bc, T_bc = sample_boundary(nb_side, Lx, Ly, device, T_left, T_right, T_top, T_bottom)

    t0 = time.perf_counter()
    for ep in range(epochs):
        opt.zero_grad()

        # PDE residual at collocation points: u_xx + u_yy = 0
        u = model(XY_c)
        du = torch.autograd.grad(u, XY_c, torch.ones_like(u), create_graph=True)[0]
        ux, uy = du[:, :1], du[:, 1:]
        uxx = torch.autograd.grad(ux, XY_c, torch.ones_like(ux), create_graph=True)[0][:, :1]
        uyy = torch.autograd.grad(uy, XY_c, torch.ones_like(uy), create_graph=True)[0][:, 1:]
        res = uxx + uyy
        loss_pde = (res**2).mean()

        # Boundary condition loss
        u_bc = model(XY_bc)
        loss_bc = ((u_bc - T_bc)**2).mean()

        loss = loss_pde + 10.0*loss_bc
        loss.backward()
        opt.step()

    train_time = time.perf_counter() - t0
    params = sum(p.numel() for p in model.parameters())

    # Evaluate on a plotting grid
    nx_plot, ny_plot = 121, 121
    xg = torch.linspace(0, Lx, nx_plot, dtype=torch.float64, device=device)
    yg = torch.linspace(0, Ly, ny_plot, dtype=torch.float64, device=device)
    Xg, Yg = torch.meshgrid(xg, yg, indexing="xy")
    XYg = torch.stack([Xg.reshape(-1), Yg.reshape(-1)], dim=1)
    with torch.no_grad():
        Ug = model(XYg).reshape(ny_plot, nx_plot).cpu().numpy()

    return {
        "time_sec": train_time,
        "params": params,
        "X": Xg.cpu().numpy(),
        "Y": Yg.cpu().numpy(),
        "U": Ug,
    }
