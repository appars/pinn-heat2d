# PINN vs CFD (2D Heat Plate) — Streamlit Demo

This app compares a tiny **finite-difference (CFD)** baseline to a **PINN** (mesh-free)
for steady 2D heat conduction (Laplace equation). You get side-by-side contour plots,
an error map, and time/accuracy metrics.

## Run locally (macOS/Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `fd_heat2d.py` — finite-difference reference solver
- `pinn_heat2d.py` — PINN (PyTorch) for Laplace
- `app.py` — Streamlit dashboard
- `requirements.txt` — dependencies

## Deploy
- **Streamlit Community Cloud**: connect this repo, set app path to `app.py`.
- **Render**: Build = `pip install -r requirements.txt`, Start = 
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- **Hugging Face Spaces**: SDK = Streamlit, `app.py` as entry, add `requirements.txt`.
