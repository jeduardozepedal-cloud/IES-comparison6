# Quick Photometric Composer — Streamlit (4 Presets, Shared Lux Scale)
# -------------------------------------------------------------
# Features
# - Drag-and-drop multiple IES files
# - Parse LM-63 (TILT=NONE) photometry
# - Beam/Field angle (50% / 10% of peak) auto-calc
# - Polar candela plots for key C-planes
# - Iso-lux heatmap on a horizontal target plane (E = I*cos(theta)/d^2)
# - Throw calculator + beam/field diameters
# - FOUR presets (A/B/C/D) shown simultaneously with a shared lux color scale
# - Manual heatmap range (lux) override for all presets
# - Matplotlib headless (Agg) with Plotly fallback if MPL unavailable
#
# Install & Run
#   pip install -r requirements.txt
#   streamlit run quick_photometric_composer_app.py
# -------------------------------------------------------------

import io
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import streamlit as st

# Try Matplotlib; fall back to Plotly if unavailable
HAS_MPL = False
try:
    import matplotlib
    matplotlib.use("Agg")  # headless backend for Streamlit Cloud
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    plt = None
    HAS_MPL = False

HAS_PLOTLY = False
try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except Exception:
    go = None
    HAS_PLOTLY = False

# ----------------------------- Data Types -----------------------------
@dataclass
class IESData:
    name: str
    v_angles: np.ndarray  # degrees, shape (Nv,)
    h_angles: np.ndarray  # degrees, shape (Nh,)
    candela: np.ndarray   # cd, shape (Nh, Nv). Order: for each H, all V
    multiplier: float
    photometric_type: int  # 1=C, 2=B, 3=A (we assume C)
    units_type: int        # 1=feet, 2=meters
    dimensions: Tuple[float, float, float]  # W, L, H in given units
    lumens_per_lamp: float
    num_lamps: int
    input_watts: Optional[float]

# ----------------------------- IES Parser -----------------------------
def _parse_float_stream(lines: List[str], start_idx: int):
    vals: List[float] = []
    i = start_idx
    while i < len(lines):
        ln = lines[i].strip()
        if ln == "":
            i += 1
            continue
        parts = ln.replace(",", " ").split()
        for p in parts:
            try:
                vals.append(float(p))
            except Exception:
                pass
        i += 1
        if len(vals) >= 500000:
            break
    return vals, i


def parse_ies_bytes(b: bytes, name: str) -> IESData:
    text = b.decode("latin-1", errors="ignore")
    lines = text.splitlines()  # robust across CR/LF

    tilt_idx = None
    for idx, ln in enumerate(lines):
        if ln.upper().startswith("TILT="):
            tilt_idx = idx
            break
    if tilt_idx is None:
        raise ValueError("Invalid IES: missing TILT line")

    floats, _ = _parse_float_stream(lines, tilt_idx + 1)
    if len(floats) < 10:
        raise ValueError("Invalid IES: insufficient header numbers")

    num_lamps = int(round(floats[0]))
    lumens_per_lamp = floats[1]
    multiplier = floats[2]
    n_v = int(round(floats[3]))
    n_h = int(round(floats[4]))
    photometric_type = int(round(floats[5]))
    units_type = int(round(floats[6]))
    dim_w, dim_l, dim_h = floats[7], floats[8], floats[9]
    input_watts = floats[12] if len(floats) > 12 else None

    vals, _ = _parse_float_stream(lines, tilt_idx + 1)
    header_len = 13 if len(vals) >= 13 else 10
    offset = header_len
    v_angles = np.array(vals[offset: offset + n_v], dtype=float)
    offset += n_v
    h_angles = np.array(vals[offset: offset + n_h], dtype=float)
    offset += n_h
    cds = np.array(vals[offset: offset + n_v * n_h], dtype=float)
    if cds.size < n_v * n_h:
        raise ValueError("Invalid IES: not enough candela data")
    candela = cds.reshape((n_h, n_v)) * float(multiplier)

    return IESData(
        name=name,
        v_angles=v_angles,
        h_angles=h_angles,
        candela=candela,
        multiplier=float(multiplier),
        photometric_type=int(photometric_type),
        units_type=int(units_type),
        dimensions=(float(dim_w), float(dim_l), float(dim_h)),
        lumens_per_lamp=float(lumens_per_lamp),
        num_lamps=int(num_lamps),
        input_watts=None if input_watts is None else float(input_watts),
    )

# ----------------------------- Photometric Utilities -----------------------------
def find_peak(ies: IESData) -> Tuple[int, int]:
    idx = np.unravel_index(np.argmax(ies.candela), ies.candela.shape)
    return int(idx[0]), int(idx[1])


def angle_at_threshold(v_angles: np.ndarray, cd: np.ndarray, center_idx: int, frac: float):
    peak = cd[center_idx]
    thr = peak * frac
    left = None
    for i in range(center_idx, 0, -1):
        if cd[i] >= thr and cd[i - 1] < thr:
            t = (thr - cd[i - 1]) / (cd[i] - cd[i - 1] + 1e-9)
            left = v_angles[i - 1] + t * (v_angles[i] - v_angles[i - 1])
            break
    right = None
    for i in range(center_idx, len(v_angles) - 1):
        if cd[i] >= thr and cd[i + 1] < thr:
            t = (thr - cd[i + 1]) / (cd[i] - cd[i + 1] + 1e-9)
            right = v_angles[i + 1] + t * (v_angles[i] - v_angles[i + 1])
            break
    return left, right


def beam_field_angles(ies: IESData):
    h_idx, v_idx = find_peak(ies)
    v = ies.v_angles
    cd = ies.candela[h_idx, :]
    left50, right50 = angle_at_threshold(v, cd, v_idx, 0.5)
    left10, right10 = angle_at_threshold(v, cd, v_idx, 0.1)
    beam = abs(right50 - left50) if left50 is not None and right50 is not None else None
    field = abs(right10 - left10) if left10 is not None and right10 is not None else None
    return beam, field


def candela_interp(ies: IESData, theta: float, cdeg: float) -> float:
    v = ies.v_angles
    h = ies.h_angles
    cd = ies.candela

    theta = float(np.clip(theta, v.min(), v.max()))
    c = cdeg % 360.0

    vi = np.searchsorted(v, theta)
    v0 = max(0, min(len(v) - 2, vi - 1))
    v1 = v0 + 1
    tv = 0.0 if v[v1] == v[v0] else (theta - v[v0]) / (v[v1] - v[v0])

    if h[0] == 0 and h[-1] >= 360:
        h_ext = np.concatenate([h, h[:1] + 360])
        cd_ext = np.vstack([cd, cd[:1, :]])
    else:
        h_ext = h
        cd_ext = cd

    hi = np.searchsorted(h_ext, c)
    h0 = max(0, min(len(h_ext) - 2, hi - 1))
    h1 = h0 + 1
    th = 0.0 if h_ext[h1] == h_ext[h0] else (c - h_ext[h0]) / (h_ext[h1] - h_ext[h0])

    c00 = cd_ext[h0, v0]
    c01 = cd_ext[h0, v1]
    c10 = cd_ext[h1, v0]
    c11 = cd_ext[h1, v1]

    c0 = c00 * (1 - tv) + c01 * tv
    c1 = c10 * (1 - tv) + c11 * tv
    return float(c0 * (1 - th) + c1 * th)

# ----------------------------- Illuminance Map -----------------------------
def iso_lux_plane(ies: IESData, mount_height: float, grid_w: float, grid_d: float, res: int = 200, units: str = "m"):
    if units == "ft":
        ft_to_m = 0.3048
        grid_w *= ft_to_m
        grid_d *= ft_to_m
        mount_height *= ft_to_m

    x = np.linspace(-grid_w / 2, grid_w / 2, res)
    y = np.linspace(-grid_d / 2, grid_d / 2, res)
    X, Y = np.meshgrid(x, y)

    H = float(mount_height)
    r = np.sqrt(X**2 + Y**2)
    d = np.sqrt(H**2 + r**2) + 1e-9
    theta = np.degrees(np.arctan2(r, H))
    C = (np.degrees(np.arctan2(Y, X)) + 360.0) % 360.0

    # Compute E with loops (simple, ~40k points at res=200)
    E = np.zeros_like(X, dtype=float)
    for i in range(res):
        for j in range(res):
            I = candela_interp(ies, float(theta[i, j]), float(C[i, j]))
            E[i, j] = I * (H / d[i, j]) / (d[i, j] ** 2)
    return X, Y, E

# ----------------------------- Plot Helpers -----------------------------
def render_heatmap(X, Y, E, units: str, title: str, zmin: Optional[float], zmax: Optional[float]):
    if HAS_MPL:
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        im = ax.imshow(
            E,
            extent=[X.min(), X.max(), Y.min(), Y.max()],
            origin='lower',
            vmin=zmin if zmin is not None else None,
            vmax=zmax if zmax is not None else None
        )
        ax.set_xlabel(f"x ({units})")
        ax.set_ylabel(f"y ({units})")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label="E (lux)")
        return ("mpl", fig)
    elif HAS_PLOTLY:
        fig = go.Figure(data=go.Heatmap(
            z=E,
            x=np.linspace(X.min(), X.max(), E.shape[1]),
            y=np.linspace(Y.min(), Y.max(), E.shape[0]),
            colorbar=dict(title='E (lux)'),
            zmin=zmin if zmin is not None else None,
            zmax=zmax if zmax is not None else None,
        ))
        fig.update_layout(title=title, xaxis_title=f"x ({units})", yaxis_title=f"y ({units})")
        return ("plotly", fig)
    else:
        st.error("Neither Matplotlib nor Plotly is available. Add one to requirements.txt.")
        return ("none", None)

def render_polar_plot(ies_list: List[IESData], csel: int):
    if HAS_MPL:
        fig = plt.figure(figsize=(4, 4))
        ax = plt.subplot(111, projection='polar')
        for ies in ies_list:
            hi = int(np.argmin(np.abs(ies.h_angles - csel)))
            theta = np.radians(ies.v_angles)
            r = ies.candela[hi, :]
            ax.plot(theta, r, label=ies.name)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_thetamin(0)
        ax.set_thetamax(180)
        ax.set_title(f"C = {csel}°")
        ax.legend(fontsize=7, loc='upper right', bbox_to_anchor=(1.3, 1.0))
        return ("mpl", fig)
    elif HAS_PLOTLY:
        fig = go.Figure()
        for ies in ies_list:
            hi = int(np.argmin(np.abs(ies.h_angles - csel)))
            theta = ies.v_angles
            r = ies.candela[hi, :]
            fig.add_trace(go.Scatterpolar(theta=theta, r=r, mode='lines', name=ies.name))
        fig.update_layout(title=f"C = {csel}°",
                          polar=dict(radialaxis=dict(title='cd'),
                                     angularaxis=dict(direction='clockwise', rotation=90)))
        return ("plotly", fig)
    else:
        st.error("Neither Matplotlib nor Plotly is available. Add one to requirements.txt.")
        return ("none", None)

# ----------------------------- Streamlit UI -----------------------------
st.set_page_config(page_title="Quick Photometric Composer", page_icon="💡", layout="wide")
st.title("Quick Photometric Composer")
st.caption("Drop IES files, compare beams, and preview iso-lux on a plane. (MVP — visual aid, not a full lighting calc.)")

uploaded = st.file_uploader("Upload one or more IES files", type=["ies"], accept_multiple_files=True)
if not uploaded:
    st.info("Upload IES files to get started.")
    st.stop()

ies_list: List[IESData] = []
errors: List[str] = []
for f in uploaded:
    try:
        ies = parse_ies_bytes(f.read(), name=f.name)
        ies_list.append(ies)
    except Exception as e:
        errors.append(f"{f.name}: {e}")

if errors:
    st.warning("\n".join(errors))
if not ies_list:
    st.error("No valid IES files parsed.")
    st.stop()

st.sidebar.header("Target Plane & View")
units = st.sidebar.selectbox("Units", ["m", "ft"], index=0, help="Input units for mounting height and grid size.")
height = st.sidebar.number_input("Mounting height", min_value=0.1, value=3.0, step=0.1)
width = st.sidebar.number_input("Grid width", min_value=0.5, value=6.0, step=0.1)
depth = st.sidebar.number_input("Grid depth", min_value=0.5, value=6.0, step=0.1)
res = st.sidebar.slider("Resolution (px)", min_value=80, max_value=240, value=160, step=20)

# Heatmap scale controls (shared by all presets)
st.sidebar.header("Heatmap Scale (lux)")
scale_mode = st.sidebar.radio("Mode", ["Auto (global min–max)", "Manual"], index=0)
zmin = zmax = None
if scale_mode == "Manual":
    zmin = st.sidebar.number_input("Min (lux)", min_value=0.0, value=0.0, step=1.0)
    zmax = st.sidebar.number_input("Max (lux)", min_value=0.0, value=500.0, step=1.0)
    if zmax <= zmin:
        st.sidebar.warning("Max must be greater than Min. Adjusting automatically.")
        zmax = zmin + 1.0

# Polar plot C-planes
st.sidebar.header("Polar Plot C-planes")
all_c = np.unique(np.concatenate([ies.h_angles for ies in ies_list]))
def_s = [0, 45, 90, 135]
sel_c = st.sidebar.multiselect("C-planes (deg)", options=[int(x) for x in all_c], default=[c for c in def_s if c in all_c])
if not sel_c:
    sel_c = [int(all_c[0])]

# Throw Calculator
st.sidebar.header("Throw Calculator")
ill_units = st.sidebar.selectbox("Illuminance units", ["lux", "fc"], index=0)
E_target = st.sidebar.number_input("Target center E", min_value=0.1, value=200.0, step=10.0)

# ----------------------------- Beam/Field & Throw Table -----------------------------
cols = st.columns((1.2, 1, 1))
with cols[0]:
    st.subheader("Beam / Field angles")
    rows = []
    for ies in ies_list:
        beam, field = beam_field_angles(ies)
        rows.append((ies.name, f"{beam:.1f}°" if beam else "—", f"{field:.1f}°" if field else "—"))
    st.dataframe({"IES": [r[0] for r in rows], "Beam (50%)": [r[1] for r in rows], "Field (10%)": [r[2] for r in rows]}, use_container_width=True)

with cols[1]:
    st.subheader("Center Intensity")
    ci_rows = []
    for ies in ies_list:
        v0_idx = int(np.argmin(np.abs(ies.v_angles - 0)))
        I0 = float(np.max(ies.candela[:, v0_idx]))
        ci_rows.append((ies.name, I0))
    st.dataframe({"IES": [r[0] for r in ci_rows], "I(0°) cd": [f"{r[1]:,.0f}" for r in ci_rows]}, use_container_width=True)

with cols[2]:
    st.subheader("Throw for Target E")
    throw_rows = []
    E_lux = E_target if ill_units == "lux" else E_target * 10.76391
    for name, I0 in [(r[0], float(r[1])) for r in ci_rows]:
        if I0 <= 0:
            d_m = float('nan')
        else:
            d_m = math.sqrt(I0 / E_lux)
        if units == "ft":
            d_disp = d_m / 0.3048
            throw_rows.append((name, f"{d_disp:.2f} ft"))
        else:
            throw_rows.append((name, f"{d_m:.2f} m"))
    st.dataframe({"IES": [r[0] for r in throw_rows], f"Distance for {E_target} {ill_units}": [r[1] for r in throw_rows]}, use_container_width=True)

# ----------------------------- Polar Plots -----------------------------
st.subheader("Polar candela (selected C-planes)")
pp_cols = st.columns(len(sel_c))
for idx, csel in enumerate(sel_c):
    kind, fig = render_polar_plot(ies_list, csel)
    if kind == "mpl":
        pp_cols[idx].pyplot(fig)
    elif kind == "plotly":
        pp_cols[idx].plotly_chart(fig, use_container_width=True)

# ----------------------------- Iso-lux Heatmaps (4 presets) -----------------------------
st.subheader("Iso-lux plane — 4 presets (shared scale)")

# Select fixtures for presets A/B/C/D
preset_cols = st.columns(4)
preset_names = ["A", "B", "C", "D"]
preset_selections = []
for idx, label in enumerate(preset_names):
    with preset_cols[idx]:
        st.markdown(f"**Preset {label}**")
        sel = st.selectbox(f"Fixture {label}", [ies.name for ies in ies_list], key=f"preset_{label}")
        preset_selections.append(sel)

# Compute E maps
maps = []
for sel in preset_selections:
    ies_sel = next(ies for ies in ies_list if ies.name == sel)
    X, Y, E = iso_lux_plane(ies_sel, mount_height=height, grid_w=width, grid_d=depth, res=res, units=units)
    maps.append((sel, X, Y, E))

# Determine shared zmin/zmax if Auto mode
if scale_mode == "Auto (global min–max)":
    all_vals = np.concatenate([m[3].ravel() for m in maps])
    zmin_auto = float(np.nanmin(all_vals))
    zmax_auto = float(np.nanmax(all_vals))
    zmin_use, zmax_use = zmin_auto, zmax_auto
else:
    zmin_use, zmax_use = zmin, zmax

# Render 2x2 grid
grid_cols_top = st.columns(2)
grid_cols_bot = st.columns(2)
grid_positions = [grid_cols_top[0], grid_cols_top[1], grid_cols_bot[0], grid_cols_bot[1]]

for (sel, X, Y, E), container in zip(maps, grid_positions):
    with container:
        kind, fig = render_heatmap(X, Y, E, units, sel, zmin_use, zmax_use)
        if kind == "mpl":
            st.pyplot(fig)
        elif kind == "plotly":
            st.plotly_chart(fig, use_container_width=True)

# ----------------------------- Beam/Field diameter helper -----------------------------
st.subheader("Beam/Field diameter at distance")
cold1, cold2, cold3 = st.columns(3)
with cold1:
    dist_default = 10.0 if units == 'ft' else 3.0
    dist = st.number_input(f"Distance ({units})", min_value=0.1, value=dist_default, step=0.1)
with cold2:
    pick_name = st.selectbox("Fixture", [ies.name for ies in ies_list], key="diam_name")
    pick = next(ies for ies in ies_list if ies.name == pick_name)
with cold3:
    b_angle, f_angle = beam_field_angles(pick)

if b_angle is None and f_angle is None:
    st.info("Beam/field angles unavailable for this file (couldn't find crossings).")
else:
    rows = []
    for label, ang in [("Beam", b_angle), ("Field", f_angle)]:
        if ang is None:
            rows.append((label, "—"))
        else:
            diam = 2.0 * dist * math.tan(math.radians(ang / 2.0))
            rows.append((label, f"{diam:.2f} {units}"))
    st.table({"Angle type": [r[0] for r in rows], "Diameter": [r[1] for r in rows]})

# ----------------------------- Notes -----------------------------
st.caption(
    "Notes: Assumes Type C photometry, TILT=NONE, and a horizontal target plane below the luminaire. "
    "Heatmap uses E=I(θ,C)*cos(θ)/d² with bilinear interpolation in the IES table. Results are approximate."
)
