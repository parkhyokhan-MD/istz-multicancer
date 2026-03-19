# =========================================
# FRAME 2.1 Figure 2 final
# improved overlay + legends
# GBM_3 / PDAC_P5  (4 panels)
# =========================================

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter
import scanpy as sc

BASE_DIR = Path("/content/drive/MyDrive/ISTZ_package")
DATA_DIR = BASE_DIR / "data" / "processed_h5ad"
FIG_DIR  = BASE_DIR / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = {
    "GBM_3": ["GBM_3", "GBM3"],
    "PDAC_P5": ["PDAC_P5", "PDACP5", "PDAC-P5"],
}

C_FIXED = ["CD8A", "CD8B", "NKG7", "PRF1", "GZMB", "IFNG"]
B_FIXED = ["COL1A1", "COL1A2", "COL3A1", "FN1", "LUM", "DCN"]

SIGMA = 0.8

# -----------------------------
# visual tuning
# -----------------------------
TISSUE_ALPHA = 0.50   # 조직 더 잘 보이게
DOMAIN_SIZE = 14
INTERFACE_SIZE = 20
TRANSITION_SIZE = 18

CYTO_ALPHA = 0.40
STROMA_ALPHA = 0.25
TRANSITION_ALPHA = 0.45
INTERFACE_ALPHA = 0.95

CYTO_COLOR = "crimson"
STROMA_COLOR = "royalblue"
TRANSITION_COLOR = "deepskyblue"
INTERFACE_COLOR = "black"

# -----------------------------
# utility
# -----------------------------
def qscale(x, q_low=0.05, q_high=0.95, eps=1e-9):
    x = np.asarray(x, dtype=float).reshape(-1)
    lo = np.nanquantile(x, q_low)
    hi = np.nanquantile(x, q_high)
    if hi - lo < eps:
        return np.zeros_like(x)
    x = np.clip(x, lo, hi)
    return (x - lo) / (hi - lo + eps)

def find_sample_h5ad(name, patterns):
    hits = []
    for p in [name] + patterns:
        hits += list(DATA_DIR.glob(f"*{p}*.h5ad"))
        hits += list(DATA_DIR.rglob(f"*{p}*.h5ad"))
    uniq = list({str(p.resolve()): p for p in hits}.values())
    if len(uniq) == 0:
        raise FileNotFoundError(f"sample not found: {name}")
    if len(uniq) > 1:
        print(f"[warn] multiple candidates for {name}:")
        for p in uniq:
            print(" -", p.name)
    return uniq[0]

def mean_program_score(adata, genes):
    present = [g for g in genes if g in adata.var_names]
    if len(present) == 0:
        raise ValueError(f"program genes not found: {genes}")
    X = adata[:, present].X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    return np.asarray(X.mean(axis=1)).reshape(-1), present

def find_coord(obs):
    for a, b in [("array_col", "array_row"), ("x_coord", "y_coord"), ("x", "y"), ("col", "row")]:
        if a in obs.columns and b in obs.columns:
            return a, b
    raise ValueError(f"coord columns not found: {list(obs.columns)[:40]}")

def build_grid(obs, val, xcol, ycol, fill_value=np.nan):
    val = np.asarray(val, dtype=float).reshape(-1)

    x_raw = pd.to_numeric(obs[xcol], errors="coerce").to_numpy()
    y_raw = pd.to_numeric(obs[ycol], errors="coerce").to_numpy()

    valid = np.isfinite(x_raw) & np.isfinite(y_raw) & np.isfinite(val)
    x = x_raw[valid].astype(int)
    y = y_raw[valid].astype(int)
    v = val[valid]

    xs = np.sort(np.unique(x))
    ys = np.sort(np.unique(y))
    xi = {xx: i for i, xx in enumerate(xs)}
    yi = {yy: i for i, yy in enumerate(ys)}

    grid = np.full((len(ys), len(xs)), fill_value, dtype=float)
    gx = np.array([xi[xx] for xx in x], dtype=int)
    gy = np.array([yi[yy] for yy in y], dtype=int)
    grid[gy, gx] = v
    return grid, xi, yi

def gaussian_smooth_nan(A, sigma=0.8):
    A = np.asarray(A, dtype=float)
    valid = np.isfinite(A).astype(float)
    data = np.nan_to_num(A, nan=0.0)

    smooth_data = gaussian_filter(data, sigma=sigma)
    smooth_valid = gaussian_filter(valid, sigma=sigma)

    out = smooth_data / np.maximum(smooth_valid, 1e-9)
    out[smooth_valid < 1e-6] = np.nan
    return out

def gradient_mag(A):
    arr = np.nan_to_num(A, nan=0.0)
    gy, gx = np.gradient(arr)
    g = np.sqrt(gx**2 + gy**2)
    g[np.isnan(A)] = np.nan
    return g

def mask_to_points(mask_grid, obs, xcol, ycol, xi, yi):
    x_raw = pd.to_numeric(obs[xcol], errors="coerce").to_numpy()
    y_raw = pd.to_numeric(obs[ycol], errors="coerce").to_numpy()

    out = np.zeros(len(obs), dtype=bool)
    valid = np.isfinite(x_raw) & np.isfinite(y_raw)

    x = x_raw[valid].astype(int)
    y = y_raw[valid].astype(int)

    keep = np.array([(xx in xi) and (yy in yi) for xx, yy in zip(x, y)], dtype=bool)
    idx_valid = np.where(valid)[0][keep]

    gx = np.array([xi[xx] for xx in x[keep]], dtype=int)
    gy = np.array([yi[yy] for yy in y[keep]], dtype=int)

    out[idx_valid] = mask_grid[gy, gx]
    return out

def get_tissue_overlay_info(adata):
    try:
        if "spatial" not in adata.uns:
            return None
        if "spatial" not in adata.obsm:
            return None

        lib = list(adata.uns["spatial"].keys())[0]
        block = adata.uns["spatial"][lib]
        images = block.get("images", {})
        scalefactors = block.get("scalefactors", {})

        if "hires" in images:
            img = np.asarray(images["hires"])
            sf = float(scalefactors.get("tissue_hires_scalef", 1.0))
        elif "lowres" in images:
            img = np.asarray(images["lowres"])
            sf = float(scalefactors.get("tissue_lowres_scalef", 1.0))
        else:
            return None

        spatial = np.asarray(adata.obsm["spatial"], dtype=float)
        px = spatial[:, 0] * sf
        py = spatial[:, 1] * sf

        return {"img": img, "px": px, "py": py}
    except Exception as e:
        print("[warn] tissue overlay failed:", e)
        return None

# -----------------------------
# core map computation
# -----------------------------
def compute_maps(adata):
    adata = adata.copy()
    adata.var_names_make_unique()

    obs = adata.obs.copy()
    xcol, ycol = find_coord(obs)

    C, C_present = mean_program_score(adata, C_FIXED)
    B, B_present = mean_program_score(adata, B_FIXED)

    C = qscale(C)
    B = qscale(B)
    R = C - B

    Cg, xi, yi = build_grid(obs, C, xcol, ycol)
    Bg, _, _ = build_grid(obs, B, xcol, ycol)
    Rg, _, _ = build_grid(obs, R, xcol, ycol)

    Cs = gaussian_smooth_nan(Cg, SIGMA)
    Bs = gaussian_smooth_nan(Bg, SIGMA)
    Rs = gaussian_smooth_nan(Rg, SIGMA)

    G = gradient_mag(Rs)
    absR = np.abs(Rs)

    r_small = np.nanquantile(absR[np.isfinite(absR)], 0.20)
    g_high = np.nanquantile(G[np.isfinite(G)], 0.80)

    cytotoxic = (Rs > 0)
    stromal = (Rs < 0)
    interface = (absR < r_small) & (G > g_high)
    transition = (absR < r_small)

    return dict(
        obs=obs,
        xcol=xcol,
        ycol=ycol,
        xi=xi,
        yi=yi,
        cytotoxic=cytotoxic,
        stromal=stromal,
        interface=interface,
        transition=transition,
        C_present=C_present,
        B_present=B_present,
        r_small=r_small,
        g_high=g_high,
    )

# -----------------------------
# legends
# -----------------------------
def add_domain_legend(ax):
    handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=CYTO_COLOR,
               markersize=7, label='Cytotoxic-dominant'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=STROMA_COLOR,
               markersize=7, label='Stromal-dominant'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=INTERFACE_COLOR,
               markersize=7, label='Interface'),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.9, fontsize=8)

def add_transition_legend(ax):
    handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=TRANSITION_COLOR,
               alpha=0.8, markersize=7, label='Transition region'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=INTERFACE_COLOR,
               markersize=7, label='Interface'),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.9, fontsize=8)

# -----------------------------
# plotting
# -----------------------------
def plot_panel(ax, adata, m, sample, mode):
    obs = m["obs"]
    xcol, ycol = m["xcol"], m["ycol"]
    xi, yi = m["xi"], m["yi"]

    cyto = mask_to_points(m["cytotoxic"], obs, xcol, ycol, xi, yi)
    strom = mask_to_points(m["stromal"], obs, xcol, ycol, xi, yi)
    inter = mask_to_points(m["interface"], obs, xcol, ycol, xi, yi)
    tran = mask_to_points(m["transition"], obs, xcol, ycol, xi, yi)

    overlay = get_tissue_overlay_info(adata)

    if overlay is not None:
        img = overlay["img"]
        x = overlay["px"]
        y = overlay["py"]

        ax.imshow(img, origin="upper", alpha=TISSUE_ALPHA)
        ax.set_xlim(0, img.shape[1])
        ax.set_ylim(img.shape[0], 0)
    else:
        x = pd.to_numeric(obs[xcol], errors="coerce").to_numpy()
        y = pd.to_numeric(obs[ycol], errors="coerce").to_numpy()
        ax.invert_yaxis()

    valid = np.isfinite(x) & np.isfinite(y)

    if mode == "domain":
        # stromal 먼저, cytotoxic 나중
        ax.scatter(
            x[valid & strom], y[valid & strom],
            s=DOMAIN_SIZE, c=STROMA_COLOR, alpha=STROMA_ALPHA, linewidths=0
        )
        ax.scatter(
            x[valid & cyto], y[valid & cyto],
            s=DOMAIN_SIZE, c=CYTO_COLOR, alpha=CYTO_ALPHA, linewidths=0
        )
        if np.any(inter):
            ax.scatter(
                x[valid & inter], y[valid & inter],
                s=INTERFACE_SIZE, c=INTERFACE_COLOR, alpha=INTERFACE_ALPHA, linewidths=0
            )
        ax.set_title(f"{sample}\nDomain structure", fontsize=11)
        add_domain_legend(ax)

    else:
        ax.scatter(x[valid], y[valid], s=4, c="white", alpha=0.15, linewidths=0)
        if np.any(tran):
            ax.scatter(
                x[valid & tran], y[valid & tran],
                s=TRANSITION_SIZE, c=TRANSITION_COLOR, alpha=TRANSITION_ALPHA, linewidths=0
            )
        if np.any(inter):
            ax.scatter(
                x[valid & inter], y[valid & inter],
                s=INTERFACE_SIZE, c=INTERFACE_COLOR, alpha=INTERFACE_ALPHA, linewidths=0
            )
        ax.set_title(f"{sample}\nTransition structure", fontsize=11)
        add_transition_legend(ax)

    ax.set_aspect("equal")
    ax.axis("off")

# -----------------------------
# load and run
# -----------------------------
maps = {}
adatas = {}

for s, p in TARGETS.items():
    path = find_sample_h5ad(s, p)
    print("[loading]", path)
    ad = sc.read_h5ad(path)
    adatas[s] = ad
    maps[s] = compute_maps(ad)

    print("  C genes:", maps[s]["C_present"])
    print("  B genes:", maps[s]["B_present"])
    print("  |R| small threshold:", round(float(maps[s]["r_small"]), 4))
    print("  grad high threshold:", round(float(maps[s]["g_high"]), 4))

    ov = get_tissue_overlay_info(ad)
    print("  tissue overlay:", "yes" if ov is not None else "no")
    print()

fig, axs = plt.subplots(2, 2, figsize=(11, 10), dpi=150, constrained_layout=True)

samples = list(TARGETS.keys())

plot_panel(axs[0, 0], adatas[samples[0]], maps[samples[0]], samples[0], "domain")
plot_panel(axs[0, 1], adatas[samples[0]], maps[samples[0]], samples[0], "transition")
plot_panel(axs[1, 0], adatas[samples[1]], maps[samples[1]], samples[1], "domain")
plot_panel(axs[1, 1], adatas[samples[1]], maps[samples[1]], samples[1], "transition")

out_png = FIG_DIR / "Figure2_FRAME21_final_soft_domain.png"
out_pdf = FIG_DIR / "Figure2_FRAME21_final_soft_domain.pdf"

fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
plt.show()

print("[saved]", out_png)
print("[saved]", out_pdf)