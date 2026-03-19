from istz_qc_block import prepare_program_expr_and_qc
import os
import glob
import warnings
from typing import Dict, List, Tuple, Optional, Union

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad

from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.stats import pearsonr, linregress


# =========================================================
# CIF2.0 Stable Production Engine
# - Geometry: CIF1.1-compatible
# - Physics : A2.0-compatible
# Author: Hyokan Park
# Date: 2026-03-10
# =========================================================

EPS = 1e-9
SIGMA = 0.8
SEED_Q = 0.80
GRAD_Q = 0.60
TOPK = 6

C0 = "CD8A"
B0 = "COL1A1"

C_FIXED = ["CD8A", "CD8B", "NKG7", "PRF1", "GZMB", "IFNG"]
B_FIXED = ["COL1A1", "COL1A2", "COL3A1", "FN1", "LUM", "DCN"]

C_CANDIDATES = ["CD8A", "CD8B", "NKG7", "PRF1", "GZMB", "IFNG", "GNLY", "CCL5", "CTSW", "TRAC"]
B_CANDIDATES = ["COL1A1", "COL1A2", "COL3A1", "FN1", "LUM", "DCN", "POSTN", "ACTA2", "TAGLN", "FAP", "THY1"]


# =========================================================
# 1. Name / path utilities
# =========================================================

def infer_cancer_from_name(name: str) -> str:
    low = str(name).lower()

    # common study / TCGA aliases
    if any(k in low for k in ["breast", "brca"]):
        return "Breast"

    if any(k in low for k in ["crc", "colon", "colorectal", "coad", "read"]):
        return "CRC"

    if any(k in low for k in ["lung", "luad", "lusc", "nsclc"]):
        return "Lung"

    if any(k in low for k in ["pdac", "pancre", "paad"]):
        return "PDAC"

    if any(k in low for k in ["ovary", "ovarian", "ov"]):
        return "Ovary"

    if any(k in low for k in ["gbm", "glioblastoma", "glio"]):
        return "GBM"

    return "unknown"


def infer_sample_name(path: str) -> str:
    """
    Stable sample naming:
    - if .h5ad filename is generic (e.g. clean_unique.h5ad), use parent folder name
    - if visium folder, use folder name
    """
    p = os.path.normpath(path)

    if os.path.isdir(p):
        return os.path.basename(p)

    base = os.path.basename(p)
    stem = os.path.splitext(base)[0]

    generic = {"clean_unique", "adata", "sample", "filtered", "processed"}
    if stem.lower() in generic:
        return os.path.basename(os.path.dirname(p))

    return stem


def looks_like_visium_folder(path: str) -> bool:
    if not os.path.isdir(path):
        return False

    matrix_h5 = os.path.join(path, "filtered_feature_bc_matrix.h5")
    matrix_dir = os.path.join(path, "filtered_feature_bc_matrix")
    spatial_dir = os.path.join(path, "spatial")

    return os.path.exists(spatial_dir) and (os.path.exists(matrix_h5) or os.path.exists(matrix_dir))


def discover_h5ad_files(root: str) -> List[str]:
    return sorted(glob.glob(os.path.join(root, "**", "*.h5ad"), recursive=True))


def discover_visium_folders(root: str) -> List[str]:
    out = []
    for dp, dn, fn in os.walk(root):
        if looks_like_visium_folder(dp):
            out.append(dp)
    return sorted(list(set(out)))


# =========================================================
# 2. Loading
# =========================================================

def load_any(path: str) -> ad.AnnData:
    """
    Supported inputs:
    - .h5ad
    - 10x Visium folder with filtered_feature_bc_matrix.h5
    - 10x Visium folder with filtered_feature_bc_matrix/ directory
    """
    import json

    if os.path.isfile(path) and path.endswith(".h5ad"):
        a = sc.read_h5ad(path)

    elif looks_like_visium_folder(path):
        matrix_h5 = os.path.join(path, "filtered_feature_bc_matrix.h5")
        matrix_dir = os.path.join(path, "filtered_feature_bc_matrix")
        spatial_dir = os.path.join(path, "spatial")

        if os.path.exists(matrix_h5):
            a = sc.read_visium(path)

        elif os.path.exists(matrix_dir):
            a = sc.read_10x_mtx(
                matrix_dir,
                var_names="gene_symbols",
                make_unique=True
            )

            pos1 = os.path.join(spatial_dir, "tissue_positions.csv")
            pos2 = os.path.join(spatial_dir, "tissue_positions_list.csv")

            if os.path.exists(pos1):
                pos = pd.read_csv(pos1)
                if "barcode" not in pos.columns:
                    pos.columns = [
                        "barcode",
                        "in_tissue",
                        "array_row",
                        "array_col",
                        "pxl_row_in_fullres",
                        "pxl_col_in_fullres",
                    ]
            elif os.path.exists(pos2):
                pos = pd.read_csv(pos2, header=None)
                pos.columns = [
                    "barcode",
                    "in_tissue",
                    "array_row",
                    "array_col",
                    "pxl_row_in_fullres",
                    "pxl_col_in_fullres",
                ]
            else:
                raise FileNotFoundError(f"No tissue_positions file found in {spatial_dir}")

            pos["barcode"] = pos["barcode"].astype(str)
            pos = pos.set_index("barcode")

            common = a.obs_names.intersection(pos.index)
            if len(common) == 0:
                raise ValueError(f"No overlapping barcodes between matrix and spatial in {path}")

            a = a[common].copy()
            pos = pos.loc[common].copy()

            a.obs["in_tissue"] = pos["in_tissue"].astype(int).values
            a.obs["array_row"] = pos["array_row"].astype(int).values
            a.obs["array_col"] = pos["array_col"].astype(int).values

            a.obsm["spatial"] = pos[
                ["pxl_col_in_fullres", "pxl_row_in_fullres"]
            ].to_numpy()

            sf = os.path.join(spatial_dir, "scalefactors_json.json")
            if os.path.exists(sf):
                with open(sf, "r") as f:
                    scalefactors = json.load(f)
            else:
                scalefactors = {}

            lib = os.path.basename(os.path.normpath(path))
            a.uns["spatial"] = {
                lib: {
                    "images": {},
                    "scalefactors": scalefactors,
                    "metadata": {},
                }
            }

        else:
            raise ValueError(f"Unsupported Visium structure: {path}")

    else:
        raise ValueError(f"Unsupported input path: {path}")

    a.var_names_make_unique()
    return a


# =========================================================
# 3. Preprocessing
# =========================================================

def preprocess_adata(
    adata: ad.AnnData,
    min_genes_per_spot: int = 200,
    gene_min_spots: int = 10,
    use_in_tissue: bool = True,
    target_sum: float = 1e4,
) -> ad.AnnData:
    a = adata.copy()
    a.var_names_make_unique()

    # Tissue filtering
    if use_in_tissue and "in_tissue" in a.obs.columns:
        before = a.n_obs
        a = a[a.obs["in_tissue"].astype(int) == 1].copy()
        if a.n_obs == 0:
            raise ValueError(f"in_tissue filtering removed all spots (before={before})")

    # Spot QC
    if "n_genes_by_counts" in a.obs.columns:
        detected = np.asarray(a.obs["n_genes_by_counts"]).astype(float)
    else:
        X = a.X
        if hasattr(X, "toarray"):
            detected = np.asarray((X > 0).sum(axis=1)).ravel()
        else:
            detected = np.asarray((X > 0).sum(axis=1)).ravel()
        a.obs["n_genes_by_counts"] = detected

    before = a.n_obs
    a = a[a.obs["n_genes_by_counts"] > min_genes_per_spot].copy()
    if a.n_obs == 0:
        raise ValueError(
            f"Spot QC removed all spots: threshold n_genes_by_counts>{min_genes_per_spot}, before={before}"
        )

    # Gene filtering
    sc.pp.filter_genes(a, min_cells=gene_min_spots)
    if a.n_vars == 0:
        raise ValueError(f"Gene filtering removed all genes: min_cells={gene_min_spots}")

    # Normalize
    sc.pp.normalize_total(a, target_sum=target_sum)
    sc.pp.log1p(a)

    return a


# =========================================================
# 4. Basic utilities
# =========================================================

def _dense_vector(a: ad.AnnData, gene: str) -> Optional[np.ndarray]:
    if gene not in a.var_names:
        return None
    x = a[:, gene].X
    if hasattr(x, "toarray"):
        x = x.toarray().ravel()
    else:
        x = np.asarray(x).ravel()
    return x.astype(float)


def _present_genes(a: ad.AnnData, genes: List[str]) -> List[str]:
    return [g for g in genes if g in a.var_names]


def _variance_rank_genes(a: ad.AnnData, genes: List[str], topk: int = TOPK) -> List[str]:
    present = _present_genes(a, genes)
    if len(present) == 0:
        return []

    vals = []
    for g in present:
        x = _dense_vector(a, g)
        vals.append((g, float(np.nanvar(x))))
    vals.sort(key=lambda z: z[1], reverse=True)
    return [g for g, _ in vals[:topk]]


def _mean_program_score(a: ad.AnnData, genes: List[str]) -> np.ndarray:
    present = _present_genes(a, genes)
    if len(present) == 0:
        return np.zeros(a.n_obs, dtype=float)

    cols = []
    for g in present:
        cols.append(_dense_vector(a, g))
    M = np.vstack(cols)
    return np.nanmean(M, axis=0)


def qscale(x: np.ndarray, qlow: float = 0.05, qhigh: float = 0.95) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo = np.nanquantile(x, qlow)
    hi = np.nanquantile(x, qhigh)

    if not np.isfinite(lo) or not np.isfinite(hi):
        return np.zeros_like(x)

    if hi - lo < EPS:
        return np.zeros_like(x)

    y = (x - lo) / (hi - lo + EPS)
    return np.clip(y, 0.0, 1.0)


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 3 or len(y) < 3:
        return np.nan
    if np.nanstd(x) < EPS or np.nanstd(y) < EPS:
        return np.nan

    return float(pearsonr(x, y)[0])


# =========================================================
# 5. Spatial utilities
# =========================================================

def _get_xy(adata: ad.AnnData) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Priority:
    1) array_row / array_col
    2) obsm['spatial']
    """
    obs = adata.obs

    if "array_row" in obs.columns and "array_col" in obs.columns:
        rr = np.asarray(obs["array_row"]).astype(int)
        cc = np.asarray(obs["array_col"]).astype(int)
        return rr, cc, "array_row/array_col"

    if "spatial" in adata.obsm:
        sp = np.asarray(adata.obsm["spatial"])
        if sp.ndim != 2 or sp.shape[1] < 2:
            raise ValueError("obsm['spatial'] exists but has invalid shape")
        rr = np.round(sp[:, 1]).astype(int)
        cc = np.round(sp[:, 0]).astype(int)
        return rr, cc, "obsm['spatial']"

    raise ValueError("No spatial coordinates found: need array_row/array_col or obsm['spatial']")


def _make_lattice(values: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict]:
    rows = np.asarray(rows).astype(int)
    cols = np.asarray(cols).astype(int)
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        raise ValueError("Cannot make lattice from empty values")

    r0 = rows.min()
    c0 = cols.min()
    rr = rows - r0
    cc = cols - c0

    H = rr.max() + 1
    W = cc.max() + 1

    if H <= 0 or W <= 0:
        raise ValueError(f"Invalid lattice shape H={H}, W={W}")

    grid = np.zeros((H, W), dtype=float)
    mask = np.zeros((H, W), dtype=bool)

    # If multiple spots map to same rounded coordinate, average them
    sum_grid = np.zeros((H, W), dtype=float)
    cnt_grid = np.zeros((H, W), dtype=float)

    for v, r, c in zip(values, rr, cc):
        sum_grid[r, c] += float(v)
        cnt_grid[r, c] += 1.0
        mask[r, c] = True

    grid[mask] = sum_grid[mask] / np.maximum(cnt_grid[mask], 1.0)

    meta = {"r0": int(r0), "c0": int(c0), "H": int(H), "W": int(W)}
    return grid, mask, meta


def _unlattice(grid: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows).astype(int)
    cols = np.asarray(cols).astype(int)

    r0 = rows.min()
    c0 = cols.min()
    rr = rows - r0
    cc = cols - c0

    H, W = grid.shape
    out = np.full(len(rows), np.nan, dtype=float)

    for i, (r, c) in enumerate(zip(rr, cc)):
        if 0 <= r < H and 0 <= c < W:
            out[i] = grid[r, c]

    return out


# =========================================================
# 6. Gene program selection
# =========================================================

def select_gene_programs(
    adata: ad.AnnData,
    mode: str = "semi",
    topk: int = TOPK
) -> Tuple[List[str], List[str], str]:
    mode = mode.lower()
    note = ""

    if mode == "fixed":
        selected_C = _present_genes(adata, C_FIXED)
        selected_B = _present_genes(adata, B_FIXED)
    elif mode == "semi":
        selected_C = _variance_rank_genes(adata, C_CANDIDATES, topk=topk)
        selected_B = _variance_rank_genes(adata, B_CANDIDATES, topk=topk)
    else:
        raise ValueError("mode must be 'fixed' or 'semi'")

    if len(selected_C) == 0 and C0 in adata.var_names:
        selected_C = [C0]
        note += "C_fallback:C0;"

    if len(selected_B) == 0 and B0 in adata.var_names:
        selected_B = [B0]
        note += "B_fallback:B0;"

    # defer hard failure to downstream QC layer


    # selected_C / selected_B may remain empty here

    return selected_C, selected_B, note


# =========================================================
# 7. CIF1.1 geometry
# =========================================================

def build_fields(
    adata: ad.AnnData,
    selected_C: List[str],
    selected_B: List[str],
    sigma: float = SIGMA
) -> Dict[str, np.ndarray]:
    C_raw = _mean_program_score(adata, selected_C)
    B_raw = _mean_program_score(adata, selected_B)

    C = qscale(C_raw, 0.05, 0.95)
    B = qscale(B_raw, 0.05, 0.95)

    rows, cols, coord_source = _get_xy(adata)

    C_grid, tissue_mask, lattice_meta = _make_lattice(C, rows, cols)
    B_grid, _, _ = _make_lattice(B, rows, cols)

    C_smooth_grid = gaussian_filter(C_grid, sigma=sigma)
    B_smooth_grid = gaussian_filter(B_grid, sigma=sigma)

    dCy, dCx = np.gradient(C_smooth_grid)
    dBy, dBx = np.gradient(B_smooth_grid)

    gradC_grid = np.sqrt(dCy**2 + dCx**2)
    gradB_grid = np.sqrt(dBy**2 + dBx**2)
    G_grid = gradC_grid * gradB_grid

    C_smooth = _unlattice(C_smooth_grid, rows, cols)
    B_smooth = _unlattice(B_smooth_grid, rows, cols)
    gradC = _unlattice(gradC_grid, rows, cols)
    gradB = _unlattice(gradB_grid, rows, cols)
    G = _unlattice(G_grid, rows, cols)

    return {
        "rows": rows,
        "cols": cols,
        "coord_source": coord_source,
        "lattice_meta": lattice_meta,
        "tissue_mask_grid": tissue_mask,
        "C_raw": C_raw,
        "B_raw": B_raw,
        "C": C,
        "B": B,
        "C_grid": C_grid,
        "B_grid": B_grid,
        "C_smooth_grid": C_smooth_grid,
        "B_smooth_grid": B_smooth_grid,
        "gradC_grid": gradC_grid,
        "gradB_grid": gradB_grid,
        "G_grid": G_grid,
        "C_smooth": C_smooth,
        "B_smooth": B_smooth,
        "gradC": gradC,
        "gradB": gradB,
        "G": G,
    }


def detect_interface(
    adata: ad.AnnData,
    fields: Dict[str, np.ndarray],
    seed_q: float = SEED_Q,
    grad_q: float = GRAD_Q
) -> Dict[str, np.ndarray]:
    C = fields["C_smooth"]
    B = fields["B_smooth"]
    G = fields["G"]

    if np.all(~np.isfinite(C)) or np.all(~np.isfinite(B)) or np.all(~np.isfinite(G)):
        raise ValueError("Non-finite fields encountered before interface detection")

    c_th = float(np.nanquantile(C, seed_q))
    b_th = float(np.nanquantile(B, seed_q))
    g_th = float(np.nanquantile(G, grad_q))

    interface_spot = (C > c_th) & (B > b_th) & (G > g_th)

    rows = fields["rows"]
    cols = fields["cols"]
    H, W = fields["tissue_mask_grid"].shape
    r0 = rows.min()
    c0 = cols.min()
    rr = rows - r0
    cc = cols - c0

    interface_grid = np.zeros((H, W), dtype=bool)
    for ok, r, c in zip(interface_spot, rr, cc):
        if 0 <= r < H and 0 <= c < W:
            interface_grid[r, c] = bool(ok)

    interface_grid = interface_grid & fields["tissue_mask_grid"]

    return {
        "c_threshold": c_th,
        "b_threshold": b_th,
        "g_threshold": g_th,
        "interface_spot": interface_spot,
        "interface_grid": interface_grid,
    }


# =========================================================
# 8. Distance geometry
# =========================================================

def compute_distance_geometry(
    adata: ad.AnnData,
    fields: Dict[str, np.ndarray],
    interface: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    mask = interface["interface_grid"]
    tissue_mask = fields["tissue_mask_grid"]

    if tissue_mask.sum() == 0:
        raise ValueError("Empty tissue_mask_grid")

    rows = fields["rows"]
    cols = fields["cols"]

    if mask.sum() == 0:
        dist_grid = np.full(mask.shape, np.nan, dtype=float)
        dist_spot = np.full(adata.n_obs, np.nan, dtype=float)
        width_median = np.nan
        width_mean = np.nan
        interface_density = 0.0
        interface_fraction = 0.0
        interface_nonempty = False
    else:
        # distance-to-interface for alpha / lambda downstream
        dist_grid = distance_transform_edt(~mask)
        dist_grid = np.where(tissue_mask, dist_grid, np.nan)

        dist_spot = _unlattice(np.nan_to_num(dist_grid, nan=-1.0), rows, cols)
        dist_spot[dist_spot < 0] = np.nan

        # local interface thickness estimation
        inner_dt = distance_transform_edt(mask)
        inner_dt = np.where(mask, inner_dt, np.nan)

        thickness_grid = 2.0 * inner_dt - 1.0
        thickness_grid = np.where(mask, thickness_grid, np.nan)

        width_vals = thickness_grid[np.isfinite(thickness_grid)]
        width_vals = width_vals[width_vals > 0]

        width_median = float(np.nanmedian(width_vals)) if len(width_vals) > 0 else np.nan
        width_mean = float(np.nanmean(width_vals)) if len(width_vals) > 0 else np.nan

        interface_density = float(mask.sum() / (tissue_mask.sum() + EPS))
        interface_fraction = float(np.mean(interface["interface_spot"]))
        interface_nonempty = True

    return {
        "distance_grid": dist_grid,
        "distance_spot": dist_spot,
        "width_spots_median": width_median,
        "width_spots_mean": width_mean,
        "interface_density": interface_density,
        "interface_fraction": interface_fraction,
        "interface_nonempty": interface_nonempty,
    }


# =========================================================
# 9. A2.0 physics
# =========================================================

def estimate_alpha_from_decay(
    R: np.ndarray,
    d: np.ndarray,
    min_points: int = 30
) -> Tuple[float, float, float, float, float]:
    """
    Fit log(|R| + eps) = intercept - alpha * d
    Prefer d > 0 for true decay estimation.
    Returns:
      alpha, lambda, slope, intercept, r_value
    """
    R = np.asarray(R, dtype=float)
    d = np.asarray(d, dtype=float)

    valid = np.isfinite(R) & np.isfinite(d) & (d > 0)

    if valid.sum() < min_points:
        # relaxed fallback
        valid = np.isfinite(R) & np.isfinite(d) & (d >= 0)

    if valid.sum() < min_points:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    x = d[valid]
    y = np.log(np.abs(R[valid]) + EPS)

    if np.nanstd(x) < EPS or np.nanstd(y) < EPS:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    slope, intercept, r_value, p_value, std_err = linregress(x, y)

    if not np.isfinite(slope):
        return np.nan, np.nan, np.nan, np.nan, np.nan

    alpha = float(max(-slope, EPS))
    lam = float(1.0 / alpha) if alpha > EPS else np.nan

    return alpha, lam, float(slope), float(intercept), float(r_value)


def compute_integrals(
    R: np.ndarray,
    d: np.ndarray,
    alpha: float
) -> Tuple[float, float, float]:
    R = np.asarray(R, dtype=float)
    d = np.asarray(d, dtype=float)

    valid = np.isfinite(R) & np.isfinite(d)
    if valid.sum() == 0 or not np.isfinite(alpha):
        return np.nan, np.nan, np.nan

    rv = R[valid]
    w = np.exp(-alpha * d[valid])

    I_total = float(np.sum(rv * w))
    I_bal = float(np.sum(rv[rv < 0] * w[rv < 0]))
    I_str = float(np.sum(rv[rv > 0] * w[rv > 0]))

    return I_total, I_bal, I_str


def compute_delta_interface(
    C: np.ndarray,
    B: np.ndarray,
    interface_mask: np.ndarray
) -> float:
    C = np.asarray(C, dtype=float)
    B = np.asarray(B, dtype=float)
    m = np.asarray(interface_mask, dtype=bool)

    if m.sum() == 0 or (~m).sum() == 0:
        return np.nan

    C_int = np.nanmedian(C[m])
    B_int = np.nanmedian(B[m])
    C_non = np.nanmedian(C[~m])
    B_non = np.nanmedian(B[~m])

    return float((B_int - C_int) - (B_non - C_non))


# =========================================================
# 10. Main single-sample runner
# =========================================================

def run_cif20_on_adata(
    adata: ad.AnnData,
    sample_name: str = "sample",
    cancer_name: str = "unknown",
    mode: str = "semi",
    topk: int = TOPK,
    sigma: float = SIGMA,
    seed_q: float = SEED_Q,
    grad_q: float = GRAD_Q,
    min_genes_per_spot: int = 200,
    gene_min_spots: int = 10,
    use_in_tissue: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], ad.AnnData]:

    a = preprocess_adata(
        adata,
        min_genes_per_spot=min_genes_per_spot,
        gene_min_spots=gene_min_spots,
        use_in_tissue=use_in_tissue,
    )

    selected_C, selected_B, selection_note = select_gene_programs(a, mode=mode, topk=topk)

    prep = prepare_program_expr_and_qc(
        ad=a,
        mode=mode,
        selected_C=selected_C,
        selected_B=selected_B,
    )

    if prep["status"] == "error":
        raise ValueError(prep["error_message"])

    selected_C = [g for g in prep["C_expr_df"].columns.tolist()]
    selected_B = [g for g in prep["B_expr_df"].columns.tolist()]

    fields = build_fields(a, selected_C=selected_C, selected_B=selected_B, sigma=sigma)
    interface = detect_interface(a, fields, seed_q=seed_q, grad_q=grad_q)
    geometry = compute_distance_geometry(a, fields, interface)

    R = fields["C_smooth"] - fields["B_smooth"]
    d = geometry["distance_spot"]

    alpha, lam, slope, intercept, r_value = estimate_alpha_from_decay(R=R, d=d)
    I_total, I_bal, I_str = compute_integrals(R=R, d=d, alpha=alpha)
    delta_interface = compute_delta_interface(
        C=fields["C_smooth"],
        B=fields["B_smooth"],
        interface_mask=interface["interface_spot"]
    )

    cb_corr = _safe_pearson(fields["C_smooth"], fields["B_smooth"])

    out = pd.DataFrame([{
        "sample": sample_name,
        "cancer": cancer_name,
        "mode": mode,
        "status": "ok",
        "error_message": "",
        "coord_source": fields["coord_source"],
        "selection_note": selection_note,
        "n_spots": int(a.n_obs),
        "n_genes": int(a.n_vars),
        "C_B_correlation": cb_corr,
        "interface_fraction": geometry["interface_fraction"],
        "alpha": alpha,
        "lambda": lam,
        "I_total": I_total,
        "I_bal": I_bal,
        "I_str": I_str,
        "delta_interface": delta_interface,
        "width_spots_median": geometry["width_spots_median"],
        "width_spots_mean": geometry["width_spots_mean"],
        "interface_density": geometry["interface_density"],
        "selected_C": ",".join(selected_C),
        "selected_B": ",".join(selected_B),
        "c_threshold": interface["c_threshold"],
        "b_threshold": interface["b_threshold"],
        "g_threshold": interface["g_threshold"],
        "alpha_fit_slope": slope,
        "alpha_fit_intercept": intercept,
        "alpha_fit_r": r_value,
    }])

    aux = {}
    aux.update(fields)
    aux.update(interface)
    aux.update(geometry)
    aux["R"] = R

    a.obs["C_score"] = fields["C"]
    a.obs["B_score"] = fields["B"]
    a.obs["C_smooth"] = fields["C_smooth"]
    a.obs["B_smooth"] = fields["B_smooth"]
    a.obs["G"] = fields["G"]
    a.obs["R"] = R
    a.obs["distance_to_interface"] = d
    a.obs["interface"] = interface["interface_spot"].astype(int)

    return out, aux, a


# =========================================================
# 11. Batch runner with explicit error logging
# =========================================================

def _error_row(sample_name: str, cancer_name: str, mode: str, msg: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "sample": sample_name,
        "cancer": cancer_name,
        "mode": mode,
        "status": "error",
        "error_message": str(msg),
        "coord_source": "",
        "selection_note": "",
        "n_spots": np.nan,
        "n_genes": np.nan,
        "C_B_correlation": np.nan,
        "interface_fraction": np.nan,
        "alpha": np.nan,
        "lambda": np.nan,
        "I_total": np.nan,
        "I_bal": np.nan,
        "I_str": np.nan,
        "delta_interface": np.nan,
        "width_spots_median": np.nan,
        "width_spots_mean": np.nan,
        "interface_density": np.nan,
        "selected_C": "",
        "selected_B": "",
        "c_threshold": np.nan,
        "b_threshold": np.nan,
        "g_threshold": np.nan,
        "alpha_fit_slope": np.nan,
        "alpha_fit_intercept": np.nan,
        "alpha_fit_r": np.nan,
    }])


def run_cif20_batch(
    inputs: List[Union[str, Tuple[str, str, str]]],
    mode: str = "semi",
    outdir: Optional[str] = None,
    save_processed_h5ad: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    results = []
    error_log = []

    if outdir is not None:
        os.makedirs(outdir, exist_ok=True)

    for item in inputs:
        if isinstance(item, tuple):
            path, sample_name, cancer_name = item
        else:
            path = item
            sample_name = infer_sample_name(path)
            cancer_name = infer_cancer_from_name(sample_name)

        if verbose:
            print(f"[CIF2.0] processing: sample={sample_name}, cancer={cancer_name}")
            print(f"          path={path}")

        try:
            a = load_any(path)
            df1, aux, a_proc = run_cif20_on_adata(
                a,
                sample_name=sample_name,
                cancer_name=cancer_name,
                mode=mode,
            )
            results.append(df1)

            if outdir is not None and save_processed_h5ad:
                save_path = os.path.join(outdir, f"{sample_name}_CIF2_0_processed.h5ad")
                a_proc.write(save_path)

        except Exception as e:
            msg = str(e)
            if verbose:
                print(f"[ERROR] {sample_name}: {msg}")
            results.append(_error_row(sample_name, cancer_name, mode, msg))
            error_log.append({
                "sample": sample_name,
                "cancer": cancer_name,
                "path": path,
                "error_message": msg,
            })

    if len(results) == 0:
        res = pd.DataFrame()
    else:
        res = pd.concat(results, axis=0, ignore_index=True)

    if outdir is not None:
        import datetime

        now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        latest_path = os.path.join(outdir, "CIF2_0_results_latest.csv")
        snapshot_path = os.path.join(outdir, f"CIF2_0_results_{now}.csv")

        res.to_csv(latest_path, index=False)
        res.to_csv(snapshot_path, index=False)

        print("latest saved:", latest_path)
        print("snapshot saved:", snapshot_path)

        short_cols = [
            "sample", "cancer", "mode", "status", "error_message",
            "n_spots", "alpha", "lambda", "interface_fraction",
            "I_bal", "I_str", "delta_interface",
            "width_spots_mean", "interface_density"
        ]
        res[[c for c in short_cols if c in res.columns]].to_csv(
            os.path.join(outdir, "CIF2_0_results_short.csv"), index=False
        )

        if len(error_log) > 0:
            pd.DataFrame(error_log).to_csv(
                os.path.join(outdir, "CIF2_0_error_log.csv"), index=False
            )
        else:
            pd.DataFrame(columns=["sample", "cancer", "path", "error_message"]).to_csv(
                os.path.join(outdir, "CIF2_0_error_log.csv"), index=False
            )

    return res


# =========================================================
# 12. Summary helpers
# =========================================================

def summarize_by_cancer(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "cancer" not in df.columns:
        return pd.DataFrame()

    d = df.copy()
    if "status" in d.columns:
        d = d[d["status"] == "ok"].copy()

    if d.empty:
        return pd.DataFrame()

    agg = d.groupby("cancer").agg({
        "alpha": "median",
        "lambda": "median",
        "interface_fraction": "median",
        "I_bal": "median",
        "I_str": "median",
        "delta_interface": "median",
        "width_spots_mean": "median",
        "interface_density": "median",
        "n_spots": "median",
    }).round(3)

    return agg


def build_inputs_from_paths(paths: List[str]) -> List[Tuple[str, str, str]]:
    inputs = []

    for p in paths:
        sample_name = infer_sample_name(p)

        norm_p = os.path.normpath(p)
        parent1 = os.path.basename(os.path.dirname(norm_p)) if os.path.dirname(norm_p) else ""
        parent2 = os.path.basename(os.path.dirname(os.path.dirname(norm_p))) if os.path.dirname(os.path.dirname(norm_p)) else ""

        # cancer detection priority:
        # 1) immediate parent folder
        # 2) grandparent folder
        # 3) sample name
        # 4) raw path string
        cancer_name = infer_cancer_from_name(parent1)
        if cancer_name == "unknown":
            cancer_name = infer_cancer_from_name(parent2)
        if cancer_name == "unknown":
            cancer_name = infer_cancer_from_name(sample_name)
        if cancer_name == "unknown":
            cancer_name = infer_cancer_from_name(norm_p)

        inputs.append((p, sample_name, cancer_name))

    return inputs

def run_cif20_with_programs(
    adata: ad.AnnData,
    selected_C: List[str],
    selected_B: List[str],
    sample_name: str = "sample",
    cancer_name: str = "unknown",
    mode: str = "custom",
    sigma: float = SIGMA,
    seed_q: float = SEED_Q,
    grad_q: float = GRAD_Q,
    min_genes_per_spot: int = 200,
    gene_min_spots: int = 10,
    use_in_tissue: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], ad.AnnData]:

    a = preprocess_adata(
        adata,
        min_genes_per_spot=min_genes_per_spot,
        gene_min_spots=gene_min_spots,
        use_in_tissue=use_in_tissue,
    )

    gene_set = set(a.var_names)

    selected_C_present = [g for g in selected_C if g in gene_set]
    selected_B_present = [g for g in selected_B if g in gene_set]

    if len(selected_C_present) == 0:
        raise ValueError("No cytotoxic program genes found in dataset")
    if len(selected_B_present) == 0:
        raise ValueError("No stromal program genes found in dataset")

    selection_note = "custom_program_override"

    prep = prepare_program_expr_and_qc(
        ad=a,
        mode="semi",
        selected_C=selected_C_present,
        selected_B=selected_B_present,
    )

    if prep["status"] == "error":
        raise ValueError(prep["error_message"])

    selected_C_present = [g for g in prep["C_expr_df"].columns.tolist()]
    selected_B_present = [g for g in prep["B_expr_df"].columns.tolist()]

    fields = build_fields(
        a,
        selected_C=selected_C_present,
        selected_B=selected_B_present,
        sigma=sigma,
    )
    interface = detect_interface(a, fields, seed_q=seed_q, grad_q=grad_q)
    geometry = compute_distance_geometry(a, fields, interface)

    R = fields["C_smooth"] - fields["B_smooth"]
    d = geometry["distance_spot"]

    alpha, lam, slope, intercept, r_value = estimate_alpha_from_decay(R=R, d=d)
    I_total, I_bal, I_str = compute_integrals(R=R, d=d, alpha=alpha)
    delta_interface = compute_delta_interface(
        C=fields["C_smooth"],
        B=fields["B_smooth"],
        interface_mask=interface["interface_spot"]
    )

    cb_corr = _safe_pearson(fields["C_smooth"], fields["B_smooth"])

    out = pd.DataFrame([{
        "sample": sample_name,
        "cancer": cancer_name,
        "mode": mode,
        "status": "ok",
        "error_message": "",
        "coord_source": fields["coord_source"],
        "selection_note": selection_note,
        "n_spots": int(a.n_obs),
        "n_genes": int(a.n_vars),
        "C_B_correlation": cb_corr,
        "interface_fraction": geometry["interface_fraction"],
        "alpha": alpha,
        "lambda": lam,
        "I_total": I_total,
        "I_bal": I_bal,
        "I_str": I_str,
        "delta_interface": delta_interface,
        "width_spots_median": geometry["width_spots_median"],
        "width_spots_mean": geometry["width_spots_mean"],
        "interface_density": geometry["interface_density"],
        "selected_C": ",".join(selected_C_present),
        "selected_B": ",".join(selected_B_present),
        "c_threshold": interface["c_threshold"],
        "b_threshold": interface["b_threshold"],
        "g_threshold": interface["g_threshold"],
        "alpha_fit_slope": slope,
        "alpha_fit_intercept": intercept,
        "alpha_fit_r": r_value,
    }])

    aux = {}
    aux.update(fields)
    aux.update(interface)
    aux.update(geometry)
    aux["R"] = R

    a.obs["C_score"] = fields["C"]
    a.obs["B_score"] = fields["B"]
    a.obs["C_smooth"] = fields["C_smooth"]
    a.obs["B_smooth"] = fields["B_smooth"]
    a.obs["G"] = fields["G"]
    a.obs["R"] = R
    a.obs["distance_to_interface"] = d
    a.obs["interface"] = interface["interface_spot"].astype(int)

    return out, aux, a
