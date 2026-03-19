from __future__ import annotations
from typing import Tuple
import numpy as np
from scipy.ndimage import gaussian_filter


def qscale(x: np.ndarray, q_low: float, q_high: float, eps: float = 1e-9) -> np.ndarray:
    lo = np.nanquantile(x, q_low)
    hi = np.nanquantile(x, q_high)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(x, dtype=float)
    z = (x - lo) / (hi - lo + eps)
    return np.clip(z, 0.0, 1.0)


def build_grid(x: np.ndarray, y: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xu = np.sort(np.unique(x))
    yu = np.sort(np.unique(y))
    xi = {v: i for i, v in enumerate(xu)}
    yi = {v: i for i, v in enumerate(yu)}
    grid = np.full((len(yu), len(xu)), np.nan, dtype=float)
    for xx, yy, vv in zip(x, y, values):
        grid[yi[yy], xi[xx]] = vv
    return xu, yu, grid


def smooth_grid(grid: np.ndarray, sigma: float) -> np.ndarray:
    valid = np.isfinite(grid)
    fill = np.where(valid, grid, 0.0)
    w = valid.astype(float)
    sf = gaussian_filter(fill, sigma=sigma)
    sw = gaussian_filter(w, sigma=sigma)
    out = np.divide(sf, sw, out=np.zeros_like(sf), where=sw > 0)
    out[~valid] = np.nan
    return out


def gradmag(grid: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(np.nan_to_num(grid, nan=0.0))
    return np.sqrt(gx * gx + gy * gy)


def detect_interface(
    x: np.ndarray,
    y: np.ndarray,
    c_score: np.ndarray,
    b_score: np.ndarray,
    tissue_mask: np.ndarray,
    cfg: dict
) -> dict:
    ql = float(cfg["thresholds"]["qscale_low"])
    qh = float(cfg["thresholds"]["qscale_high"])
    sigma = float(cfg["smoothing"]["sigma"])
    cq = float(cfg["thresholds"]["c_quantile"])
    bq = float(cfg["thresholds"]["b_quantile"])
    gq = float(cfg["thresholds"]["g_quantile"])
    eps = float(cfg["preprocessing"]["eps"])

    cs = qscale(c_score, ql, qh, eps=eps)
    bs = qscale(b_score, ql, qh, eps=eps)

    xu, yu, cg = build_grid(x, y, cs)
    _, _, bg = build_grid(x, y, bs)
    _, _, tg = build_grid(x, y, tissue_mask.astype(float))

    cg_sm = smooth_grid(cg, sigma=sigma)
    bg_sm = smooth_grid(bg, sigma=sigma)

    gfield = gradmag(cg_sm) * gradmag(bg_sm)

    valid = np.isfinite(cg_sm) & np.isfinite(bg_sm) & (tg > 0)
    if valid.sum() == 0:
        raise ValueError("coordinate_missing")

    c_th = np.nanquantile(cg_sm[valid], cq)
    b_th = np.nanquantile(bg_sm[valid], bq)
    g_th = np.nanquantile(gfield[valid], gq)

    interface_grid = (cg_sm > c_th) & (bg_sm > b_th) & (gfield > g_th) & valid

    sample_map = {}
    xi = {v: i for i, v in enumerate(xu)}
    yi = {v: i for i, v in enumerate(yu)}
    interface_vec = np.zeros_like(c_score, dtype=bool)
    c_vec = np.zeros_like(c_score, dtype=float)
    b_vec = np.zeros_like(b_score, dtype=float)
    g_vec = np.zeros_like(c_score, dtype=float)

    for i, (xx, yy) in enumerate(zip(x, y)):
        r = yi[yy]
        c = xi[xx]
        interface_vec[i] = bool(interface_grid[r, c]) if np.isfinite(cg_sm[r, c]) else False
        c_vec[i] = float(cg_sm[r, c]) if np.isfinite(cg_sm[r, c]) else np.nan
        b_vec[i] = float(bg_sm[r, c]) if np.isfinite(bg_sm[r, c]) else np.nan
        g_vec[i] = float(gfield[r, c]) if np.isfinite(gfield[r, c]) else np.nan

    return {
        "C_smooth": c_vec,
        "B_smooth": b_vec,
        "G_smooth": g_vec,
        "interface": interface_vec,
        "c_threshold": float(c_th),
        "b_threshold": float(b_th),
        "g_threshold": float(g_th),
    }
