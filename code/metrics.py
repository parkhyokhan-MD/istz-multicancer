from __future__ import annotations
import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_metrics(
    c_raw: np.ndarray,
    b_raw: np.ndarray,
    c_sm: np.ndarray,
    b_sm: np.ndarray,
    interface: np.ndarray,
    tissue_mask: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    eps: float = 1e-9
) -> dict:
    valid = tissue_mask.astype(bool)
    n_spots = int(valid.sum())

    if n_spots == 0:
        raise ValueError("no_tissue_spots")

    interface = interface & valid
    n_interface = int(interface.sum())
    interface_fraction = float(n_interface / max(n_spots, 1))

    if n_interface == 0:
        return {
            "C_B_correlation": np.nan,
            "interface_fraction": 0.0,
            "alpha": np.nan,
            "lambda": np.nan,
            "I_total": np.nan,
            "I_bal": np.nan,
            "I_str": np.nan,
            "delta_interface": np.nan,
            "width_spots_median": np.nan,
            "width_spots_mean": np.nan,
            "interface_density": np.nan,
            "status": "no_interface",
            "error_message": "",
        }

    non = valid & (~interface)

    c_corr = np.corrcoef(c_raw[valid], b_raw[valid])[0, 1] if valid.sum() >= 3 else np.nan

    b_int = np.nanmean(b_sm[interface])
    b_non = np.nanmean(b_sm[non]) if non.sum() > 0 else np.nan
    c_int = np.nanmean(c_sm[interface])
    c_non = np.nanmean(c_sm[non]) if non.sum() > 0 else np.nan

    alpha = float(b_int / (b_non + eps)) if np.isfinite(b_int) and np.isfinite(b_non) else np.nan
    lam = float(1.0 / (alpha + eps)) if np.isfinite(alpha) else np.nan
    delta_interface = float((b_int - c_int) - (b_non - c_non)) if np.isfinite(b_int) and np.isfinite(c_int) and np.isfinite(b_non) and np.isfinite(c_non) else np.nan

    R = c_sm - b_sm
    I_total = float(np.nansum(R[valid]))
    I_bal = float(np.nansum(np.clip(R[valid], 0, None)))
    I_str = float(np.nansum(np.clip(-R[valid], 0, None)))

    xu = np.sort(np.unique(x))
    yu = np.sort(np.unique(y))
    xi = {v: i for i, v in enumerate(xu)}
    yi = {v: i for i, v in enumerate(yu)}

    grid_valid = np.zeros((len(yu), len(xu)), dtype=bool)
    grid_int = np.zeros((len(yu), len(xu)), dtype=bool)
    for xx, yy, vv, ii in zip(x, y, valid, interface):
        r = yi[yy]
        c = xi[xx]
        grid_valid[r, c] = bool(vv)
        grid_int[r, c] = bool(ii)

    dist = distance_transform_edt(~grid_int)
    widths = []
    for xx, yy, ii in zip(x, y, interface):
        if ii:
            widths.append(float(dist[yi[yy], xi[xx]]))
    widths = np.array(widths, dtype=float) if len(widths) else np.array([], dtype=float)

    interface_density = float(n_interface / max(grid_valid.sum(), 1))

    return {
        "C_B_correlation": float(c_corr) if np.isfinite(c_corr) else np.nan,
        "interface_fraction": float(interface_fraction),
        "alpha": float(alpha) if np.isfinite(alpha) else np.nan,
        "lambda": float(lam) if np.isfinite(lam) else np.nan,
        "I_total": float(I_total) if np.isfinite(I_total) else np.nan,
        "I_bal": float(I_bal) if np.isfinite(I_bal) else np.nan,
        "I_str": float(I_str) if np.isfinite(I_str) else np.nan,
        "delta_interface": float(delta_interface) if np.isfinite(delta_interface) else np.nan,
        "width_spots_median": float(np.nanmedian(widths)) if widths.size else np.nan,
        "width_spots_mean": float(np.nanmean(widths)) if widths.size else np.nan,
        "interface_density": float(interface_density),
        "status": "success",
        "error_message": "",
    }
