import numpy as np
import pandas as pd

C_FIXED = ["CD8A", "CD8B", "NKG7", "PRF1", "GZMB", "IFNG"]
B_FIXED = ["COL1A1", "COL1A2", "COL3A1", "FN1", "LUM", "DCN"]

def qscale(v, qlow=0.05, qhigh=0.95, eps=1e-9):
    arr = np.asarray(v, dtype=float)
    ok = np.isfinite(arr)
    out = np.full(arr.shape, np.nan, dtype=float)
    if ok.sum() == 0:
        return out
    lo = np.quantile(arr[ok], qlow)
    hi = np.quantile(arr[ok], qhigh)
    den = max(hi - lo, eps)
    out = np.clip((arr - lo) / den, 0, 1)
    return out

def detect_coordinate_status(ad):
    info = {
        "coord_ok": False,
        "coord_source": "",
        "n_valid_coords": 0,
    }

    obs_cols = set(ad.obs.columns)

    if "array_row" in obs_cols and "array_col" in obs_cols:
        rr = pd.to_numeric(ad.obs["array_row"], errors="coerce")
        cc = pd.to_numeric(ad.obs["array_col"], errors="coerce")
        valid = rr.notna() & cc.notna()
        info["coord_ok"] = bool(valid.sum() > 0)
        info["coord_source"] = "array_row/array_col"
        info["n_valid_coords"] = int(valid.sum())
        return info

    if hasattr(ad, "obsm_keys") and ("spatial" in ad.obsm_keys()):
        sp = ad.obsm["spatial"]
        if sp is not None and len(sp.shape) == 2 and sp.shape[1] >= 2:
            valid = np.isfinite(sp[:, 0]) & np.isfinite(sp[:, 1])
            info["coord_ok"] = bool(valid.sum() > 0)
            info["coord_source"] = "obsm_spatial"
            info["n_valid_coords"] = int(valid.sum())
            return info

    if "x" in obs_cols and "y" in obs_cols:
        xx = pd.to_numeric(ad.obs["x"], errors="coerce")
        yy = pd.to_numeric(ad.obs["y"], errors="coerce")
        valid = xx.notna() & yy.notna()
        info["coord_ok"] = bool(valid.sum() > 0)
        info["coord_source"] = "obs_x_y"
        info["n_valid_coords"] = int(valid.sum())
        return info

    return info

def detect_gene_source(ad, reference_genes=None):
    if reference_genes is None:
        reference_genes = C_FIXED + B_FIXED

    ref = set(g.upper() for g in reference_genes)

    vn = pd.Index(ad.var_names.astype(str)).str.upper()
    if len(ref.intersection(set(vn))) > 0:
        return "var_names"

    for col in ["gene_symbol", "symbol", "gene_symbols", "feature_name", "gene_name"]:
        if col in ad.var.columns:
            vals = pd.Index(ad.var[col].astype(str)).str.upper()
            if len(ref.intersection(set(vals))) > 0:
                return col

    return "unresolved"

def extract_expr_df(ad, genes, gene_source="var_names"):
    genes_upper = [g.upper() for g in genes]

    if gene_source == "var_names":
        source_index = pd.Index(ad.var_names.astype(str)).str.upper()
    else:
        source_index = pd.Index(ad.var[gene_source].astype(str)).str.upper()

    found = []
    arrs = []

    X = ad.X
    is_sparse = hasattr(X, "toarray")

    for g in genes_upper:
        idx = np.where(source_index == g)[0]
        if len(idx) == 0:
            continue
        j = idx[0]
        vec = X[:, j]
        if is_sparse:
            vec = vec.toarray().ravel()
        else:
            vec = np.asarray(vec).ravel()
        found.append(g)
        arrs.append(vec)

    if len(arrs) == 0:
        return pd.DataFrame(index=ad.obs_names)

    expr_df = pd.DataFrame(
        np.vstack(arrs).T,
        index=ad.obs_names,
        columns=found
    )
    return expr_df

def evaluate_istz_signal_qc(
    C_expr_df,
    B_expr_df,
    min_present_genes=4,
    min_nonzero_spots=10,
    min_nonzero_frac=0.01,
    min_hi_spots=5,
):
    n_spots = max(len(C_expr_df), len(B_expr_df))

    qc = {
        "qc_status": "pass",
        "fail_reason": "ok",
        "n_spots": int(n_spots),
        "immune_present_n": int(C_expr_df.shape[1]),
        "stroma_present_n": int(B_expr_df.shape[1]),
    }

    if qc["immune_present_n"] < min_present_genes:
        qc["qc_status"] = "fail"
        qc["fail_reason"] = "insufficient_fixed_gene_availability_immune"
        return qc

    if qc["stroma_present_n"] < min_present_genes:
        qc["qc_status"] = "fail"
        qc["fail_reason"] = "insufficient_fixed_gene_availability_stroma"
        return qc

    if C_expr_df.shape[1] > 0:
        C_raw = C_expr_df.mean(axis=1).values.astype(float)
    else:
        C_raw = np.full(n_spots, np.nan, dtype=float)

    if B_expr_df.shape[1] > 0:
        B_raw = B_expr_df.mean(axis=1).values.astype(float)
    else:
        B_raw = np.full(n_spots, np.nan, dtype=float)

    qc["C_nonzero_n"] = int((C_raw > 0).sum())
    qc["B_nonzero_n"] = int((B_raw > 0).sum())
    qc["C_nonzero_frac"] = float((C_raw > 0).mean()) if len(C_raw) > 0 else np.nan
    qc["B_nonzero_frac"] = float((B_raw > 0).mean()) if len(B_raw) > 0 else np.nan

    c_ok = np.isfinite(C_raw)
    b_ok = np.isfinite(B_raw)

    qc["C_unique_n"] = int(len(np.unique(np.round(C_raw[c_ok], 8)))) if c_ok.sum() > 0 else 0
    qc["B_unique_n"] = int(len(np.unique(np.round(B_raw[b_ok], 8)))) if b_ok.sum() > 0 else 0

    qc["immune_all_zero"] = bool(np.nanmax(np.abs(C_raw)) == 0) if c_ok.sum() > 0 else True
    qc["stroma_all_zero"] = bool(np.nanmax(np.abs(B_raw)) == 0) if b_ok.sum() > 0 else True

    if qc["C_nonzero_n"] < min_nonzero_spots or qc["C_nonzero_frac"] < min_nonzero_frac:
        qc["qc_status"] = "fail"
        qc["fail_reason"] = "insufficient_immune_signal"
        return qc

    if qc["B_nonzero_n"] < min_nonzero_spots or qc["B_nonzero_frac"] < min_nonzero_frac:
        qc["qc_status"] = "fail"
        qc["fail_reason"] = "insufficient_stromal_signal"
        return qc

    if qc["C_unique_n"] <= 1:
        qc["qc_status"] = "fail"
        qc["fail_reason"] = "degenerate_immune_score"
        return qc

    if qc["B_unique_n"] <= 1:
        qc["qc_status"] = "fail"
        qc["fail_reason"] = "degenerate_stromal_score"
        return qc

    C_scaled = qscale(C_raw)
    B_scaled = qscale(B_raw)

    c_ok2 = np.isfinite(C_scaled)
    b_ok2 = np.isfinite(B_scaled)

    if c_ok2.sum() == 0:
        qc["qc_status"] = "fail"
        qc["fail_reason"] = "degenerate_immune_score"
        return qc

    if b_ok2.sum() == 0:
        qc["qc_status"] = "fail"
        qc["fail_reason"] = "degenerate_stromal_score"
        return qc

    c_th = np.quantile(C_scaled[c_ok2], 0.80)
    b_th = np.quantile(B_scaled[b_ok2], 0.80)

    immune_hi = C_scaled > c_th
    stroma_hi = B_scaled > b_th
    overlap = immune_hi & stroma_hi

    qc["c_threshold"] = float(c_th)
    qc["b_threshold"] = float(b_th)
    qc["immune_hi_n"] = int(immune_hi.sum())
    qc["stroma_hi_n"] = int(stroma_hi.sum())
    qc["overlap_n_proxy"] = int(overlap.sum())

    if qc["immune_hi_n"] < min_hi_spots:
        qc["qc_status"] = "fail"
        qc["fail_reason"] = "no_stable_immune_high_domain"
        return qc

    if qc["stroma_hi_n"] < min_hi_spots:
        qc["qc_status"] = "fail"
        qc["fail_reason"] = "no_stable_stromal_high_domain"
        return qc

    if qc["overlap_n_proxy"] == 0:
        qc["qc_status"] = "fail"
        qc["fail_reason"] = "no_interface_detected"
        return qc

    return qc

def prepare_program_expr_and_qc(
    ad,
    mode="fixed",
    selected_C=None,
    selected_B=None,
    min_present_genes=4,
    min_nonzero_spots=10,
    min_nonzero_frac=0.01,
    min_hi_spots=5,
):
    out = {
        "status": "ok",
        "error_message": "",
        "mode": mode,
        "selection_note": "",
    }

    coord_info = detect_coordinate_status(ad)
    out["coord_source"] = coord_info["coord_source"]
    out["n_valid_coords"] = coord_info["n_valid_coords"]

    if not coord_info["coord_ok"]:
        out["status"] = "error"
        out["error_message"] = "coordinate_metadata_problem"
        out["selection_note"] = "coordinate_qc_fail"
        return out

    gene_source = detect_gene_source(ad)
    out["gene_source"] = gene_source

    if gene_source == "unresolved":
        out["status"] = "error"
        out["error_message"] = "gene_symbol_source_unresolved"
        out["selection_note"] = "gene_source_detection_fail"
        return out

    if mode == "fixed":
        use_C = C_FIXED.copy()
        use_B = B_FIXED.copy()
        out["selection_note"] = "fixed_program"
    elif mode == "semi":
        if selected_C is None or selected_B is None:
            out["status"] = "error"
            out["error_message"] = "semi_mode_gene_selection_missing"
            out["selection_note"] = "semi_selection_fail"
            return out
        use_C = list(selected_C)
        use_B = list(selected_B)
        out["selection_note"] = "semi_program"
    else:
        out["status"] = "error"
        out["error_message"] = f"invalid_mode:{mode}"
        out["selection_note"] = "mode_validation_fail"
        return out

    out["selected_C"] = ",".join(use_C)
    out["selected_B"] = ",".join(use_B)

    C_expr_df = extract_expr_df(ad, use_C, gene_source=gene_source)
    B_expr_df = extract_expr_df(ad, use_B, gene_source=gene_source)

    qc = evaluate_istz_signal_qc(
        C_expr_df=C_expr_df,
        B_expr_df=B_expr_df,
        min_present_genes=min_present_genes,
        min_nonzero_spots=min_nonzero_spots,
        min_nonzero_frac=min_nonzero_frac,
        min_hi_spots=min_hi_spots,
    )

    out.update(qc)

    if qc["qc_status"] == "fail":
        out["status"] = "error"
        out["error_message"] = qc["fail_reason"]
        out["selection_note"] = out["selection_note"] + "|signal_qc_fail"
        return out

    out["C_expr_df"] = C_expr_df
    out["B_expr_df"] = B_expr_df
    return out
