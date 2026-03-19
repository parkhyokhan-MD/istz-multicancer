from __future__ import annotations
import os
from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
import anndata as ad


REQUIRED_MANIFEST_COLUMNS = ["sample", "cancer", "h5ad_path"]


def read_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")
    if "include" not in df.columns:
        df["include"] = 1
    df = df[df["include"].astype(str).isin(["1", "True", "true", "YES", "yes"])].copy()
    df["sample"] = df["sample"].astype(str)
    df["cancer"] = df["cancer"].astype(str)
    df["h5ad_path"] = df["h5ad_path"].astype(str)
    if "source_accession" not in df.columns:
        df["source_accession"] = ""
    if "coord_source" not in df.columns:
        df["coord_source"] = ""
    if "note" not in df.columns:
        df["note"] = ""
    return df.reset_index(drop=True)


def load_h5ad(path: str | Path) -> ad.AnnData:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"h5ad not found: {path}")
    adata = ad.read_h5ad(path)
    adata.var_names_make_unique()
    return adata


def resolve_xy(adata: ad.AnnData) -> Tuple[np.ndarray, np.ndarray, str]:
    obs = adata.obs

    if {"array_row", "array_col"}.issubset(obs.columns):
        y = obs["array_row"].to_numpy(dtype=float)
        x = obs["array_col"].to_numpy(dtype=float)
        return x, y, "array_row/array_col"

    if {"row", "col"}.issubset(obs.columns):
        y = obs["row"].to_numpy(dtype=float)
        x = obs["col"].to_numpy(dtype=float)
        return x, y, "row/col"

    if "spatial" in adata.obsm:
        sp = np.asarray(adata.obsm["spatial"])
        if sp.ndim == 2 and sp.shape[1] >= 2:
            x = sp[:, 0].astype(float)
            y = sp[:, 1].astype(float)
            return x, y, "obsm:spatial"

    raise ValueError("coordinate_missing")


def densify_expr(adata: ad.AnnData, genes: list[str]) -> pd.DataFrame:
    genes_present = [g for g in genes if g in adata.var_names]
    if len(genes_present) == 0:
        return pd.DataFrame(index=adata.obs_names)
    X = adata[:, genes_present].X
    if hasattr(X, "toarray"):
        X = X.toarray()
    return pd.DataFrame(X, index=adata.obs_names, columns=genes_present)


def record_manifest_snapshot(df: pd.DataFrame, out_csv: str | Path) -> None:
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
