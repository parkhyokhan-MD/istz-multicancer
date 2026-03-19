from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import anndata as ad


def _present(adata: ad.AnnData, genes: list[str]) -> list[str]:
    return [g for g in genes if g in adata.var_names]


def _expr_var(adata: ad.AnnData, genes: list[str]) -> pd.Series:
    genes = _present(adata, genes)
    if len(genes) == 0:
        return pd.Series(dtype=float)
    X = adata[:, genes].X
    if hasattr(X, "toarray"):
        X = X.toarray()
    v = np.var(X, axis=0)
    return pd.Series(v, index=genes).sort_values(ascending=False)


def choose_programs(
    adata: ad.AnnData,
    mode: str,
    cfg: dict
) -> Tuple[list[str], list[str], str]:
    gp = cfg["gene_programs"]
    topk = int(cfg["selection"]["topk"])
    min_genes = int(cfg["selection"]["min_genes_per_program"])

    c_fixed = _present(adata, gp["C_FIXED"])
    b_fixed = _present(adata, gp["B_FIXED"])

    if len(c_fixed) < min_genes:
        raise ValueError("insufficient_fixed_gene_availability_immune")
    if len(b_fixed) < min_genes:
        raise ValueError("insufficient_fixed_gene_availability_stroma")

    if mode == "fixed":
        return c_fixed, b_fixed, "fixed_gene_program"

    c_var = _expr_var(adata, gp["C_CANDIDATES"])
    b_var = _expr_var(adata, gp["B_CANDIDATES"])

    c_sel = list(c_var.head(topk).index)
    b_sel = list(b_var.head(topk).index)

    if len(c_sel) < min_genes:
        raise ValueError("insufficient_fixed_gene_availability_immune")
    if len(b_sel) < min_genes:
        raise ValueError("insufficient_fixed_gene_availability_stroma")

    return c_sel, b_sel, "semi_auto_variance_topk"
