from __future__ import annotations
import os
import sys
import json
import traceback
from pathlib import Path
from datetime import datetime

import yaml
import numpy as np
import pandas as pd
import scanpy as sc
from tqdm import tqdm

from istz_io import read_manifest, load_h5ad, resolve_xy, densify_expr, record_manifest_snapshot
from gene_programs import choose_programs
from interface import detect_interface
from metrics import compute_metrics
from summarize_results import summarize_by_cancer, build_qc_report


def normalize_and_filter(adata, cfg):
    min_genes = int(cfg["preprocessing"]["min_genes_per_spot"])
    gene_min_spots = int(cfg["preprocessing"]["gene_min_spots"])
    target_sum = float(cfg["preprocessing"]["target_sum"])

    if "in_tissue" in adata.obs.columns:
        mask = adata.obs["in_tissue"].astype(str).isin(["1", "True", "true"])
        adata = adata[mask].copy()

    if "n_genes_by_counts" in adata.obs.columns:
        adata = adata[adata.obs["n_genes_by_counts"].fillna(0) > min_genes].copy()
    elif "genes_per_spot" in adata.obs.columns:
        adata = adata[adata.obs["genes_per_spot"].fillna(0) > min_genes].copy()

    if adata.n_obs == 0:
        raise ValueError("no_tissue_spots")

    sc.pp.filter_genes(adata, min_cells=gene_min_spots)
    if adata.n_vars == 0:
        raise ValueError("no_genes_after_filter")

    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    return adata


def gene_score(adata, genes):
    df = densify_expr(adata, genes)
    if df.shape[1] == 0:
        return np.zeros(adata.n_obs, dtype=float)
    return df.mean(axis=1).to_numpy(dtype=float)


def safe_str_list(x):
    return ",".join(map(str, x)) if isinstance(x, (list, tuple)) else str(x)


def run_one(sample_row, mode, cfg):
    eps = float(cfg["preprocessing"]["eps"])

    result = {
        "sample": sample_row["sample"],
        "cancer": sample_row["cancer"],
        "mode": mode,
        "status": "unexpected_error",
        "error_message": "",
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
        "source_accession": sample_row.get("source_accession", ""),
        "note": sample_row.get("note", ""),
        "h5ad_path": sample_row["h5ad_path"],
    }

    try:
        adata = load_h5ad(sample_row["h5ad_path"])
        adata = normalize_and_filter(adata, cfg)
        result["n_spots"] = int(adata.n_obs)
        result["n_genes"] = int(adata.n_vars)

        x, y, coord_source = resolve_xy(adata)
        result["coord_source"] = coord_source

        selected_C, selected_B, selection_note = choose_programs(adata, mode=mode, cfg=cfg)
        result["selected_C"] = safe_str_list(selected_C)
        result["selected_B"] = safe_str_list(selected_B)
        result["selection_note"] = selection_note

        c_raw = gene_score(adata, selected_C)
        b_raw = gene_score(adata, selected_B)
        tissue_mask = np.ones(adata.n_obs, dtype=bool)

        inter = detect_interface(
            x=x, y=y,
            c_score=c_raw,
            b_score=b_raw,
            tissue_mask=tissue_mask,
            cfg=cfg
        )

        result["c_threshold"] = inter["c_threshold"]
        result["b_threshold"] = inter["b_threshold"]
        result["g_threshold"] = inter["g_threshold"]

        mets = compute_metrics(
            c_raw=c_raw,
            b_raw=b_raw,
            c_sm=inter["C_smooth"],
            b_sm=inter["B_smooth"],
            interface=inter["interface"],
            tissue_mask=tissue_mask,
            x=x, y=y,
            eps=eps
        )
        result.update(mets)

    except Exception as e:
        msg = str(e)
        if msg in {
            "insufficient_fixed_gene_availability_immune",
            "insufficient_fixed_gene_availability_stroma",
            "coordinate_missing",
            "no_tissue_spots",
            "no_genes_after_filter",
            "no_interface",
        }:
            result["status"] = msg
            result["error_message"] = ""
        else:
            result["status"] = "unexpected_error"
            result["error_message"] = msg[:500]

    return result


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python run_pipeline.py /path/to/dataset_registry_clean.csv")

    manifest_path = Path(sys.argv[1]).resolve()
    base_dir = manifest_path.parents[1] if manifest_path.parent.name == "config" else manifest_path.parent
    code_dir = Path(__file__).resolve().parent
    config_path = base_dir / "config" / "analysis_config.yaml"
    result_dir = base_dir / "results"
    table_dir = result_dir / "tables"
    log_dir = result_dir / "logs"
    table_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_log_path = log_dir / f"run_log_{ts}.csv"
    main_path = table_dir / f"main_results_{ts}.csv"
    summary_path = table_dir / f"cancer_summary_{ts}.csv"
    qc_path = table_dir / f"quality_control_report_{ts}.csv"
    manifest_snapshot_path = table_dir / f"sample_manifest_used_{ts}.csv"

    manifest = read_manifest(manifest_path)
    record_manifest_snapshot(manifest, manifest_snapshot_path)

    modes = list(cfg["run"]["modes"])
    log_rows = []
    out_rows = []

    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="samples"):
        row = row.to_dict()
        for mode in modes:
            start = datetime.now().isoformat(timespec="seconds")
            try:
                res = run_one(row, mode, cfg)
                out_rows.append(res)
                log_rows.append({
                    "time": start,
                    "sample": row["sample"],
                    "cancer": row["cancer"],
                    "mode": mode,
                    "status": res["status"],
                    "message": res.get("error_message", "")
                })
            except Exception as e:
                out_rows.append({
                    "sample": row["sample"],
                    "cancer": row["cancer"],
                    "mode": mode,
                    "status": "unexpected_error",
                    "error_message": str(e)[:500],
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
                    "source_accession": row.get("source_accession", ""),
                    "note": row.get("note", ""),
                    "h5ad_path": row["h5ad_path"],
                })
                log_rows.append({
                    "time": start,
                    "sample": row["sample"],
                    "cancer": row["cancer"],
                    "mode": mode,
                    "status": "unexpected_error",
                    "message": str(e)[:500]
                })

    df = pd.DataFrame(out_rows)
    df.to_csv(main_path, index=False)

    qc = build_qc_report(df)
    qc.to_csv(qc_path, index=False)

    summary = summarize_by_cancer(df)
    summary.to_csv(summary_path, index=False)

    pd.DataFrame(log_rows).to_csv(run_log_path, index=False)

    latest_main = table_dir / "main_results_latest.csv"
    latest_summary = table_dir / "cancer_summary_latest.csv"
    latest_qc = table_dir / "quality_control_report_latest.csv"
    latest_manifest = table_dir / "sample_manifest_used_latest.csv"
    latest_log = log_dir / "run_log_latest.csv"

    df.to_csv(latest_main, index=False)
    summary.to_csv(latest_summary, index=False)
    qc.to_csv(latest_qc, index=False)
    manifest.to_csv(latest_manifest, index=False)
    pd.DataFrame(log_rows).to_csv(latest_log, index=False)

    print("=" * 80)
    print("IMMUNE-STROMAL TRANSITION ZONE PIPELINE")
    print("=" * 80)
    print(f"manifest : {manifest_path}")
    print(f"h5ad_dir : {base_dir / 'data' / 'processed_h5ad'}")
    print(f"outdir   : {table_dir}")
    print(f"modes    : {', '.join(modes)}")
    print()
    print("=" * 80)
    print("SAMPLES TO RUN")
    print("=" * 80)
    print(f"n_samples = {manifest['sample'].nunique()}")
    for s in manifest["sample"].tolist():
        print(f"- {s}")
    print()
    print("=" * 80)
    print("STATUS SUMMARY")
    print("=" * 80)
    print(df["status"].value_counts(dropna=False).to_string())
    print()
    print("=" * 80)
    print("FILES WRITTEN")
    print("=" * 80)
    print(main_path)
    print(summary_path)
    print(qc_path)
    print(manifest_snapshot_path)
    print(run_log_path)


if __name__ == "__main__":
    main()
