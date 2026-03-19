from __future__ import annotations

import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from istz_io import load_h5ad
from analysis_engine import run_cif20_with_programs


FIXED_IMMUNE = ["CD8A", "CD8B", "NKG7", "PRF1", "GZMB", "IFNG"]
FIXED_STROMA = ["COL1A1", "COL1A2", "COL3A1", "FN1", "LUM", "DCN"]

MAIN_METRICS = ["alpha", "lambda", "interface_fraction", "I_bal"]
SECONDARY_METRICS = ["I_str", "delta_interface"]
ALL_METRICS = MAIN_METRICS + SECONDARY_METRICS


def copy_latest(src: Path, latest_name: str) -> None:
    dst = src.parent / latest_name
    shutil.copy2(src, dst)


def _load_manifest_row(manifest_path, sample):
    mf = pd.read_csv(manifest_path)
    row = mf.loc[mf["sample"].astype(str) == str(sample)]
    if row.empty:
        raise ValueError(f"sample not found in manifest: {sample}")
    return row.iloc[0].to_dict()


def _result_df_to_dict(df1):
    row = df1.iloc[0].to_dict()
    return {
        "status": row.get("status", "success"),
        "selected_C": row.get("selected_C", ""),
        "selected_B": row.get("selected_B", ""),
        "alpha": row.get("alpha"),
        "lambda": row.get("lambda"),
        "interface_fraction": row.get("interface_fraction"),
        "I_bal": row.get("I_bal"),
        "I_str": row.get("I_str"),
        "delta_interface": row.get("delta_interface"),
    }


def load_baseline_success_samples(main_results_path: str | Path, mode: str = "fixed") -> pd.DataFrame:
    df = pd.read_csv(main_results_path)
    required = {"sample", "cancer", "mode", "status", *ALL_METRICS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"main_results missing required columns: {sorted(missing)}")
    return df[(df["mode"] == mode) & (df["status"] == "success")].copy().reset_index(drop=True)


def sample_gene_subset(genes: list[str], min_genes: int = 4) -> list[str]:
    k = random.randint(min_genes, len(genes))
    return sorted(random.sample(genes, k=k))


def rerun_single_sample_bootstrap(
    sample,
    cancer,
    manifest_path,
    selected_c,
    selected_b,
):
    try:
        row = _load_manifest_row(manifest_path, sample)
        adata = load_h5ad(row["h5ad_path"])

        df1, aux, a_proc = run_cif20_with_programs(
            adata=adata,
            selected_C=selected_c,
            selected_B=selected_b,
            sample_name=str(sample),
            cancer_name=str(cancer),
            mode="bootstrap",
        )
        return _result_df_to_dict(df1)

    except Exception as e:
        return {
            "status": str(e)[:200],
            "selected_C": ",".join(selected_c),
            "selected_B": ",".join(selected_b),
            "alpha": None,
            "lambda": None,
            "interface_fraction": None,
            "I_bal": None,
            "I_str": None,
            "delta_interface": None,
        }


def run_bootstrap_validation(main_results_path, manifest_path, outdir, timestamp, mode="fixed", n_bootstrap=20, min_genes_per_program=4, random_seed=42):
    random.seed(random_seed)

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    baseline = load_baseline_success_samples(main_results_path, mode=mode)
    raw_rows = []

    for _, row in baseline.iterrows():
        sample = row["sample"]
        cancer = row["cancer"]

        for it in range(1, n_bootstrap + 1):
            selected_c = sample_gene_subset(FIXED_IMMUNE, min_genes=min_genes_per_program)
            selected_b = sample_gene_subset(FIXED_STROMA, min_genes=min_genes_per_program)

            result = rerun_single_sample_bootstrap(
                sample=sample,
                cancer=cancer,
                manifest_path=manifest_path,
                selected_c=selected_c,
                selected_b=selected_b,
            )

            raw_rows.append(
                {
                    "sample": sample,
                    "cancer": cancer,
                    "mode": mode,
                    "bootstrap_iter": it,
                    "baseline_status": row["status"],
                    "baseline_alpha": row["alpha"],
                    "baseline_lambda": row["lambda"],
                    "baseline_interface_fraction": row["interface_fraction"],
                    "baseline_I_bal": row["I_bal"],
                    "baseline_I_str": row["I_str"],
                    "baseline_delta_interface": row["delta_interface"],
                    **result,
                }
            )

    raw_df = pd.DataFrame(raw_rows)

    for metric in ALL_METRICS:
        raw_df[f"{metric}_shift"] = pd.to_numeric(raw_df[metric], errors="coerce") - pd.to_numeric(
            raw_df[f"baseline_{metric}"], errors="coerce"
        )
        raw_df[f"{metric}_abs_shift"] = raw_df[f"{metric}_shift"].abs()

    raw_csv = outdir / f"bootstrap_raw_{timestamp}.csv"
    raw_df.to_csv(raw_csv, index=False)
    copy_latest(raw_csv, "bootstrap_raw_latest.csv")

    success_df = raw_df[raw_df["status"] == "success"].copy()
    summary_rows = [
        {
            "scope": "overall",
            "metric": "baseline_success_samples",
            "value_1": baseline["sample"].nunique(),
            "value_2": np.nan,
            "note": f"mode={mode}",
        },
        {
            "scope": "overall",
            "metric": "bootstrap_n",
            "value_1": n_bootstrap,
            "value_2": np.nan,
            "note": "",
        },
        {
            "scope": "overall",
            "metric": "bootstrap_total_runs",
            "value_1": len(raw_df),
            "value_2": np.nan,
            "note": "",
        },
        {
            "scope": "overall",
            "metric": "bootstrap_success_runs",
            "value_1": int((raw_df["status"] == "success").sum()),
            "value_2": np.nan,
            "note": "",
        },
    ]

    for metric in ALL_METRICS:
        vals = pd.to_numeric(success_df[f"{metric}_abs_shift"], errors="coerce")
        summary_rows.append(
            {
                "scope": "overall",
                "metric": f"{metric}_mean_abs_shift",
                "value_1": vals.mean(),
                "value_2": np.nan,
                "note": "success runs only",
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = outdir / f"bootstrap_summary_{timestamp}.csv"
    summary_df.to_csv(summary_csv, index=False)
    copy_latest(summary_csv, "bootstrap_summary_latest.csv")

    return raw_csv, summary_csv
