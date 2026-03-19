from __future__ import annotations

import argparse
import gc
from datetime import datetime
from pathlib import Path

import pandas as pd

from validation_leave_one_gene_out import (
    FIXED_IMMUNE,
    FIXED_STROMA,
    rerun_single_sample_leave_one_out,
)

ALL_METRICS = ["alpha", "lambda", "interface_fraction", "I_bal", "I_str", "delta_interface"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", required=True)
    p.add_argument("--main-results", default="/content/drive/MyDrive/ISTZ_package/results/tables/main_results_latest.csv")
    p.add_argument("--manifest", default="/content/drive/MyDrive/ISTZ_package/results/tables/sample_manifest_used_latest.csv")
    p.add_argument("--outdir", default="/content/drive/MyDrive/ISTZ_package/results/validation")
    return p.parse_args()


def main():
    args = parse_args()
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    main_df = pd.read_csv(args.main_results)
    base = main_df[
        (main_df["mode"] == "fixed") &
        (main_df["status"] == "success") &
        (main_df["sample"].astype(str) == str(args.sample))
    ].copy()

    if base.empty:
        raise ValueError(f"baseline fixed-success sample not found: {args.sample}")

    row = base.iloc[0]
    sample = row["sample"]
    cancer = row["cancer"]

    outdir = Path(args.outdir) / f"logo_one_sample_{sample}_{ts}"
    outdir.mkdir(parents=True, exist_ok=True)

    raw_rows = []

    for gene in FIXED_IMMUNE:
        result = rerun_single_sample_leave_one_out(
            sample=sample,
            cancer=cancer,
            manifest_path=args.manifest,
            removed_group="immune",
            removed_gene=gene,
        )
        raw_rows.append({
            "sample": sample,
            "cancer": cancer,
            "removed_group": "immune",
            "removed_gene": gene,
            "baseline_alpha": row["alpha"],
            "baseline_lambda": row["lambda"],
            "baseline_interface_fraction": row["interface_fraction"],
            "baseline_I_bal": row["I_bal"],
            "baseline_I_str": row["I_str"],
            "baseline_delta_interface": row["delta_interface"],
            **result,
        })
        gc.collect()

    for gene in FIXED_STROMA:
        result = rerun_single_sample_leave_one_out(
            sample=sample,
            cancer=cancer,
            manifest_path=args.manifest,
            removed_group="stroma",
            removed_gene=gene,
        )
        raw_rows.append({
            "sample": sample,
            "cancer": cancer,
            "removed_group": "stroma",
            "removed_gene": gene,
            "baseline_alpha": row["alpha"],
            "baseline_lambda": row["lambda"],
            "baseline_interface_fraction": row["interface_fraction"],
            "baseline_I_bal": row["I_bal"],
            "baseline_I_str": row["I_str"],
            "baseline_delta_interface": row["delta_interface"],
            **result,
        })
        gc.collect()

    raw_df = pd.DataFrame(raw_rows)
    for metric in ALL_METRICS:
        raw_df[f"{metric}_shift"] = pd.to_numeric(raw_df[metric], errors="coerce") - pd.to_numeric(raw_df[f"baseline_{metric}"], errors="coerce")
        raw_df[f"{metric}_abs_shift"] = raw_df[f"{metric}_shift"].abs()

    raw_path = outdir / f"logo_one_sample_raw_{sample}_{ts}.csv"
    raw_df.to_csv(raw_path, index=False)

    summary_rows = [{
        "sample": sample,
        "cancer": cancer,
        "total_runs": len(raw_df),
        "success_runs": int((raw_df["status"] == "success").sum()),
    }]
    summary_path = outdir / f"logo_one_sample_summary_{sample}_{ts}.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    print("done:", raw_path)
    print("done:", summary_path)


if __name__ == "__main__":
    main()
