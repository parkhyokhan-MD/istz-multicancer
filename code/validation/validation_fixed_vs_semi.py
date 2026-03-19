from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ["alpha", "lambda", "interface_fraction", "I_bal"]


def copy_latest(src: Path, latest_name: str) -> None:
    dst = src.parent / latest_name
    shutil.copy2(src, dst)


def safe_corr(a: pd.Series, b: pd.Series) -> float:
    x = pd.to_numeric(a, errors="coerce")
    y = pd.to_numeric(b, errors="coerce")
    mask = x.notna() & y.notna()
    if mask.sum() < 2:
        return np.nan
    if x[mask].nunique() < 2 or y[mask].nunique() < 2:
        return np.nan
    return float(x[mask].corr(y[mask]))


def run_fixed_vs_semi_validation(
    main_results_path: str | Path,
    outdir: str | Path,
    timestamp: str,
) -> tuple[Path, Path]:
    main_results_path = Path(main_results_path)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(main_results_path)

    required_cols = {"sample", "cancer", "mode", "status", *METRICS}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"main_results missing required columns: {sorted(missing)}")

    df = df.copy()
    df["mode"] = df["mode"].astype(str)
    df["status"] = df["status"].astype(str)

    fixed = df[df["mode"] == "fixed"].copy()
    semi = df[df["mode"] == "semi"].copy()

    fixed = fixed.rename(columns={m: f"{m}_fixed" for m in METRICS})
    semi = semi.rename(columns={m: f"{m}_semi" for m in METRICS})
    fixed = fixed.rename(columns={"status": "status_fixed"})
    semi = semi.rename(columns={"status": "status_semi"})

    keep_fixed = ["sample", "cancer", "status_fixed"] + [f"{m}_fixed" for m in METRICS]
    keep_semi = ["sample", "cancer", "status_semi"] + [f"{m}_semi" for m in METRICS]

    fixed = fixed[keep_fixed]
    semi = semi[keep_semi]

    merged = pd.merge(
        fixed,
        semi,
        on=["sample", "cancer"],
        how="outer",
        validate="one_to_one",
    )

    for m in METRICS:
        merged[f"{m}_diff"] = merged[f"{m}_semi"] - merged[f"{m}_fixed"]
        merged[f"{m}_abs_diff"] = merged[f"{m}_diff"].abs()

    merged["usable_fixed"] = merged["status_fixed"] == "success"
    merged["usable_semi"] = merged["status_semi"] == "success"
    merged["usable_both"] = merged["usable_fixed"] & merged["usable_semi"]
    merged["usable_either"] = merged["usable_fixed"] | merged["usable_semi"]

    sample_csv = outdir / f"fixed_vs_semi_sample_level_{timestamp}.csv"
    merged.to_csv(sample_csv, index=False)
    copy_latest(sample_csv, "fixed_vs_semi_sample_level_latest.csv")

    summary_rows = []

    n_total = merged["sample"].nunique()
    n_fixed = int(merged["usable_fixed"].sum())
    n_semi = int(merged["usable_semi"].sum())
    n_both = int(merged["usable_both"].sum())
    n_either = int(merged["usable_either"].sum())

    for metric, value, note in [
        ("sample_count", n_total, "total unique samples"),
        ("usable_fixed_n", n_fixed, "status_fixed == success"),
        ("usable_semi_n", n_semi, "status_semi == success"),
        ("usable_both_n", n_both, "fixed and semi both success"),
        ("usable_either_n", n_either, "fixed or semi success"),
    ]:
        summary_rows.append(
            {"scope": "overall", "metric": metric, "value_1": value, "value_2": np.nan, "note": note}
        )

    both_df = merged[merged["usable_both"]].copy()

    for m in METRICS:
        summary_rows.extend(
            [
                {
                    "scope": "both_usable",
                    "metric": f"{m}_correlation",
                    "value_1": safe_corr(both_df[f"{m}_fixed"], both_df[f"{m}_semi"]),
                    "value_2": np.nan,
                    "note": "Pearson correlation between fixed and semi",
                },
                {
                    "scope": "both_usable",
                    "metric": f"{m}_mean_abs_diff",
                    "value_1": pd.to_numeric(both_df[f"{m}_abs_diff"], errors="coerce").mean(),
                    "value_2": np.nan,
                    "note": "mean absolute difference",
                },
                {
                    "scope": "both_usable",
                    "metric": f"{m}_median_abs_diff",
                    "value_1": pd.to_numeric(both_df[f"{m}_abs_diff"], errors="coerce").median(),
                    "value_2": np.nan,
                    "note": "median absolute difference",
                },
            ]
        )

    cancer_counts = (
        merged.groupby("cancer")[["usable_fixed", "usable_semi", "usable_both", "usable_either"]]
        .sum()
        .reset_index()
    )

    for _, row in cancer_counts.iterrows():
        cancer = row["cancer"]
        for metric in ["usable_fixed", "usable_semi", "usable_both", "usable_either"]:
            summary_rows.append(
                {
                    "scope": f"cancer:{cancer}",
                    "metric": f"{metric}_n",
                    "value_1": int(row[metric]),
                    "value_2": np.nan,
                    "note": "",
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = outdir / f"fixed_vs_semi_summary_{timestamp}.csv"
    summary_df.to_csv(summary_csv, index=False)
    copy_latest(summary_csv, "fixed_vs_semi_summary_latest.csv")

    return sample_csv, summary_csv
