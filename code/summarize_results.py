from __future__ import annotations
import pandas as pd


MAIN_METRICS = [
    "C_B_correlation", "interface_fraction", "alpha", "lambda",
    "I_total", "I_bal", "I_str", "delta_interface",
    "width_spots_median", "width_spots_mean", "interface_density"
]


def summarize_by_cancer(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cancer, mode), sub in df.groupby(["cancer", "mode"], dropna=False):
        usable = sub[sub["status"] == "success"].copy()
        row = {
            "cancer": cancer,
            "mode": mode,
            "n_rows": int(len(sub)),
            "n_success": int((sub["status"] == "success").sum()),
            "n_no_interface": int((sub["status"] == "no_interface").sum()),
        }
        for m in MAIN_METRICS:
            row[f"{m}_mean"] = pd.to_numeric(usable[m], errors="coerce").mean()
            row[f"{m}_std"] = pd.to_numeric(usable[m], errors="coerce").std()
            row[f"{m}_nonnull"] = int(pd.to_numeric(usable[m], errors="coerce").notna().sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out) == 0:
        return pd.DataFrame(columns=["cancer", "mode", "n_rows", "n_success", "n_no_interface"])
    return out.sort_values(["cancer", "mode"]).reset_index(drop=True)


def build_qc_report(df: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "sample", "cancer", "mode", "status", "error_message", "coord_source",
        "selection_note", "n_spots", "n_genes",
        "selected_C", "selected_B",
        "c_threshold", "b_threshold", "g_threshold"
    ]
    keep = [c for c in keep if c in df.columns]
    return df[keep].copy()
