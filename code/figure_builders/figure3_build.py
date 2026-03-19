# =========================================
# CJ1.7 Figure 3 FINAL
# latest main_results  
# =========================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path("/content/drive/MyDrive/ISTZ_package")
RESULT_DIR = BASE_DIR / "results"
TABLE_PATH = RESULT_DIR / "tables" / "main_results_latest.csv"
OUTDIR = RESULT_DIR / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# load
# -----------------------------
df = pd.read_csv(TABLE_PATH)
df.columns = [c.strip() for c in df.columns]

# required columns check
required_cols = ["sample", "cancer", "mode", "status", "alpha", "lambda", "interface_fraction", "I_bal"]
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# string cleanup
for col in ["sample", "cancer", "mode", "status"]:
    df[col] = df[col].astype(str).str.strip()

df["mode_norm"] = df["mode"].str.lower()
df["status_norm"] = df["status"].str.lower()

# -----------------------------
# cancer label harmonization
# raw table may still use skin_SCC
# figure display should use cSCC
# -----------------------------
df["cancer"] = df["cancer"].replace({
    "CRC": "cSCC",
    "Skin_SCC": "cSCC",
    "skin_SCC": "cSCC",
    "skin SCC": "cSCC",
    "Skin SCC": "cSCC",
    "cSCC": "cSCC"
})

# numeric coercion
metric_cols = ["alpha", "lambda", "interface_fraction", "I_bal"]
for col in metric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# -----------------------------
# fixed mode primary reporting
# -----------------------------
fig_df = df[df["mode_norm"] == "fixed"].copy()

usable_status = {"success", "success_like", "usable", "ok"}
fig_df_status = fig_df[fig_df["status_norm"].isin(usable_status)].copy()

# fallback if status labels differ in some runs
if fig_df_status.empty:
    fig_df_status = fig_df.copy()

# drop rows with all target metrics missing
fig_df = fig_df_status.dropna(subset=metric_cols, how="all").copy()

if fig_df.empty:
    raise ValueError("No plottable rows found after filtering fixed mode / usable status.")

# preferred cancer order
preferred_order = ["GBM", "PDAC", "Ovary", "Breast", "cSCC", "Lung"]
present = list(fig_df["cancer"].dropna().unique())
cancer_order = [c for c in preferred_order if c in present] + [c for c in present if c not in preferred_order]

seen = set()
cancer_order = [x for x in cancer_order if not (x in seen or seen.add(x))]

fig_df["cancer"] = pd.Categorical(fig_df["cancer"], categories=cancer_order, ordered=True)
fig_df = fig_df.sort_values(["cancer", "sample"]).copy()

# unique n per cancer
n_by_cancer = (
    fig_df.groupby("cancer", observed=False)["sample"]
    .nunique()
    .reindex(cancer_order)
)

# -----------------------------
# panel drawer
# -----------------------------
def draw_panel(ax, data, metric, ylabel, panel_label):
    grouped = []
    valid_cancers = []

    for cancer in cancer_order:
        vals = data.loc[data["cancer"] == cancer, metric].dropna().values
        if len(vals) > 0:
            grouped.append(vals)
            valid_cancers.append(cancer)

    if len(valid_cancers) == 0:
        ax.text(0.5, 0.5, f"No data for {metric}", ha="center", va="center", fontsize=11)
        ax.axis("off")
        return

    positions = np.arange(1, len(valid_cancers) + 1)

    ax.boxplot(
        grouped,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.4),
        boxprops=dict(facecolor="#d9d9d9", edgecolor="black", linewidth=1.2),
        whiskerprops=dict(color="black", linewidth=1.0),
        capprops=dict(color="black", linewidth=1.0),
    )

    rng = np.random.default_rng(42)
    for i, cancer in enumerate(valid_cancers, start=1):
        vals = data.loc[data["cancer"] == cancer, metric].dropna().values
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            s=28,
            facecolor="white",
            edgecolor="black",
            linewidth=0.8,
            zorder=3
        )

    xlabels = [f"{c}\n(n={int(n_by_cancer.loc[c])})" for c in valid_cancers]
    ax.set_xticks(positions)
    ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.tick_params(axis="y", labelsize=9)

    ax.text(
        -0.12, 1.03, panel_label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="bottom", ha="left"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)

# -----------------------------
# plot
# -----------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=300)
axes = axes.ravel()

draw_panel(axes[0], fig_df, "alpha", "Attenuation coefficient α", "A")
draw_panel(axes[1], fig_df, "lambda", "Attenuation length λ", "B")
draw_panel(axes[2], fig_df, "interface_fraction", "Interface fraction", "C")
draw_panel(axes[3], fig_df, "I_bal", "Balance integral $I_{bal}$", "D")

plt.tight_layout()

png_path = OUTDIR / "Figure3_CJ1_7_final.png"
pdf_path = OUTDIR / "Figure3_CJ1_7_final.pdf"

fig.savefig(png_path, bbox_inches="tight", dpi=300)
fig.savefig(pdf_path, bbox_inches="tight")
plt.show()

print("[saved]")
print(png_path)
print(pdf_path)

# quick check table
print("\n[usable fixed-mode samples by cancer]")
print(fig_df.groupby("cancer", observed=False)["sample"].nunique().reindex(cancer_order))

print("\n[metric ranges]")
for col in metric_cols:
    vals = fig_df[col].dropna()
    if len(vals) > 0:
        print(f"{col}: min={vals.min():.6g}, max={vals.max():.6g}, median={vals.median():.6g}")
    else:
        print(f"{col}: no data")