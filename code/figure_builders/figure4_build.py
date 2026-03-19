# =========================================
# CJ1.7 Figure 4 FINAL
# Within-cancer heterogeneity in PDAC and cSCC
# dot-only, fixed mode, evaluable samples only
# =========================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

# -----------------------------
# paths
# -----------------------------
BASE_DIR = Path("/content/drive/MyDrive/ISTZ_package")
RESULT_DIR = BASE_DIR / "results"
TABLE_PATH = RESULT_DIR / "tables" / "main_results_latest.csv"
OUTDIR = RESULT_DIR / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

print("[using table]", TABLE_PATH)

# -----------------------------
# load
# -----------------------------
df = pd.read_csv(TABLE_PATH)
df.columns = [c.strip() for c in df.columns]

required_cols = ["sample", "cancer", "mode", "status", "alpha", "interface_fraction", "I_bal"]
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

for col in ["sample", "cancer", "mode", "status"]:
    df[col] = df[col].astype(str).str.strip()

df["mode_norm"] = df["mode"].str.lower()
df["status_norm"] = df["status"].str.lower()

# -----------------------------
# cancer label harmonization
# internal canonical label = skin_SCC
# display label = cSCC
# -----------------------------
df["cancer"] = df["cancer"].replace({
    "CRC": "skin_SCC",
    "Skin_SCC": "skin_SCC",
    "skin SCC": "skin_SCC",
    "Skin SCC": "skin_SCC",
    "cSCC": "skin_SCC",
})

metric_cols = ["alpha", "interface_fraction", "I_bal"]
for col in metric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# -----------------------------
# fixed mode + evaluable only
# -----------------------------
fig_df = df[df["mode_norm"] == "fixed"].copy()
fig_df = fig_df[fig_df["cancer"].isin(["PDAC", "skin_SCC"])].copy()

exclude_status = {
    "no_interface",
    "insufficient_fixed_gene_availability_immune",
    "insufficient_fixed_gene_availability_stromal",
    "insufficient_gene_availability",
    "error",
    "failed",
}
fig_df = fig_df[~fig_df["status_norm"].isin(exclude_status)].copy()

# keep rows with at least one visible metric
fig_df = fig_df.dropna(subset=metric_cols, how="all").copy()

if fig_df.empty:
    raise ValueError("No evaluable fixed-mode rows found for Figure 4.")

print("\n[rows used]")
print(
    fig_df[["sample", "cancer", "mode", "status"]]
    .sort_values(["cancer", "sample"])
    .to_string(index=False)
)

# -----------------------------
# short labels
# -----------------------------
def short_label(sample, cancer):
    s = str(sample)

    if cancer == "PDAC":
        m = re.search(r"PDAC_(P\d+)", s)
        if m:
            return m.group(1)
        return s.replace("PDAC_", "")

    if cancer == "skin_SCC":
        m_p = re.search(r"_P(\d+)_", s)
        m_r = re.search(r"rep(\d+)", s, re.IGNORECASE)
        if m_p and m_r:
            return f"P{m_p.group(1)}-{m_r.group(1)}"
        elif m_p:
            return f"P{m_p.group(1)}"
        return s

    return s

fig_df["short_label"] = fig_df.apply(lambda r: short_label(r["sample"], r["cancer"]), axis=1)

# deterministic ordering before any dedup/reindex
fig_df = fig_df.sort_values(["cancer", "sample"]).copy()

# -----------------------------
# ordering
# -----------------------------
def pdac_key(x):
    m = re.search(r"P(\d+)", str(x))
    return int(m.group(1)) if m else 999

def skin_key(x):
    m = re.search(r"P(\d+)-(\d+)", str(x))
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m2 = re.search(r"P(\d+)", str(x))
    if m2:
        return (int(m2.group(1)), 999)
    return (999, 999)

pdac_df = fig_df[fig_df["cancer"] == "PDAC"].copy()
skin_df = fig_df[fig_df["cancer"] == "skin_SCC"].copy()

pdac_order = sorted(pdac_df["short_label"].dropna().unique(), key=pdac_key)
skin_order = sorted(skin_df["short_label"].dropna().unique(), key=skin_key)

print("\n[pdac order]", pdac_order)
print("[cSCC order]", skin_order)

combined_order = [("PDAC", x) for x in pdac_order] + [("skin_SCC", x) for x in skin_order]

# x positions with gap
x_positions = {}
x = 0.0
for lab in pdac_order:
    x_positions[("PDAC", lab)] = x
    x += 1.0

x += 1.2

for lab in skin_order:
    x_positions[("skin_SCC", lab)] = x
    x += 1.0

# -----------------------------
# helper
# -----------------------------
def panel_table(cancer, order, metric):
    sub = fig_df[fig_df["cancer"] == cancer].copy()
    sub = sub.sort_values(["sample"]).drop_duplicates(subset="short_label", keep="first")
    sub = sub.set_index("short_label").reindex(order).reset_index()
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
    return sub

def draw_metric_panel(ax, metric, ylabel, panel_label):
    y_all = []

    for cancer, order in [("PDAC", pdac_order), ("skin_SCC", skin_order)]:
        sub = panel_table(cancer, order, metric)
        ys = sub[metric].values
        y_all.extend([y for y in ys if not pd.isna(y)])

    if len(y_all) == 0:
        ymin, ymax = 0.0, 1.0
    else:
        ymin = min(y_all)
        ymax = max(y_all)
        yr = ymax - ymin
        if yr == 0:
            yr = max(abs(ymax) * 0.1, 1.0)
        ymin = ymin - 0.08 * yr
        ymax = ymax + 0.08 * yr

    ax.set_ylim(ymin, ymax)

    for cancer, order in [("PDAC", pdac_order), ("skin_SCC", skin_order)]:
        sub = panel_table(cancer, order, metric)

        xs = [x_positions[(cancer, lab)] for lab in order]
        ys = sub[metric].values

        mask = ~pd.isna(ys)
        xs_plot = np.array(xs)[mask]
        ys_plot = ys[mask]

        ax.scatter(
            xs_plot,
            ys_plot,
            s=42,
            facecolor="white",
            edgecolor="black",
            linewidth=1.0,
            zorder=3
        )

    tick_pos = [x_positions[k] for k in combined_order]
    tick_lab = [k[1] for k in combined_order]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lab, rotation=45, ha="right", fontsize=9)

    if pdac_order:
        pdac_mid = np.mean([x_positions[("PDAC", lab)] for lab in pdac_order])
        ax.text(
            pdac_mid, 1.02, "PDAC",
            transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=10
        )

    if skin_order:
        skin_mid = np.mean([x_positions[("skin_SCC", lab)] for lab in skin_order])
        ax.text(
            skin_mid, 1.02, "cSCC",
            transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=10
        )

    if pdac_order and skin_order:
        last_pdac = x_positions[("PDAC", pdac_order[-1])]
        first_skin = x_positions[("skin_SCC", skin_order[0])]
        divider = (last_pdac + first_skin) / 2
        ax.axvline(divider, color="black", linestyle="--", linewidth=0.8, alpha=0.6)

    ax.set_ylabel(ylabel, fontsize=10)
    ax.tick_params(axis="y", labelsize=9)

    ax.text(
        -0.10, 1.03, panel_label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="bottom", ha="left"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)

# -----------------------------
# build figure
# -----------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=300)

draw_metric_panel(axes[0], "alpha", "Attenuation coefficient α", "A")
draw_metric_panel(axes[1], "interface_fraction", "Interface fraction", "B")
draw_metric_panel(axes[2], "I_bal", r"Balance integral $I_{bal}$", "C")

plt.tight_layout()

png_path = OUTDIR / "Figure4_CJ1_7_final_dotonly_evaluable_cSCC.png"
pdf_path = OUTDIR / "Figure4_CJ1_7_final_dotonly_evaluable_cSCC.pdf"

fig.savefig(png_path, bbox_inches="tight", dpi=300)
fig.savefig(pdf_path, bbox_inches="tight")
plt.show()

print("\n[saved]")
print(png_path)
print(pdf_path)

print("\n[metric ranges used]")
for col in metric_cols:
    vals = fig_df[col].dropna()
    if len(vals) > 0:
        print(f"{col}: min={vals.min():.6g}, max={vals.max():.6g}, median={vals.median():.6g}")
    else:
        print(f"{col}: no data")