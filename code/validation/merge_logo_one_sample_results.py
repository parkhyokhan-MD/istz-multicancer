from pathlib import Path
from datetime import datetime
import pandas as pd

BASE = Path("/content/drive/MyDrive/ISTZ_package")
VAL = BASE / "results" / "validation"
OUT = VAL / "logo_merged"
OUT.mkdir(parents=True, exist_ok=True)

ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
SUCCESS_LIKE = {"success", "success_like", "ok", "usable"}

raw_files = sorted(VAL.glob("logo_one_sample_*/logo_one_sample_raw_*.csv"))
print(f"[found raw files] {len(raw_files)}")

if not raw_files:
    raise SystemExit("no logo_one_sample_raw files found")

latest_by_sample = {}

for f in raw_files:
    try:
        df = pd.read_csv(f, nrows=1)
        if df.empty or "sample" not in df.columns:
            print(f"[skip invalid raw] {f}")
            continue

        sample = str(df.loc[0, "sample"]).strip()
        mtime = f.stat().st_mtime

        if (sample not in latest_by_sample) or (mtime > latest_by_sample[sample]["mtime"]):
            latest_by_sample[sample] = {"path": f, "mtime": mtime}

    except Exception as e:
        print(f"[skip read error] {f}: {e}")

if not latest_by_sample:
    raise SystemExit("no valid raw files found after sample parsing")

print("\n[latest raw selected per sample]")
for sample, info in sorted(latest_by_sample.items()):
    print(f"{sample} -> {info['path'].name}")

raw_list = []
for sample, info in latest_by_sample.items():
    raw_list.append(pd.read_csv(info["path"]))

raw_df = pd.concat(raw_list, ignore_index=True)

raw_df["status_norm"] = raw_df["status"].astype(str).str.lower().str.strip()
raw_df["is_success_like"] = raw_df["status_norm"].isin(SUCCESS_LIKE)

raw_path = OUT / f"logo_merged_raw_latest_per_sample_{ts}.csv"
raw_latest = OUT / "logo_merged_raw_latest_per_sample.csv"
raw_df.to_csv(raw_path, index=False)
raw_df.to_csv(raw_latest, index=False)

print("\n[saved merged raw]")
print(raw_path)
print(raw_latest)

raw_clean_df = raw_df[raw_df["is_success_like"]].copy()

raw_clean_path = OUT / f"logo_merged_raw_clean_latest_per_sample_{ts}.csv"
raw_clean_latest = OUT / "logo_merged_raw_clean_latest_per_sample.csv"
raw_clean_df.to_csv(raw_clean_path, index=False)
raw_clean_df.to_csv(raw_clean_latest, index=False)

print("\n[saved merged clean raw]")
print(raw_clean_path)
print(raw_clean_latest)

summary_df = (
    raw_df.groupby(["sample", "cancer"], as_index=False)
          .agg(
              total_runs=("sample", "size"),
              success_runs=("is_success_like", "sum"),
          )
          .sort_values(["cancer", "sample"])
          .reset_index(drop=True)
)

summary_path = OUT / f"logo_merged_summary_latest_per_sample_{ts}.csv"
summary_latest = OUT / "logo_merged_summary_latest_per_sample.csv"
summary_df.to_csv(summary_path, index=False)
summary_df.to_csv(summary_latest, index=False)

print("\n[saved summary]")
print(summary_path)
print(summary_latest)

print("\n[final latest-per-sample summary]")
print(summary_df.to_string(index=False))
