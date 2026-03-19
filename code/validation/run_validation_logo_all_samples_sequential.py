from pathlib import Path
import subprocess
import sys
import pandas as pd

BASE = Path("/content/drive/MyDrive/ISTZ_package")
CODE = BASE / "code"
MAIN = BASE / "results" / "tables" / "main_results_latest.csv"

df = pd.read_csv(MAIN)
samples = (
    df[(df["mode"] == "fixed") & (df["status"] == "success")]["sample"]
    .drop_duplicates()
    .tolist()
)

print("fixed-success samples:")
for s in samples:
    print(" -", s)

for i, sample in enumerate(samples, start=1):
    print(f"\n[{i}/{len(samples)}] RUN {sample}")
    cmd = [
        sys.executable,
        str(CODE / "run_validation_logo_one_sample.py"),
        "--sample",
        str(sample),
    ]
    res = subprocess.run(cmd, text=True, capture_output=True)

    print("STDOUT:")
    print(res.stdout)

    if res.returncode != 0:
        print("STDERR:")
        print(res.stderr)
        print(f"FAILED: {sample}")
    else:
        print(f"OK: {sample}")

print("\nALL DONE")
