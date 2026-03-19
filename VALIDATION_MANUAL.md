# Validation Manual

Validation should be run step-by-step 

This project uses four separate validation run scripts:

1. fixed vs semi
2. LOGO sequential
3. LOGO merge
4. bootstrap

Because the LOGO step can be computationally heavy in Colab environments, the sequential LOGO run and the merge step are intentionally separated.

---

## Recommended environment

Validation should be run **after launching the standard analysis morning starter** in the same Colab session.

If running in Colab, use the shell commands below.

---

## Step 1. Fixed vs semi

```bash
!PYTHONPATH="/content/drive/MyDrive/ISTZ_package/code:/content/drive/MyDrive/ISTZ_package/code/validation:$PYTHONPATH" /usr/bin/python3 /content/drive/MyDrive/ISTZ_package/code/validation/run_validation_fixed_vs_semi.py
```

Expected output directory:

- `/content/drive/MyDrive/ISTZ_package/results/validation/fixed_vs_semi_YYYY-MM-DD_HH-MM-SS/`

Main summary file:

- `fixed_vs_semi_summary_latest.csv`

---

## Step 2. LOGO sequential

Before running the sequential LOGO script in Colab, copy the one-sample runner into the parent `code/` directory and set `PYTHONPATH`.

Run this preparation cell first:

```python
from pathlib import Path
import shutil
import os

BASE = Path("/content/drive/MyDrive/ISTZ_package")
CODE = BASE / "code"
VAL = CODE / "validation"

src = VAL / "run_validation_logo_one_sample.py"
dst = CODE / "run_validation_logo_one_sample.py"

if not dst.exists():
    shutil.copy2(src, dst)
    print("copied:", dst)
else:
    print("already exists:", dst)

prev = os.environ.get("PYTHONPATH", "")
extra = f"{CODE}:{VAL}"
os.environ["PYTHONPATH"] = extra if not prev else f"{extra}:{prev}"
print("PYTHONPATH =", os.environ["PYTHONPATH"])
```

Then run the sequential LOGO step:

```bash
!PYTHONPATH="/content/drive/MyDrive/ISTZ_package/code:/content/drive/MyDrive/ISTZ_package/code/validation:$PYTHONPATH" /usr/bin/python3 /content/drive/MyDrive/ISTZ_package/code/validation/run_validation_logo_all_samples_sequential.py
```

Expected output directories:

- `/content/drive/MyDrive/ISTZ_package/results/validation/logo_one_sample_SAMPLE_TIMESTAMP/`

Each sample directory should contain:

- `logo_one_sample_raw_*.csv`
- `logo_one_sample_summary_*.csv`

Notes:

- LOGO is run sample-by-sample.
- This step may take substantial time in Colab.
- Some samples may show partial evaluability if removing a specific immune gene causes insufficient fixed immune gene availability.

---

## Step 3. LOGO merge

After all sequential LOGO runs are completed, merge the latest per-sample raw outputs.

```bash
!python /content/drive/MyDrive/ISTZ_package/code/validation/merge_logo_one_sample_results.py
```

Expected output directory:

- `/content/drive/MyDrive/ISTZ_package/results/validation/logo_merged/`

Main merged files:

- `logo_merged_raw_latest_per_sample.csv`
- `logo_merged_raw_clean_latest_per_sample.csv`
- `logo_merged_summary_latest_per_sample.csv`

The recommended final LOGO summary file is:

- `logo_merged_summary_latest_per_sample.csv`

---

## Step 4. Bootstrap

```bash
!PYTHONPATH="/content/drive/MyDrive/ISTZ_package/code:/content/drive/MyDrive/ISTZ_package/code/validation:$PYTHONPATH" /usr/bin/python3 /content/drive/MyDrive/ISTZ_package/code/validation/run_validation_bootstrap.py
```

Expected output directory:

- `/content/drive/MyDrive/ISTZ_package/results/validation/bootstrap_YYYY-MM-DD_HH-MM-SS/`

Main raw/latest file:

- `bootstrap_raw_latest.csv`

---

## Final files to check

After all validation steps are completed, check the following files:

### Fixed vs semi
- `fixed_vs_semi_summary_latest.csv`

### LOGO
- `logo_merged_summary_latest_per_sample.csv`

### Bootstrap
- `bootstrap_raw_latest.csv`

---

## Interpretation notes

- Fixed vs semi is intended to assess agreement between the primary fixed-mode analysis and the supportive semi-mode analysis.
- LOGO evaluates sensitivity to single-gene removal within the fixed immune/stromal programs.
- Bootstrap evaluates robustness under stronger gene-subset perturbation.
- Robustness should be interpreted as **metric-dependent**, not binary.
- In this framework, attenuation-related metrics such as `alpha` and `lambda` should be interpreted conservatively as integrated spatial summary measures rather than as strict mechanistic constants.

---

## Practical note for Colab users

If Colab becomes unstable during validation:

- keep `fixed vs semi` and `bootstrap` as separate runs
- run `LOGO sequential` independently
- run `LOGO merge` only after sequential LOGO completion

This stepwise structure is preferred over a single all-in-one validation starter.
