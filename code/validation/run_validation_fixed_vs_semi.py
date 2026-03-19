from pathlib import Path
from datetime import datetime
from validation_fixed_vs_semi import run_fixed_vs_semi_validation

BASE = Path("/content/drive/MyDrive/ISTZ_package")
TABLE = BASE / "results" / "tables"
OUT = BASE / "results" / "validation"

ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
outdir = OUT / f"fixed_vs_semi_{ts}"
outdir.mkdir(parents=True, exist_ok=True)

run_fixed_vs_semi_validation(
    main_results_path=TABLE / "main_results_latest.csv",
    outdir=outdir,
    timestamp=ts,
)
print("done:", outdir)
