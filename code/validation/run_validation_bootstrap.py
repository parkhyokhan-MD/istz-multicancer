from pathlib import Path
from datetime import datetime
from validation_bootstrap import run_bootstrap_validation

BASE = Path("/content/drive/MyDrive/ISTZ_package")
TABLE = BASE / "results" / "tables"
OUT = BASE / "results" / "validation"

ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
outdir = OUT / f"bootstrap_{ts}"
outdir.mkdir(parents=True, exist_ok=True)

run_bootstrap_validation(
    main_results_path=TABLE / "main_results_latest.csv",
    manifest_path=TABLE / "sample_manifest_used_latest.csv",
    outdir=outdir,
    timestamp=ts,
    mode="fixed",
    n_bootstrap=5,
    min_genes_per_program=4,
    random_seed=42,
)
print("done:", outdir)
