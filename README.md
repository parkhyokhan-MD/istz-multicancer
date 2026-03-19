# ISTZ multicancer analysis package

This repository contains the analysis package used for the study:

**Spatial quantification of immune-stromal transition zones across multiple cancers**

**Author:** Hyokhan Park, MD  
**Affiliation:** Department of Pediatrics, Hallym University Dongtan Sacred Heart Hospital, Hallym University College of Medicine, Hwaseong, Korea

## Overview

This package contains code, configuration files, validation workflows, figure builders, and processed summary outputs for the analysis of immune-stromal transition zones (ISTZs) across multiple public spatial transcriptomic datasets.

The repository is intended as a reproducible research companion package for the manuscript. It focuses on:

- primary multicancer ISTZ analysis
- validation workflows
- manuscript figure generation
- processed summary outputs used for reporting

## Repository structure

- `code/` : main pipeline, validation scripts, and figure builders
- `config/` : analysis configuration and cleaned dataset registry
- `docs/` : provenance notes
- `results/tables/` : latest processed summary tables
- `results/validation/` : validation summary outputs
- `results/figures/` : manuscript figure files

## Main outputs

The main summary tables are located in `results/tables/`:

- `main_results_latest.csv`
- `cancer_summary_latest.csv`
- `quality_control_report_latest.csv`
- `sample_manifest_used_latest.csv`

Validation summary outputs are located in `results/validation/`.

## Data sources

This study used publicly available spatial transcriptomic datasets described in the manuscript. This repository does not redistribute the full original raw datasets. Users should obtain source datasets from the original public repositories and prepare input files as described in the manuscript and supporting documentation.

Dataset provenance notes are provided in:

- `docs/provenance_notes.md`

## Running the analysis

The primary workflow is organized around the code in `code/`, with `run_pipeline.py` serving as the main pipeline entry point. Validation workflows and manuscript figure scripts are provided separately.

Because this public package excludes large local input files such as `.h5ad` data objects, users may need to adapt input paths and local environment settings before execution.

Some scripts retain Colab/Google Drive-oriented path conventions from the original working environment and may require local path adaptation before execution.

## Validation components

This package includes validation workflows for:

- fixed vs semi gene-program comparison
- leave-one-gene-out analysis
- bootstrap resampling

## Notes

This public package is a lightweight distribution prepared for repository sharing and manuscript support. Large local data objects and intermediate working files are intentionally excluded.

## Citation

Please cite the associated manuscript and this repository/package when using these materials.
