# MANIFESTO

## Identity
ISTZ is a manifest-governed computational package for quantifying immune–stromal transition/interface patterns in spatial transcriptomics data.

## Core purpose
The package is designed to provide a stable and interpretable workflow for:
- loading processed spatial transcriptomics samples
- computing immune/stromal transition-related metrics
- exporting standardized result tables
- generating figure-ready outputs
- maintaining explicit dataset provenance and label control

## Primary design rule
The package is governed by manifest-first design.
Code, data paths, labels, and outputs must follow the declared package structure and registry rules rather than ad hoc notebook logic.

## Authoritative files
1. MANIFESTO.md
2. config/dataset_registry.csv
3. config/analysis_config.yaml

## Input policy
Inputs are processed per-sample h5ad files.
Large raw public archives are not bundled into the package.

## Output policy
Outputs must be written into structured result folders and should include:
- sample-level results
- cancer-level summary
- QC report
- optional figure outputs

## Label policy
Current final labels are used for reporting and plotting.
Older labels may be retained only for traceability in the dataset registry.

## Provenance policy
Every included sample must have an explicit provenance record in the dataset registry and provenance notes.

## Execution policy
Primary execution target is Google Colab.

## Exclusion policy
The package should exclude:
- redundant legacy code
- failed exploratory outputs
- duplicated figures
- unlabeled or provenance-uncertain files without annotation
