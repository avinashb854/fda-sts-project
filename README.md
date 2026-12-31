# FAERS Pharmacovigilance Network Analysis
[![Python CI](https://github.com/avinashb854/fda-sts-project/actions/workflows/python-app.yml/badge.svg)](https://github.com/avinashb854/fda-sts-project/actions/workflows/python-app.yml) [![GitHub Release](https://img.shields.io/github/v/release/avinashb854/fda-sts-project)](https://github.com/avinashb854/fda-sts-project/releases) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/avinashb854/fda-sts-project/blob/main/LICENSE)

**Regeneron STS Research Project**
![Bridge Drug Network Topology](bridge_network_overview.png)
![Polypharmacy Signal Validation](polypharmacy_comparison.png)

## Overview
This repository contains a reproducible computational pipeline for analyzing multi-drug co-occurrence reports from the FDA Adverse Event Reporting System (FAERS; transitioned into the FDA Adverse Event Monitoring System, [AEMS](https://www.fda.gov/drugs/surveillance-post-drug-approval-activities/fda-adverse-event-monitoring-system-aems), on March 11, 2026). It models co-reported medications as a topological graph to evaluate whether network structure helps predict severe adverse drug events (ADEs).

Specifically, this project tests a "Bridge Drug" hypothesis (measuring each drug's node degree divided by its local triangle count plus one, `degree / (triangles + 1)`, used as a proxy for broad connectivity across disparate drug groups relative to local clustering) against non-linear baseline features.

## Key Findings
- **Cohort:** 883 mapped drugs stratified by median report complexity (7.17 co-reported drugs/report).
- **Regime-Dependent Signal:** The Bridge topology signal acts as an effect modifier. In simple regimens (≤ 7.17 co-reported drugs/report), Bridge features show no statistically significant improvement over a non-linear degree baseline.
- **High-Polypharmacy Efficacy:** In complex regimens (> 7.17 co-reported drugs/report), adding Bridge features improves predictive ROC-AUC (+0.0142 AUC vs. baseline across non-overlapping 5-Fold Stratified CV, p < 0.0001).
- **Robustness to Complexity Confounding:** Under residual covariate control alongside patient report complexity, Bridge features retain a positive gain (+0.0127 AUC, p = 2.54e-05), consistent with the topological signal capturing network structure beyond simple polypharmacy volume.

## Top 10 Bridge Drugs
Mapped from the co-occurrence graph using `degree / (triangles + 1)`:

| Rank | Drug (FAERS Name) |
| --- | --- |
| 1 | `CALCIUM\VITAMIN D` |
| 2 | `WELLBUTRIN XL` |
| 3 | `HUMAN CYTOMEGALOVIRUS IMMUNE GLOBULIN` |
| 4 | `KARDEGIC` |
| 5 | `REMIBRUTINIB` |
| 6 | `XCOPRI` |
| 7 | `TAMIFLU` |
| 8 | `PYRIDOXINE` |
| 9 | `COENZYME Q10` |
| 10 | `PEPCID` |

Clinically, these high-degree, low-clustering connectors align with three patterns across unrelated specialties: **systemic side-effect mitigators** (e.g., `PEPCID`), **ubiquitous co-therapies/supplements** (e.g., `CALCIUM\VITAMIN D`, `COENZYME Q10`), and **complex comorbidity hubs** (e.g., `WELLBUTRIN XL`, `XCOPRI`).

## Setup
Clone the repository and install the required Python packages:

```bash
git clone [https://github.com/avinashb854/fda-sts-project.git](https://github.com/avinashb854/fda-sts-project.git)
cd fda-sts-project
pip install -r requirements.txt
```

## How to Run the Pipeline

### Method 1: Reproducing the Analysis (Recommended)
Pre-processed artifacts are provided via GitHub Releases so the analysis can be reproduced without parsing raw adverse-event JSON files:
1. Download `v1.0_Data_Artifacts.zip` from the [**Releases**](https://github.com/avinashb854/fda-sts-project/releases) tab.
2. Extract its contents (`clean_interactions.csv`, `.pt` tensors, and `.json` mapping) directly into the repository root folder.
3. Open and run `FDA_STS_Final_Pipeline.ipynb` to reproduce the network analysis and ROC-AUC evaluations.

### Method 2: From Scratch (Raw Data Ingestion)
1. Download bulk zipped JSON drug adverse event data from the [openFDA `/drug/event` download page](https://open.fda.gov/apis/drug/event/download/). Extract the JSON file and save it as `raw_fda_data.json` in the repository root. *(Note: the FDA's direct quarterly extract files at [fis.fda.gov](https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html) are distributed in ASCII and XML formats rather than JSON.)*
2. Run `python clean_fda_data.py` to normalize drug names, filter polypharmacy cases, and generate `clean_interactions.csv`.
3. Run `python build_clinical_dataset.py` to extract features and generate the `.pt` tensor and `.json` mapping files (with graph topology and severity thresholding restricted strictly to training folds so test folds remain unseen).
4. Open and run `FDA_STS_Final_Pipeline.ipynb`.

## Repository Structure
- `clean_fda_data.py`: Normalizes raw JSON records (`strip().upper()`), filters polypharmacy cases, and exports `clean_interactions.csv`.
- `build_clinical_dataset.py`: Builds drug-level features, graph metrics, `.pt` tensors, and drug-name `.json` mappings.
- `FDA_STS_Final_Pipeline.ipynb`: Main analysis notebook running cross-platform via `pathlib.Path.cwd()` with non-overlapping 5-Fold Stratified CV.
- `requirements.txt`: Python package dependencies.
- `.github/workflows/python-app.yml`: Automated GitHub Actions syntax check (`py_compile`) on pushes and pull requests.
- `LICENSE`: MIT License.

## Limitations & Disclaimer
- **No Causal Inference:** Spontaneous adverse-event reports are observational and cannot prove that a specific drug or drug combination caused an adverse event.
- **Reporting Bias:** FAERS/AEMS data is subject to underreporting, duplicate submissions, and differences in prescribing volume across patient populations.
- **Research Use Only:** This repository is an academic research pipeline, not clinical or medical advice.

## License
Distributed under the [MIT License](LICENSE).
