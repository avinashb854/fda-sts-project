# AERS Pharmacovigilance Network Analysis
[![Python CI](https://github.com/avinashb854/fda-sts-project/actions/workflows/python-app.yml/badge.svg)](https://github.com/avinashb854/fda-sts-project/actions/workflows/python-app.yml) ![GitHub Release](https://img.shields.io/github/v/release/avinashb854/fda-sts-project) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**Regeneron STS Research Project**

## Overview
This repository contains the computational pipeline for analyzing the FDA Adverse Event Reporting System (FAERS). The project investigates whether multi-drug interactions can be represented as a topological graph to better predict severe adverse drug events (ADEs).

Specifically, this research evaluates a novel "Bridge Drug" hypothesis—testing whether a drug's ratio of broad connectivity to local clustering (degree / (triangles + 1)) can outperform standard baseline features in predicting severe clinical outcomes.

## How to Run the Pipeline

### Method 1: Reproducing the Analysis (Recommended)
To ensure immediate reproducibility without needing to parse the massive raw FAERS dataset, pre-processed data artifacts have been provided in the repository releases.
1. Download `v1.0_Data_Artifacts.zip` from the **Releases** tab.
2. Extract the contents (`clean_interactions.csv`, `.pt` tensors, and `.json` mapping) directly into the main repository folder.
3. Open and run `FDA_STS_Final_Pipeline.ipynb` to view the final network analysis and ROC-AUC evaluations.

### Method 2: From Scratch (Raw Data Ingestion)
To run the entire pipeline from scratch:
1. Download the raw FAERS Quarterly Data Extract from the FDA website, rename it to `raw_fda_data.json`, and place it in the root directory.
2. Run `clean_fda_data.py` to filter polypharmacy cases and generate `clean_interactions.csv`.
3. Run `build_clinical_dataset.py` to extract features and securely generate the `.pt` tensor files strictly on training folds.
4. Run `FDA_STS_Final_Pipeline.ipynb`.

## Key Findings
* **Cohort:** 883 mapped drugs stratified by median report complexity (7.17 co-reported drugs/report).
* **Regime-Dependent Signal:** The "Bridge" topology signal acts as an effect modifier. In simple regimens (≤ 7.17 drugs), the signal is statistically insignificant compared to a non-linear degree baseline.
* **High-Polypharmacy Efficacy:** In complex regimens (> 7.17 drugs), the Bridge features significantly improve predictive ROC-AUC (+0.0142 AUC, outperforming baselines across non-overlapping 5-Fold Stratified CV, p < 0.0001).
* **Robust to Confounding:** The performance gain survives strict residual covariate control when tested alongside average patient complexity (+0.0127 AUC, p = 2.54e-05), proving the topological signal captures unique network characteristics beyond simple polypharmacy bias.
