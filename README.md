# FAERS Pharmacovigilance Network Analysis
**Regeneron STS Research Project**

## Overview
This repository contains the computational pipeline for analyzing the FDA Adverse Event Reporting System (FAERS). The project investigates whether multi-drug interactions can be represented as a topological graph to better predict severe adverse drug events (ADEs). 

Specifically, this research evaluates a novel "Bridge Drug" hypothesis—testing whether a drug's ratio of broad connectivity to local clustering (`degree / (triangles + 1)`) can outperform standard baseline features in predicting severe clinical outcomes.

## How to Run the Pipeline
To reproduce this research from scratch, execute the files in this exact order:
1. Download the raw FAERS Quarterly Data Extract, rename it to `raw_fda_data.json`, and place it in the main folder.
2. Run `clean_fda_data.py` to filter polypharmacy cases and generate `clean_interactions.csv`.
3. Run `build_clinical_dataset.py` to extract features and generate the `.pt` tensor files.
4. Open and run `FDA_STS_Final_Pipeline.ipynb` to view the final network analysis and ROC-AUC evaluations.

## Key Findings
* **Cohort:** 883 mapped drugs stratified by median report complexity (7.17 co-reported drugs/report).
* **Regime-Dependent Signal:** The "Bridge" topology signal acts as an effect modifier. In simple regimens (≤ 7.17 drugs), the signal is statistically insignificant compared to a non-linear degree baseline.
* **High-Polypharmacy Efficacy:** In complex regimens (> 7.17 drugs), the Bridge features significantly improve predictive ROC-AUC (+0.0142 AUC, 22/25 CV wins, p < 0.0001).
* **Robust to Confounding:** The performance gain survives strict residual covariate control when tested alongside average patient complexity (+0.0127 AUC, p = 2.54e-05), proving the topological signal captures unique network characteristics beyond simple polypharmacy bias.
* Note: To run this pipeline from scratch, you must download the raw FAERS Quarterly Data Extract from the FDA website, rename it to raw_fda_data.json, and place it in the root directory.
