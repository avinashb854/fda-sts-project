# FAERS Pharmacovigilance Network Analysis
**Regeneron STS Research Project**

## Overview
This repository contains the computational pipeline for analyzing the FDA Adverse Event Reporting System (FAERS). The project investigates whether multi-drug interactions can be represented as a topological graph to better predict severe adverse drug events (ADEs). 

Specifically, this research evaluates a novel "Bridge Drug" hypothesis—testing whether a drug's ratio of broad connectivity to local clustering (`degree / (triangles + 1)`) can outperform standard baseline features in predicting severe clinical outcomes.

## Key Findings
* **Cohort:** 883 mapped drugs stratified by median report complexity (7.17 co-reported drugs/report).
* **Regime-Dependent Signal:** The "Bridge" topology signal acts as an effect modifier. In simple regimens (≤ 7.17 drugs), the signal is statistically insignificant compared to a non-linear degree baseline.
* **High-Polypharmacy Efficacy:** In complex regimens (> 7.17 drugs), the Bridge features significantly improve predictive ROC-AUC (+0.0142 AUC, 22/25 CV wins, p < 0.0001).
* **Robust to Confounding:** The performance gain survives strict residual covariate control when tested alongside average patient complexity (+0.0127 AUC, p = 2.54e-05), proving the topological signal captures unique network characteristics beyond simple polypharmacy bias.
* Note: To run this pipeline from scratch, you must download the raw FAERS Quarterly Data Extract from the FDA website, rename it to raw_fda_data.json, and place it in the root directory.
