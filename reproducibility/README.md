Reproducibility Instructions for SOM-Stacking Credit Risk Framework

This repository provides all the source code, data, and configuration files required to reproduce the experimental results presented in the paper: Credit Scoring Enhancement via Ensemble Learning
and Self-Organizing Map-Based Feature
Transformation.

The framework is complex, involving three core phases (SOM Transformation, Model Stacking, and Threshold Optimization) applied to five distinct credit datasets. The analysis is consolidated into a single entry point for guaranteed reproducibility.

⚙️ 1. Environment Setup

The analysis requires Python 3.12.8 and is managed via a Conda environment to ensure precise dependency control.

A. Create the Conda Environment

Use the provided environment.yml file to create the exact environment used for development:

conda env create -f environment.yml
conda activate credit-scoring-repro


This environment includes all necessary libraries:

numpy, pandas, scipy, scikit-learn, xgboost, minisom, imbalanced-learn, matplotlib, seaborn

📁 2. Data Preparation

All datasets are publicly available. See data/README.md for download links and instructions.

Place all downloaded files inside the data/ folder. Ensure the filenames match those expected by the scripts (e.g., german.csv, australian.csv, etc.).

▶️ 3. Running the Experiments

The scripts are organized by phase and dataset:

scripts/
├── baseline/
├── som/
└── final/


Each script is named as {dataset}_{phase}.py, for example:

australian_base.py
australian_self_organizing_maps.py
australian_final_model.py

Execution Instructions

Run the scripts one by one in the following order:

Baseline models: scripts/baseline/*.py

SOM Transformation: scripts/som/*.py

Final models: scripts/final/*.py

Each script prints evaluation metrics automatically:

Accuracy, Precision, Recall, F1-score, Specificity, ROC AUC, PR AUC

No CSV files are included in this repository; running the scripts generates the results.

💻 4. System Information

Experiments were originally run on:

Intel Core i7-7700HQ
16 GB RAM
Windows 10 Professional
Python 3.12.8

The provided Conda environment ensures reproducibility on any compatible system.

📩 5. Contact

For questions regarding reproducibility, please contact the authors of the paper.