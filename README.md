
# Stellar Object Classification Using Logistic Regression

A machine learning classification project that categorizes celestial objects into **Stars**, **Galaxies**, and **Quasi-Stellar Objects (QSOs)** using observational data from the Sloan Digital Sky Survey (**SDSS17**).

## Overview
Automated classification of astronomical survey data is essential as observation volumes grow too large for manual analysis. Using photometric magnitudes (`u`, `g`, `r`, `i`, `z`), sky coordinates (`alpha`, `delta`), and `redshift`, this project builds an interpretable multiclass **Logistic Regression** classifier (using a One-vs-Rest strategy with L2 regularization and the `lbfgs` solver) and compares its performance against Random Forest and Support Vector Machine (RBF Kernel) baselines.

## Dataset & Preprocessing
- **Dataset:** Stellar Classification Dataset (SDSS17) from Kaggle, derived from Sloan Digital Sky Survey observations.
- **Data Cleaning:** Verified data completeness and removed non-informative identifier and metadata columns (such as object IDs, plate numbers, fiber IDs, and run-related attributes) to avoid noise.
- **Feature Engineering & Scaling:** Encoded categorical target classes numerically via `LabelEncoder` and standardized continuous features (`u`, `g`, `r`, `i`, `z`, `alpha`, `delta`, and `redshift`) using `StandardScaler`.
- **Train-Test Split:** Split the dataset **80:20** with stratification to preserve class proportions across training and testing sets.

## Exploratory Data Analysis & Visualizations
- Inspected feature distributions, summary statistics, correlations, and class-wise differences—especially `redshift` and photometric bands for separating stars, galaxies, and QSOs.
- Generated correlation heatmaps, pair plots, violin plots, KDE plots, histograms, and ROC curves to analyze feature interactions and class separability.

## Model Results & Comparison
Evaluated on the test set across multiple metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Log Loss) to ensure a balanced assessment beyond accuracy alone:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Log Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.95 | 0.94 | 0.95 | 0.94 | 0.98 | 0.12 |
| **Random Forest** | 0.97 | 0.96 | 0.97 | 0.96 | 0.99 | 0.08 |
| **Support Vector Machine (RBF Kernel)** | 0.97 | 0.96 | 0.97 | 0.96 | 0.99 | 0.09 |

### Key Findings
- **Logistic Regression** achieved **0.95 accuracy** and **0.98 ROC-AUC** while keeping strong interpretability, fast training, and low computational overhead.
- Most misclassifications occurred between **Galaxies** and **QSOs** due to overlapping redshift ranges and similar photometric traits, whereas **Stars** showed the clearest separation.
- While Random Forest and RBF SVM achieved slightly higher scores (**0.97 accuracy**, **0.99 ROC-AUC**), Logistic Regression remained a strong, transparent baseline model.

## Limitations & Future Work
- **Limitations:** Logistic Regression assumes linear decision boundaries, can be sensitive to outliers/noise in observational data, and faces partial overlap between galaxies and QSOs.
- **Future Work:** Explore polynomial features, dimensionality reduction (such as PCA), and models like Gradient Boosting or Neural Networks while weighing performance gains against interpretability.
