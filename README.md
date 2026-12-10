# From Tables to Text: Machine Learning and Language Models for Coronary Artery Disease Prediction on Merged Clinical Data

Course project for **CISC 5800 Machine Learning (Fall 2026), Fordham University**
Author: Muhammad Zawad Mahmud

This repository contains the code and data for a study that predicts coronary artery disease (CAD) from 12 routine clinical features. Two public datasets are merged into one dataset of 1,303 patients. On a single fixed test set, the study compares classical machine learning models, deep learning models, tabular foundation models (TabPFN, TabICL) and BERT-family language models fine-tuned on patients written as text. The best ML model is explained with SHAP and LIME.

---

## Key results

All models are tested on the same 261 patients (20% stratified hold-out). CV = 5-fold cross-validation accuracy on the training data.

| Model | Family | Precision | Recall | F1 | Accuracy (%) | CV (%) |
|---|---|---|---|---|---|---|
| **TabPFN** | Tabular foundation | 0.965 | 0.944 | 0.954 | **95.02** | **93.38** |
| TabICL | Tabular foundation | 0.965 | 0.944 | 0.954 | 95.02 | 92.61 |
| **XGBoost** | ML | 0.958 | 0.944 | 0.951 | 94.64 | 92.32 |
| Gradient Boosting | ML | 0.964 | 0.938 | 0.951 | 94.64 | 92.22 |
| Stacking (GB + RF + SVM → LR) | ML | 0.971 | 0.931 | 0.950 | 94.64 | 92.03 |
| **BioBERT** | Language model | 0.970 | 0.903 | 0.935 | 93.10 | – |
| MLP | Deep learning | 0.927 | 0.882 | 0.904 | 89.66 | – |

The full results for every model are in the notebook outputs.

---

## Repository structure

```
.
├── 1_EDA.ipynb                 # load, harmonize and merge the datasets; EDA; fixed train/test split
├── 2_ML_Models.ipynb           # feature selection, 9 ML models + stacking (GridSearchCV, 5-fold CV)
├── 3_DL_Tab_Models.ipynb       # MLP, 1D-CNN, FT-Transformer, TabNet, TabPFN, TabICL
├── 4_LLM_Models.ipynb          # tabular-to-text conversion; BERT, BioBERT, ClinicalBERT
├── 5_XAI_XGBoost.ipynb         # SHAP and LIME on XGBoost
└── data/
    ├── Cardiovascular_Disease_Dataset.csv    # India dataset (raw)
    └── CAD_merged_Cleveland_India.csv        # merged dataset with the fixed `split` column
```

---

## Data

| Dataset | Patients | Source |
|---|---|---|
| UCI Heart Disease (Cleveland) | 303 | Janosi et al., UCI Machine Learning Repository, [doi:10.24432/C52P4X](https://doi.org/10.24432/C52P4X) |
| Cardiovascular Disease Dataset (India) | 1,000 | Doppala & Bhattacharyya, Mendeley Data V1, [doi:10.17632/dzz48mvjht.1](https://doi.org/10.17632/dzz48mvjht.1) |

Notebook 1 downloads the Cleveland data automatically through `ucimlrepo`. The India CSV must be placed in the project folder (see Setup). Please cite both sources if you use the data, and check each source page for its licence terms.

**Harmonization (Notebook 1)**
- The India columns are renamed to the UCI names.
- India chest pain type (coded 0–3) is shifted to the UCI coding (1–4).
- Cholesterol and ST slope values of 0 in the India data are treated as missing.
- A record is labeled CAD if `num > 0` (Cleveland) or `target = 1` (India).
- No exact duplicate records were found. The merged dataset has 1,303 patients, 719 of them with CAD (55.2%).

**The 12 shared features:** age, sex, chest pain type, resting blood pressure, serum cholesterol, fasting blood sugar > 120 mg/dL, resting ECG, maximum heart rate, exercise-induced angina, ST depression (oldpeak), ST slope, and the number of major vessels colored by fluoroscopy.

**Fixed split:** `CAD_merged_Cleveland_India.csv` has a `split` column (`train` = 1,042, `test` = 261), made by an 80/20 split stratified on CAD × hospital with seed 42. Every notebook reads this column, so all models are tested on exactly the same patients.

---

## Setup

All notebooks were run on **Google Colab Pro**.

1. **Create the project folder** in Google Drive: `MyDrive/CAD_Project/`.
2. **Copy `data/Cardiovascular_Disease_Dataset.csv`** into that folder. Notebook 1 writes the merged CSV there. To skip Notebook 1, copy `data/CAD_merged_Cleveland_India.csv` there as well.
3. **Choose the runtime:** Notebooks 3 and 4 need a **GPU** (a T4 is enough; an L4 or A100 is faster). Notebooks 1, 2 and 5 run on CPU.
4. **Add the TabPFN token** (Notebook 3 only):
   - Create an account at [Prior Labs](https://priorlabs.ai), accept the TabPFN licence, and copy your API token.
   - In Colab, open **Secrets** (the key icon on the left), add a secret named `TABPFN_TOKEN`, paste the token, and turn on **Notebook access**.
   - Never paste the token into a code cell.
5. **BERT models** (Notebook 4): put the model folders `bert-base-cased`, `biobert-base-cased-v1.1` and `clinical-bert-cased` in `CAD_Project/`. If a folder is missing, the notebook downloads the model from Hugging Face instead (`bert-base-cased`, `dmis-lab/biobert-base-cased-v1.1`, `emilyalsentzer/Bio_ClinicalBERT`).

Each notebook installs the extra packages it needs in its first cell (`ucimlrepo`, `tabpfn`, `tabicl`, `pytorch-tabnet`, `datasets`, `accelerate`, `shap`, `lime`).

---

## Run order and outputs

| Notebook | Main outputs (in `CAD_Project/`) | Results |
|---|---|---|
| `1_EDA` | `CAD_merged_Cleveland_India.csv`, `figures_eda/` | Merged dataset, split, EDA figures |
| `2_ML_Models` | `results_ml/` (results, best hyperparameters, feature selection tables, figures) | ML performance, tuned hyperparameters, feature selection comparison |
| `3_DL_Tab_Models` | `results_dl/` (`dl_tab_results.csv`, training curves, figures) | Deep learning and tabular foundation model performance |
| `4_LLM_Models` | `llm_data/` (train/val/test text), `results_llm/` | Language model performance |
| `5_XAI_XGBoost` | `results_xai/` (SHAP values, LIME weights, figures) | SHAP and LIME explanations |

Run Notebook 1 first. Notebooks 2–5 only need the merged CSV, so they can run in any order after that.

---

## Avoiding data leakage

- **One split, made once:** the `split` column is created in Notebook 1, and the test set is used only for the final evaluation.
- **Preprocessing inside the pipeline:** imputation, scaling and one-hot encoding sit in a scikit-learn `Pipeline`. They are fitted on the training data and refitted inside every cross-validation fold.
- **Training-only statistics:** outlier bounds (1.5 × IQR) and feature selection rankings (mutual information, Fisher score, L1) are computed on the training data only.
- **Validation sets come from training data:** deep learning models hold out 15% of the training data and language models 10%, for early stopping and checkpoint selection. Test curves are plotted for monitoring only.

---

## Reproducibility

- All splits and models use seed 42.
- The ML results (Notebook 2) and the XAI model (Notebook 5) are deterministic. Notebook 5 rebuilds XGBoost and checks that it reproduces the test accuracy of Notebook 2.
- The deep learning and language models are trained on a GPU, so rerunning Notebooks 3 and 4 can change their results slightly.
