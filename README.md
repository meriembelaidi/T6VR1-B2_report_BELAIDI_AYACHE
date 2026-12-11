# T6 Bike Sharing – KNN Regressor (pair T6VR1-B2, group G1)

Predicting hourly Seoul bike-rental demand (`Rented Bike Count`) with a
K-Nearest-Neighbours regressor. Course: Programming for Data Science,
M1 Data Science, University of Algiers 1.

Authors: BELAIDI Meriem, AYACHE Farah

## Repository content

```
.
├── notebook.ipynb
├── requirements.txt      # pinned package versions
├── README.md
├── data/
│   ├── SeoulBikeData.csv     # raw dataset
│   └── dataset_clean.csv     # cleaned data
└── results/
    ├── results.csv               # one row per experiment
    ├── tuning_cv_results.csv     # grid search details
    ├── step7_test_evaluation.csv, test_comparison.csv
    ├── step8_split_summary.csv, step8_split_folds.csv
    ├── step9_ablation_results.csv, step9_ablation_test.csv
    └── *.png                     # figures used in the report
```

## How to run

1. Create an environment (Python 3.12 or newer) and install the packages:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   pip install jupyter
   ```

2. **Start Jupyter from the project folder** (the notebook builds its paths
   from the current working directory, so `data/SeoulBikeData.csv` must be
   found at `./data/`):

   ```bash
   cd <project folder>
   jupyter notebook notebook.ipynb
   ```

3. Run all cells from top to bottom (Kernel > Restart & Run All).
   The whole run takes well under a minute.

## What the notebook does (in order)

1. Exploratory analysis of the raw data.
2. Cleaning and preprocessing: closed hours removed, features built,
   leakage-safe pipeline (median imputation, MinMax scaling, one-hot Seasons).
3. Reference split: GroupKFold by day, 5 folds; fold 1 is the independent test set.
4. Baseline (mean predictor) and default KNN.
5. Scaling experiment (none / MinMax / Standard).
6. Hyperparameter tuning (`n_neighbors`, `weights`) on training data only.
7. Required split experiments: random KFold, chronological split,
   leave-one-season-out.
8. Ablation study (without Hour and Seasons).
9. Final export of all results to `results/results.csv`.

## Reproducibility

- Random seed: `RANDOM_STATE = 42`. KNN and GroupKFold are deterministic, so
  all metrics are identical on every run; only the fit/predict times change
  slightly between runs.
- The results in `results/` and the report were produced with the package
  versions listed in `requirements.txt`.
- The notebook overwrites `data/dataset_clean.csv` and the files in `results/`.

## Main result (reference protocol, GroupKFold by day, 5 folds)

KNN (k = 7, distance weighting, MinMax scaling): MAE 208.95 ± 4.76,
RMSE 317.57, R² 0.755 (mean over folds). On the independent test fold:
MAE 205.07, RMSE 312.14, R² 0.771.
