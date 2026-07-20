# EDSS Prediction in Multiple Sclerosis using OCT Images

This repository contains the research code used to evaluate machine-learning models that predict the EDSS group approximately two years in advance from optical coherence tomography (OCT) measurements.

The main pipeline combines:

- anatomical measures extracted from OCT studies;
- a clinical cohort prepared in the preprocessing notebook;
- patient-grouped stratified cross-validation;
- hyperparameter selection and tuning;
- classifier comparison;
- an ensemble of the best models;
- selective classification, inter-eye agreement, and transition analysis.

> **Important:** this repository does not include clinical data, OCT studies, or the internal libraries that access them. The code is published to support inspection and methodological reproducibility, but it cannot be executed from a fresh clone without those resources and the required permissions.

## Objective

The target variable is `group_label`:

- `0`: future EDSS `< 3`;
- `1`: future EDSS `>= 3`.

The notebook `notebooks/data_preprocessing.ipynb` creates OCT-to-EDSS pairs within a window close to two years. For each reference OCT, it selects a valid later EDSS assessment and writes `ml_dataset_Task2_prediction2years.csv`.

The main pipeline uses the patient identifier and date to join that clinical CSV with the corresponding OCT measurements. All samples from the same patient remain in the same cross-validation fold to prevent information leakage between training and validation.

## Repository Contents

```text
.
├── README.md
├── definitions.py                 # Local path configuration; must be completed
├── environment.yml                # Conda environment with public dependencies
├── notebooks/
│   └── data_preprocessing.ipynb   # Clinical CSV generation
├── scripts/
│   ├── run_ml_classifiers_prediction.py
│   └── LASSO_feature_selection.py
└── results/                       # Reserved for experiment outputs
```

### Main Pipeline

[`scripts/run_ml_classifiers_prediction.py`](scripts/run_ml_classifiers_prediction.py) runs the complete experiment:

1. loads OCT measurements through internal libraries;
2. joins the clinical CSV by patient and date;
3. applies the selected feature preset;
4. generates `StratifiedGroupKFold` partitions;
5. tunes each classifier with `GridSearchCV`;
6. learns the decision threshold from out-of-fold predictions;
7. calculates per-fold and aggregate metrics;
8. creates an ensemble of the best models;
9. generates secondary analyses and saves the outputs.

### Feature Selection

[`scripts/LASSO_feature_selection.py`](scripts/LASSO_feature_selection.py) is an auxiliary analysis that combines:

- `ExtraTreesClassifier`;
- L1 logistic regression (LASSO);
- `SelectKBest`.

The script generates matrices and rankings of robust features. The `Task2` preset in the main pipeline contains the optimized feature selection used in the experiment.

## Requirements

- Windows, Linux, or macOS;
- Conda;
- Python 3.10;
- authorized access to the clinical and OCT data;
- internal libraries compatible with the code:
  - `study_dataset_lib`;
  - `upm_oct_dataset_utils`.

Public dependencies are declared in `environment.yml`

## Installation

Create and activate the environment:

```bash
conda env create -f environment.yml
conda activate precem
```

To update an existing environment:

```bash
conda env update -f environment.yml --prune
```

The `study_dataset_lib` and `upm_oct_dataset_utils` libraries are neither included in this repository nor declared in `environment.yml`. They must be available in the Python environment through the corresponding internal installation.

## Data Configuration

The pipeline imports `dataset_path` from `definitions.py`. This file is included as local configuration and must define the appropriate path for the environment:

```python
dataset_path = "/local/path/to/data"
```

Do not publish real paths, patient identifiers, clinical data, or OCT files.

### Expected Clinical CSV

The file passed with `--ml_dataset_path` must contain at least:

| Column | Description |
|---|---|
| `clean_id` | Internal patient identifier |
| `baseline_date` | Date of the reference OCT |
| `group_label` | Future class: `0` or `1` |
| `transition_type` | Clinical transition type; required for the secondary analysis |

The notebook generates `ml_dataset_Task2_prediction2years.csv` with these columns. The join is performed by `clean_id` and `baseline_date`, so both dates must be comparable with the OCT study dates.

## Running the Pipeline

From the repository root:

```bash
python scripts/run_ml_classifiers_prediction.py \
  --experiment Task2 \
  --splits 3 \
  --seed 100 \
  --ml_dataset_path /path/to/ml_dataset_Task2_prediction2years.csv \
  --out_dir ./final_experiments/experiments/ML_classifiers_Task2
```

### Main Options

```text
--experiment       Feature preset: OCT, OCTall, or Task2
--splits           Number of cross-validation folds
--seed             Reproducibility seed
--ml_dataset_path  Path to the clinical CSV generated by the notebook
--out_dir          Base output directory
--ensemble_top_k   Number of models included in the ensemble
```

### Feature Presets

| Preset | Use |
|---|---|
| `OCT` | Compact selection of OCT variables |
| `OCTall` | Broad set of GCA, MTA, and optic-disc variables |
| `Task2` | Optimized variables for the EDSS prediction task |

The default value of `--experiment` is `OCT`.

## Validation Design

The pipeline uses stratified group cross-validation:

- samples from one patient cannot appear in both training and validation;
- every outer fold contains both classes;
- hyperparameter tuning uses inner partitions that also preserve patient groups;
- the decision threshold is learned using out-of-fold predictions from the training data;
- the primary metric is AUC;
- additional metrics include accuracy, recall, F1, and balanced accuracy.

The process automatically tries alternative seeds if an initial partition does not contain both classes in every validation fold.

## Results

Each run creates a timestamped subdirectory:

```text
MMDD_HHMM_<experiment>_<splits>fold_<seed>_EDSS_groups/
```

The main files are:

| File | Contents |
|---|---|
| `config.json` | Run parameters and data dimensions |
| `ml_input_dataframe.csv` | Final matrix used by the pipeline |
| `cv_split_edss_groups.pkl` | Outer-fold indices |
| `results_per_fold.csv` | Metrics for each model and fold |
| `results_summary.csv` | Aggregate metrics and confidence intervals |
| `pretty_results.txt` | Human-readable result summary |
| `predictions.pkl` | Predictions and metadata by model and fold |
| `best_hyperparameters.json` | Selected hyperparameters |
| `feature_importance.csv` | Feature importance when provided by the model |
| `selective_classification_ensemble.csv` | Coverage, rejection, and risk curve |
| `selective_classification_ensemble.png` | Selective-classification plots |
| `transition_type_performance_summary.csv` | Performance by transition type |
| `eye_agreement_summary.csv` | OD-versus-OS prediction agreement |
| `confusion_matrix_ensemble.csv` | Ensemble confusion matrix |

The run also generates `pairwise_comparisons.csv`, containing paired Wilcoxon tests between models, and detailed inter-eye agreement files.

## Models Evaluated

The pipeline compares:

- logistic regression;
- RBF-kernel SVC;
- NuSVC;
- K-nearest neighbors;
- Gaussian Naive Bayes;
- Random Forest;
- XGBoost.

Each model explores a hyperparameter grid with `GridSearchCV`. The ensemble combines the models ranked highest by balanced accuracy and recall.

## Reproducibility

To reproduce a run, keep the following constant:

- Python and dependency versions;
- `--seed`;
- `--splits`;
- `--experiment`;
- clinical CSV;
- OCT data and extraction configuration;
- internal-library version.

`environment.yml` fixes Python 3.10 but does not pin every package version. For strict reproduction, export the exact versions from the environment used for the original run.

## Privacy and Responsible Use

Clinical and OCT data may contain personal health information. Do not include them in the repository, result files, or screenshots.

This code is intended for research. It is not a medical device, should not be used for individual diagnosis, and does not replace clinical assessment.

## Limitations

- the repository does not contain example data;
- internal OCT-access libraries are not published here;
- `definitions.py` must be configured locally;
- measurement extraction depends on the internal OCT study structure;
- model performance must be interpreted in the context of the cohort and extraction protocol;
- the clinical CSV must contain the dates and identifiers required for the join.

## License

The repository currently does not include a license file. Before reusing or redistributing the code, an explicit license should be added, and authorization for the internal libraries and data should be verified.
