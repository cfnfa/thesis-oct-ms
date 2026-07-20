import argparse
import random
import json
import pickle
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy import stats

from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV # Para partición longitudinal correcta

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, NuSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

# Ensure project root is on sys.path for imports like definitions.py when run as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Project imports
from definitions import dataset_path
from study_dataset_lib.data_loader import get_study_analysis_dataframe, cirrus_scan_analysis
from upm_oct_dataset_utils import dataset_classes as ds


def set_seed(seed: int = 100):
    random.seed(seed)
    np.random.seed(seed)

def debug_pipeline_data(df: pd.DataFrame):
    print("\n" + "="*60)
    print("AUDITORÍA DE INTEGRIDAD DE DATOS")
    print("="*60)

    # Volumen real que llega al algoritmo
    print(f"\n[1] FORMA DEL DATASET FINAL: {df.shape[0]} imágenes, {df.shape[1]} columnas")

    
    check_cols = ['PATIENT', 'EYE', 'STUDY_DATE', 'group_label']
    available_cols = [c for c in check_cols if c in df.columns]
    print("\n[2] MUESTRA DE ALINEACIÓN (Primeras 5 filas):")
    print(df[available_cols].head().to_string(index=False))

    
    # OD y OS del mismo paciente en la misma fecha DEBEN tener el mismo futuro clínico
    print("\n[3] CONSISTENCIA OD/OS:")
    inconsistencies = 0
    for (pat, date), group in df.groupby(['PATIENT', 'STUDY_DATE']):
        if group['group_label'].nunique() > 1:
            print(f"  ERROR: Paciente {pat} en {date.date()} tiene grupo EDSS distinto para cada ojo.")
            inconsistencies += 1
    if inconsistencies == 0:
        print("  OK: Ambos ojos comparten siempre el mismo grupo EDSS.")

    
    print("\n[4] VALORES NULOS (NaN) EN VARIABLES ANATÓMICAS:")
    nan_counts = df.drop(columns=available_cols).isna().sum()
    cols_with_nans = nan_counts[nan_counts > 0]
    if cols_with_nans.empty:
        print("  OK: Matriz densa, no hay valores perdidos en la OCT.")
    else:
        print(f"  ERROR: {len(cols_with_nans)} variables tienen NaNs. Top 5:")
        print(cols_with_nans.head(5).to_string())

        
    print("="*60 + "\n")
    
    
def build_feature_dataframe(experiment: str,
                            ml_dataset_path: str,
                            include_sex: bool = False,
                            include_age: bool = False,
                            one_eye: bool = False,
                            min_study_date=None,
                            exclude_samples=None) -> pd.DataFrame:
    """Load XML features (OCT strictly) and merge them with the clinical CDA cohort."""
    if exclude_samples is None:
        exclude_samples = {ds.MS: ["patient-17_OD", "patient-17_OS"]}

    # 1. Definición estricta de análisis: SOLO OCT
    analysis = ["GCA", "MTA", "OPTIC_DISC"]
    rm_keys = ['GROUP', 'PATIENT', 'STUDY_DATE', 'EYE']

    # 2. Cargar la matriz XML base
    features_dataset: pd.DataFrame = get_study_analysis_dataframe(
        [ds.MS], analysis,
        balance_mode=None,
        include_sex=include_sex,
        include_age=include_age,
        one_eye=one_eye,
        min_study_date=min_study_date,
    )

    # 3. Cargar tu ml_dataset generado en el Jupyter Notebook
    ml_df = pd.read_csv(ml_dataset_path)
    ml_df['baseline_date'] = pd.to_datetime(ml_df['baseline_date'])
    features_dataset['STUDY_DATE'] = pd.to_datetime(features_dataset['STUDY_DATE'])

    # 4. MERGE CRÍTICO: Cruza paciente y fecha
    merged_dataset = pd.merge(
        features_dataset,
        ml_df,
        left_on=['PATIENT', 'STUDY_DATE'],
        right_on=['clean_id', 'baseline_date'],
        how='inner'
    )

    # Excluir muestras específicas
    if len(exclude_samples) > 0:
        for grp, p_list in exclude_samples.items():
            for p_str in p_list:
                num, eye = p_str.split("_")
                num = int(num.split("-")[1])
                merged_dataset.query("GROUP != @grp or PATIENT != @num or EYE != @eye", inplace=True)

    # Listas de variables (feature selection) de OCT
    custom_fields_oct = [
        "QUADRANT_T", "CLOCKHOUR-10", "RNFL_NASINF", "GC_MINIMUM", "GC_AVERAGE", "AVERAGETHICKNESS",
        "RNFL_AVERAGE", "RNFL_NASSUP", "CLOCKHOUR-11", "GC_TEMPSUP", "GC_TEMPINF", "CLOCKHOUR-7", "CLOCKHOUR-9",
        "CUBEAVGTHICKNESS-ILMRPEFIT", "GC_SUP", "GC_NASSUP", "GC_NASINF", "RNFL_INF", "RNFL_SUP"
    ]

    custom_fields_oct_gca = [
        "GC_AVERAGE", "GC_MINIMUM", "GC_TEMPSUP", "GC_SUP", "GC_NASSUP", "GC_NASINF", "GC_INF", "GC_TEMPINF",
        "RNFL_AVERAGE", "RNFL_MINIMUM", "RNFL_TEMPSUP", "RNFL_SUP", "RNFL_NASSUP", "RNFL_NASINF", "RNFL_INF",
        "RNFL_TEMPINF", "OR_AVERAGE", "OR_MINIMUM", "OR_TEMPSUP", "OR_SUP", "OR_NASSUP", "OR_NASINF", "OR_INF",
        "OR_TEMPINF"
    ]

    custom_fields_oct_mta = [
        "Z_CENTER", "Z_INNERRIGHT", "Z_INNERSUPERIOR", "Z_INNERLEFT", "Z_INNERINFERIOR", "Z_OUTERRIGHT",
        "Z_OUTERSUPERIOR", "Z_OUTERLEFT", "Z_OUTERINFERIOR", "FOVEA_LOCATION",
        "CENTRALSUBFIELDTHICKNESS_ILMRPE", "CUBEVOLUME", "CUBEAVGTHICKNESS"
    ]

    custom_fields_oct_od = [
        "CLOCKHOUR-1", "CLOCKHOUR-2", "CLOCKHOUR-3", "CLOCKHOUR-4", "CLOCKHOUR-5", "CLOCKHOUR-6",
        "CLOCKHOUR-7", "CLOCKHOUR-8", "CLOCKHOUR-9", "CLOCKHOUR-10", "CLOCKHOUR-11", "CLOCKHOUR-12",
        "QUADRANT_T", "QUADRANT_S", "QUADRANT_N", "QUADRANT_I", "SYMMETRY", "RIMAREA", "DISCAREA",
        "AVERAGE_CD_RATIO", "AVERAGETHICKNESS", "VERTICAL_CD_RATIO", "CUPVOLUME", "ONHCENTER_X", "ONHCENTER_Y",
        "DISK_DIAMETER"
    ]
    
    
    custom_fields_edssgroups_optimizado_backup = [
    'AGE',
    'CLOCKHOUR-11',
    'QUADRANT_S',
    'GC_MINIMUM',
    'RNFL_SUP',
    'GC_SUP',
    'DISCAREA',
    'RNFL_NASSUP',
    'CLOCKHOUR-7',
    'CLOCKHOUR-9',
    'CLOCKHOUR-3',
    'GC_NASSUP',
    'GC_INF',
    'RNFL_NASINF',
    'OR_MINIMUM',
]
    custom_fields_edssgroups_optimizado= [
    'AGE',
    'RNFL_NASSUP',
    'CLOCKHOUR-11',
    'RNFL_SUP',
    'RNFL_NASINF',
    'GC_INF',
    'Z_INNERINFERIOR',
    'CENTRALSUBFIELDTHICKNESS-ILMRPEFIT',
    'Z_INNERSUPERIOR',
    'GC_MINIMUM',
    'GC_SUP',
    'GC_NASSUP',
    'CLOCKHOUR-3',
    'CLOCKHOUR-10',
    'OR_MINIMUM'
    ]

    if experiment == "OCT":
        selected_fields = custom_fields_oct
    elif experiment == "OCTall":
        selected_fields = custom_fields_oct_gca + custom_fields_oct_mta + custom_fields_oct_od
    elif experiment == "Task2":
        selected_fields = custom_fields_edssgroups_optimizado
    else:
        raise ValueError("experiment must be 'OCT' or 'OCTall or Task2'")

    # Mantener variables identificadoras, clínica, objetivo (group_label), transición y anatómicas seleccionadas.
    # Explicitamente excluimos las columnas auxiliares de CDA e EDSS inicial para que no entren como features.
    excluded_cols = {'CDA', 'initial_edss'}
    keep_cols = [
        c for c in merged_dataset.columns
        if c not in excluded_cols and c in (selected_fields + rm_keys + ['group_label', 'transition_type'])
    ]
    df = merged_dataset[keep_cols].copy()

    return df


def bootstrap_auc_ci(y_true, y_score, n_bootstrap=1000, confidence=0.95, seed=100):
    """Compute bootstrap confidence interval for AUC."""
    # Check if validation set has both classes
    if len(np.unique(y_true)) < 2:
        return np.nan, np.nan
    
    rng = np.random.RandomState(seed)
    aucs = []
    n = len(y_true)
    
    for _ in range(n_bootstrap):
        indices = rng.choice(n, n, replace=True)
        if len(np.unique(y_true[indices])) < 2:
            continue  # Skip if only one class in bootstrap sample
        aucs.append(roc_auc_score(y_true[indices], y_score[indices]))
    
    # Handle case where no valid bootstrap samples exist
    if len(aucs) == 0:
        return np.nan, np.nan
    
    aucs = np.array(aucs)
    alpha = (1 - confidence) / 2
    ci_lower = np.percentile(aucs, alpha * 100)
    ci_upper = np.percentile(aucs, (1 - alpha) * 100)
    
    return ci_lower, ci_upper


def get_xy_groups(df: pd.DataFrame):
    # Ignoramos metadatos y columnas auxiliares al construir la matriz X.
    # Estas no deben ser vistas por el modelo como características.
    ignore_cols = ['GROUP', 'PATIENT', 'STUDY_DATE', 'EYE', 'group_label', 'transition_type', 'CDA', 'initial_edss']
    feature_cols = [c for c in df.columns if c not in ignore_cols]
    
    X = df[feature_cols].to_numpy()
    y = df['group_label'].astype(np.uint8).to_numpy() # La nueva variable objetivo (1 o 0)
    groups = df['PATIENT'].to_numpy() # Identificador para evitar fuga de datos
    eyes = df['EYE'].to_numpy() # Ojo (OD/OS) para análisis de acuerdo
    transition_types = (
        pd.to_numeric(df['transition_type'], errors='coerce').to_numpy()
        if 'transition_type' in df.columns else None
    )
    
    return X, y, groups, eyes, feature_cols, transition_types


def has_valid_validation_folds(y, cv_indices):
    return all(len(np.unique(y[val_idx])) == 2 for _, val_idx in cv_indices)


def generate_valid_stratified_group_splits(X, y, groups, n_splits, seed, max_attempts=50):
    if len(np.unique(y)) < 2:
        raise ValueError("Dataset must contain both classes to generate stratified validation folds.")

    positive_group_count = len(np.unique(groups[y == 1]))
    if positive_group_count < n_splits:
        raise ValueError(
            f"Cannot generate {n_splits} folds with at least one positive patient in each validation set: "
            f"only {positive_group_count} positive groups are available."
        )

    for attempt in range(max_attempts):
        seed_attempt = seed + attempt
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed_attempt)
        cv_indices = list(sgkf.split(X, y, groups=groups))
        if has_valid_validation_folds(y, cv_indices):
            if attempt > 0:
                print(f"Found valid CV split after {attempt + 1} attempts using random_state={seed_attempt}.")
            return cv_indices

    raise ValueError(
        f"Unable to find a valid stratified group split with both classes in every validation fold after "
        f"{max_attempts} attempts. Reduce n_splits or inspect group/class balance."
    )


def get_class_weight_ratio(y):
    """Return a positive-class weight ratio adapted to the training imbalance."""
    y = np.asarray(y)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 1.0
    return float(max(1.0, n_neg / max(n_pos, 1)))


def find_best_threshold(y_true, y_score):
    """Choose a decision threshold that maximizes balanced accuracy for the positive class."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    thresholds = np.unique(np.concatenate((np.linspace(0.0, 1.0, 101), np.array([0.5]))))

    best_threshold = 0.5
    best_metric = -np.inf
    for threshold in thresholds:
        preds = (y_score >= threshold).astype(np.uint8)
        metric = balanced_accuracy_score(y_true, preds)
        if metric > best_metric:
            best_metric = metric
            best_threshold = threshold

    return float(best_threshold)


def get_prediction_scores(model, X):
    if hasattr(model.named_steps['clf'], 'predict_proba'):
        return model.predict_proba(X)[:, 1]

    clf_obj = model.named_steps['clf']
    if hasattr(clf_obj, 'decision_function'):
        scores = clf_obj.decision_function(X)
        score_min, score_max = np.min(scores), np.max(scores)
        return (scores - score_min) / (score_max - score_min + 1e-12)

    return model.predict(X)


def build_classifiers(seed: int = 100, class_weight_ratio: float = 1.0):
    """Returns dictionary of classifiers configured to better handle imbalanced positive classes."""
    pos_weight = max(1.0, float(class_weight_ratio))
    class_weight = {0: 1.0, 1: pos_weight}

    clf_dict = {
        'LogReg': LogisticRegression(max_iter=5000, solver='saga', class_weight=class_weight, n_jobs=None, random_state=seed),
        'SVC_RBF': SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, class_weight=class_weight, random_state=seed),
        'NuSVC': NuSVC(kernel='rbf', nu=0.3, probability=True, class_weight=class_weight, random_state=seed),
        'KNN': KNeighborsClassifier(n_neighbors=3, weights='distance'),
        'GaussianNB': GaussianNB(),
        'RandomForest': RandomForestClassifier(n_estimators=500, max_depth=None, class_weight=class_weight, random_state=seed, n_jobs=-1),
        'XGBoost': xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.01, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric='logloss', random_state=seed, n_jobs=-1, verbosity=0),
    }
    return clf_dict


def build_classifier_param_grids():
    """Returns hyperparameter grids for each classifier for GridSearchCV tuning."""
    param_grids = {
        'LogReg': {
            'clf__C': [0.001, 0.01, 0.1, 1, 10, 100],
            'clf__solver': ['saga', 'lbfgs'],
        },
        'SVC_RBF': {
            'clf__C': [0.1, 1, 10, 100],
            'clf__gamma': ['scale', 'auto', 0.001, 0.01],
        },
        'NuSVC': {
            'clf__nu': [0.03, 0.05, 0.1, 0.2, 0.3,],
            'clf__gamma': ['scale', 'auto', 0.001, 0.01],
            'clf__kernel': ['rbf'],
        },
        'KNN': {
            'clf__n_neighbors': [3, 5, 7, 9, 11],
            'clf__weights': ['uniform', 'distance'],
        },
        'GaussianNB': {
            'clf__var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6],
        },
        'RandomForest': {
            'clf__n_estimators': [100, 300, 500],
            'clf__max_depth': [5, 10, 15, None],
            'clf__min_samples_split': [2, 5, 10],
        },
        'XGBoost': {
            'clf__n_estimators': [100, 300, 500],
            'clf__max_depth': [3, 5, 7],
            'clf__learning_rate': [0.01, 0.05, 0.1],
            'clf__subsample': [0.6, 0.8, 1.0],
        },
    }
    return param_grids


def evaluate_models(X, y, groups, eyes, transition_types, cv_indices, seed: int, out_dir: Path, feature_cols):
    """Evaluate models using GridSearchCV for hyperparameter optimization on training data."""
    out_dir.mkdir(parents=True, exist_ok=True)

    param_grids = build_classifier_param_grids()
    default_classifiers = build_classifiers(seed=seed, class_weight_ratio=1.0)

    per_fold_rows = []
    feature_importance = {}
    predictions = {}  # Will store predictions with metadata for eye agreement analysis
    best_params_per_model = {name: [] for name in default_classifiers.keys()}

    for fold, (train_idx, val_idx) in enumerate(cv_indices, start=1):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]
        groups_tr = groups[train_idx]
        inner_n_splits = min(
            3,
            len(np.unique(groups_tr)),
            len(np.unique(groups_tr[y_tr == 1])),
            len(np.unique(groups_tr[y_tr == 0])),
        )
        if inner_n_splits < 2:
            raise ValueError(
                f"Cannot create a group-aware inner CV split for outer fold {fold}: "
                f"at least two patient groups per class are required."
            )
        inner_cv_indices = generate_valid_stratified_group_splits(
            X_tr,
            y_tr,
            groups_tr,
            n_splits=inner_n_splits,
            seed=seed + fold,
        )
        class_weight_ratio = get_class_weight_ratio(y_tr)
        classifiers = build_classifiers(seed=seed, class_weight_ratio=class_weight_ratio)

        for name, model in classifiers.items():
            pipe = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler()),
                ('clf', model),
            ])

            # Tune only within the outer training patients. The precomputed
            # inner folds also keep all samples from each patient together.
            print(f"  Running GridSearchCV for {name} (Fold {fold}/{len(cv_indices)})...")
            grid_search = GridSearchCV(
                pipe,
                param_grids[name],
                cv=inner_cv_indices,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=0,
                error_score='raise'
            )
            
            try:
                grid_search.fit(X_tr, y_tr, groups=groups_tr)
                best_pipe = grid_search.best_estimator_
                best_params = grid_search.best_params_
                best_params_per_model[name].append(best_params)
                
                if fold == 1:
                    print(f"    Best params for {name}: {best_params}")
                    print(f"    Best CV score: {grid_search.best_score_:.4f}")
            except Exception as e:
                print(f"    WARNING: GridSearchCV failed for {name} on fold {fold}. Using original model. Error: {e}")
                best_pipe = pipe
                best_pipe.fit(X_tr, y_tr)
                best_params_per_model[name].append({})

            # Extract feature importance from best estimator (before validation)
            if fold == 1:
                clf_step = best_pipe.named_steps['clf']
                if hasattr(clf_step, 'feature_importances_'):
                    feature_importance[name] = clf_step.feature_importances_
                elif hasattr(clf_step, 'coef_'):
                    feature_importance[name] = np.abs(clf_step.coef_[0])

            # Learn the threshold from group-aware out-of-fold predictions in
            # the inner CV, so no threshold sample was used to fit its model.
            threshold = 0.5
            oof_scores = np.empty(len(y_tr), dtype=float)
            for inner_train_idx, inner_val_idx in inner_cv_indices:
                inner_model = clone(best_pipe)
                inner_model.fit(X_tr[inner_train_idx], y_tr[inner_train_idx])
                oof_scores[inner_val_idx] = get_prediction_scores(
                    inner_model,
                    X_tr[inner_val_idx],
                )

            threshold = find_best_threshold(y_tr, oof_scores)
            y_score = get_prediction_scores(best_pipe, X_va)

            if len(np.unique(y_va)) < 2:
                # Validation fold has only one label: AUC cannot be computed.
                auc = np.nan
                ci_lower, ci_upper = np.nan, np.nan
                y_pred = np.full_like(y_va, fill_value=y_va[0], dtype=np.uint8)
            else:
                y_pred = (y_score >= threshold).astype(np.uint8)
                auc = roc_auc_score(y_va, y_score)
                ci_lower, ci_upper = bootstrap_auc_ci(y_va, y_score, n_bootstrap=1000, seed=seed)

            pred_key = f"{name}_fold{fold}"
            predictions[pred_key] = {
                'y_true': y_va,
                'y_score': y_score,
                'y_pred': y_pred,
                'oof_y_true': y_tr,
                'oof_score': oof_scores,
                'val_idx': val_idx,
                'groups': groups[val_idx],  # Patient IDs for agreement analysis
                'eyes': eyes[val_idx],      # Eye information (OD/OS) for agreement analysis
                'transition_type': transition_types[val_idx] if transition_types is not None else None,
            }

            row = {
                'fold': fold,
                'model': name,
                'auc': auc,
                'auc_ci_lower': ci_lower,
                'auc_ci_upper': ci_upper,
                'accuracy': accuracy_score(y_va, y_pred),
                'recall': recall_score(y_va, y_pred, zero_division=0),
                'f1': f1_score(y_va, y_pred, zero_division=0),
                'balanced_accuracy': balanced_accuracy_score(y_va, y_pred),
                'n_val': len(y_va),
            }
            per_fold_rows.append(row)

    df_per_fold = pd.DataFrame(per_fold_rows)
    df_per_fold.to_csv(out_dir / 'results_per_fold.csv', index=False)

    with open(out_dir / 'predictions.pkl', 'wb') as f:
        pickle.dump(predictions, f)

    # Guardar los mejores hiperparámetros por modelo y fold
    with open(out_dir / 'best_hyperparameters.pkl', 'wb') as f:
        pickle.dump(best_params_per_model, f)
    
    # Pasarlo a JSON para que sea más legible
    best_params_json = {}
    for model_name, params_list in best_params_per_model.items():
        best_params_json[model_name] = {
            'fold_params': params_list,
            'most_common_params': max(set(tuple(sorted(p.items())) for p in params_list), key=[tuple(sorted(p.items())) for p in params_list].count)
        } if params_list else {}
    
    with open(out_dir / 'best_hyperparameters.json', 'w') as f:
        # Convert tuples back to dicts for JSON serialization
        json_safe = {}
        for model_name, data in best_params_json.items():
            if 'fold_params' in data:
                json_safe[model_name] = {
                    'fold_params': data['fold_params'],
                    'most_common_params': dict(data['most_common_params']) if isinstance(data['most_common_params'], tuple) else data['most_common_params']
                }
            else:
                json_safe[model_name] = data
        json.dump(json_safe, f, indent=2, default=str)

    agg = df_per_fold.groupby('model').agg({
        'auc': ['mean', 'std'],
        'auc_ci_lower': 'mean',
        'auc_ci_upper': 'mean',
        'accuracy': ['mean', 'std'],
        'f1': ['mean', 'std'],
        'balanced_accuracy': ['mean', 'std'],
    })
    agg.columns = ['_'.join(col).strip('_') for col in agg.columns.values]
    agg = agg.reset_index()
    
    agg['auc_with_ci'] = agg.apply(
        lambda row: f"{row['auc_mean']:.3f} ({row['auc_ci_lower_mean']:.3f}-{row['auc_ci_upper_mean']:.3f})", 
        axis=1
    )
    
    agg.to_csv(out_dir / 'results_summary.csv', index=False)

    with open(out_dir / 'pretty_results.txt', 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("ML Classifier Comparison Results (EDSS Classification Task)\n")
        f.write("=" * 80 + "\n\n")
        f.write("Results with 95% Confidence Intervals (with GridSearchCV Hyperparameter Tuning):\n\n")
        agg_sorted = agg.sort_values('auc_mean', ascending=False)
        display_cols = ['model', 'auc_with_ci', 'accuracy_mean', 'f1_mean', 'balanced_accuracy_mean']
        f.write(agg_sorted[display_cols].to_string(index=False))
        f.write("\n\nBest hyperparameters found by GridSearchCV are saved in: best_hyperparameters.json\n")

    if feature_importance:
        importance_df = pd.DataFrame(feature_importance, index=feature_cols)
        importance_df.to_csv(out_dir / 'feature_importance.csv')
        with open(out_dir / 'top_features.txt', 'w') as f:
            for model_name, importances in feature_importance.items():
                top_idx = np.argsort(importances)[-10:][::-1]
                f.write(f"\n{model_name} - Top 10 Features:\n")
                for i, idx in enumerate(top_idx, 1):
                    f.write(f"  {i}. {feature_cols[idx]}: {importances[idx]:.4f}\n")

    compute_pairwise_comparisons(df_per_fold, out_dir)

    return df_per_fold, agg, predictions


def build_ensemble_predictions(predictions: dict, df_per_fold: pd.DataFrame, n_splits: int, top_k: int = 3, ensemble_name: str | None = None):
    if ensemble_name is None:
        ensemble_name = f"Ensemble_top{top_k}"

    model_summary = df_per_fold.groupby('model').agg(
        balanced_accuracy_mean=('balanced_accuracy', 'mean'),
        recall_mean=('recall', 'mean'),
        f1_mean=('f1', 'mean'),
    ).reset_index()

    model_summary['ensemble_score'] = (
        model_summary['balanced_accuracy_mean'].rank(method='average', ascending=False) * 0.50 +
        model_summary['recall_mean'].rank(method='average', ascending=False) * 0.50 
    )
    
    # #model_summary['ensemble_score'] = (
    #         model_summary['balanced_accuracy_mean'].rank(method='average', ascending=False) * 0.25 +
    #         model_summary['recall_mean'].rank(method='average', ascending=False) * 0.50 +
    #         model_summary['f1_mean'].rank(method='average', ascending=False) * 0.25   )

    top_models = model_summary.sort_values('ensemble_score', ascending=True).head(top_k)['model'].tolist()

    ensemble_rows = []
    ensemble_predictions = {}
    all_fold_dfs: list[pd.DataFrame] = []

    for fold in range(1, n_splits + 1):
        sample_scores = {}
        sample_meta = {}
        calibrated_oof_scores = []
        oof_y_true = None

        for model in top_models:
            key = f"{model}_fold{fold}"
            if key not in predictions:
                raise KeyError(f"No se encontró predicción para {key} en el diccionario de predicciones.")

            pred_data = predictions[key]
            transition_values = pred_data.get('transition_type')
            if transition_values is None:
                transition_values = [None] * len(pred_data['y_true'])

            calibrator = LogisticRegression(solver='lbfgs', max_iter=1000)
            calibrator.fit(
                np.asarray(pred_data['oof_score']).reshape(-1, 1),
                pred_data['oof_y_true'],
            )
            calibrated_oof_score = calibrator.predict_proba(
                np.asarray(pred_data['oof_score']).reshape(-1, 1)
            )[:, 1]
            calibrated_val_score = calibrator.predict_proba(
                np.asarray(pred_data['y_score']).reshape(-1, 1)
            )[:, 1]
            calibrated_oof_scores.append(calibrated_oof_score)
            if oof_y_true is None:
                oof_y_true = np.asarray(pred_data['oof_y_true'])

            for sample_idx, y_true, y_score, group, eye, transition_type in zip(
                pred_data['val_idx'],
                pred_data['y_true'],
                calibrated_val_score,
                pred_data['groups'],
                pred_data['eyes'],
                transition_values,
            ):
                sample_idx = int(sample_idx)
                sample_scores.setdefault(sample_idx, []).append(float(y_score))
                if sample_idx not in sample_meta:
                    sample_meta[sample_idx] = {
                        'y_true': int(y_true),
                        'group': group,
                        'eye': eye,
                        'transition_type': transition_type,
                    }

        if not sample_scores:
            continue

        ensemble_oof_score = np.mean(calibrated_oof_scores, axis=0)
        ensemble_threshold = find_best_threshold(oof_y_true, ensemble_oof_score)

        fold_rows = []
        for sample_idx, scores in sample_scores.items():
            metadata = sample_meta[sample_idx]
            ensemble_score = float(np.mean(scores))
            fold_rows.append(
                {
                    'sample_idx': sample_idx,
                    'y_true': metadata['y_true'],
                    'group': metadata['group'],
                    'eye': metadata['eye'],
                    'transition_type': metadata['transition_type'],
                    'ensemble_score': ensemble_score,
                    'ensemble_pred': int(ensemble_score >= ensemble_threshold),
                }
            )

        fold_df = pd.DataFrame(fold_rows).sort_values('sample_idx').reset_index(drop=True)
        ensemble_predictions[f"{ensemble_name}_fold{fold}"] = {
            'y_true': fold_df['y_true'].to_numpy(),
            'y_score': fold_df['ensemble_score'].to_numpy(),
            'y_pred': fold_df['ensemble_pred'].to_numpy(),
            'val_idx': fold_df['sample_idx'].to_numpy(),
            'groups': fold_df['group'].to_numpy(),
            'eyes': fold_df['eye'].to_numpy(),
            'transition_type': fold_df['transition_type'].to_numpy(),
            'threshold': ensemble_threshold,
        }

        if len(np.unique(fold_df['y_true'])) < 2:
            auc = np.nan
            accuracy = np.nan
            f1 = np.nan
            balanced_accuracy = np.nan
        else:
            y_true = fold_df['y_true'].to_numpy()
            y_score = fold_df['ensemble_score'].to_numpy()
            y_pred = fold_df['ensemble_pred'].to_numpy()
            auc = roc_auc_score(y_true, y_score)
            accuracy = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            balanced_accuracy = balanced_accuracy_score(y_true, y_pred)

        ensemble_rows.append(
            {
                'fold': fold,
                'model': ensemble_name,
                'auc': auc,
                'auc_ci_lower': np.nan,  # will be filled after concatenation
                'auc_ci_upper': np.nan,  # will be filled after concatenation
                'accuracy': accuracy,
                'f1': f1,
                'balanced_accuracy': balanced_accuracy,
                'n_val': len(fold_df),
            }
        )
        all_fold_dfs.append(fold_df)

    # Concatenate all fold predictions for the ensemble and compute a bootstrap CI for AUC
    if all_fold_dfs:
        ensemble_all = pd.concat(all_fold_dfs, ignore_index=True)
        y_true_all = ensemble_all['y_true'].to_numpy()
        y_score_all = ensemble_all['ensemble_score'].to_numpy()
        if len(np.unique(y_true_all)) >= 2:
            ci_lower, ci_upper = bootstrap_auc_ci(y_true_all, y_score_all, n_bootstrap=1000, seed=100)
        else:
            ci_lower, ci_upper = (np.nan, np.nan)

        # update auc ci for each fold row
        for r in ensemble_rows:
            r['auc_ci_lower'] = ci_lower
            r['auc_ci_upper'] = ci_upper

    df_per_fold = pd.concat([df_per_fold, pd.DataFrame(ensemble_rows)], ignore_index=True)
    predictions.update(ensemble_predictions)

    return top_models, df_per_fold, predictions


def write_results_summary(df_per_fold: pd.DataFrame, out_dir: Path, ensemble_models: list[str] | None = None) -> pd.DataFrame:
    agg = df_per_fold.groupby('model').agg({
        'auc': ['mean', 'std'],
        'auc_ci_lower': 'mean',
        'auc_ci_upper': 'mean',
        'accuracy': ['mean', 'std'],
        'f1': ['mean', 'std'],
        'balanced_accuracy': ['mean', 'std'],
    })
    agg.columns = ['_'.join(col).strip('_') for col in agg.columns.values]
    agg = agg.reset_index()
    agg['auc_with_ci'] = agg.apply(
        lambda row: f"{row['auc_mean']:.3f} ({row['auc_ci_lower_mean']:.3f}-{row['auc_ci_upper_mean']:.3f})",
        axis=1,
    )
    agg.to_csv(out_dir / 'results_summary.csv', index=False)

    with open(out_dir / 'pretty_results.txt', 'w') as f:
        f.write('=' * 80 + '\n')
        f.write('ML Classifier Comparison Results (EDSS Classification Task)\n')
        f.write('=' * 80 + '\n\n')
        if ensemble_models:
            f.write('Ensemble model included: ' + ', '.join(ensemble_models) + '\n\n')
        f.write('Results with 95% Confidence Intervals (with GridSearchCV Hyperparameter Tuning):\n\n')
        agg_sorted = agg.sort_values('auc_mean', ascending=False)
        display_cols = ['model', 'auc_with_ci', 'accuracy_mean', 'f1_mean', 'balanced_accuracy_mean']
        f.write(agg_sorted[display_cols].to_string(index=False))
        f.write('\n\nBest hyperparameters found by GridSearchCV are saved in: best_hyperparameters.json\n')

    return agg


def get_threshold_relative_confidence(y_score, decision_threshold):
    """Return confidence in [0, 1], measured from the learned decision boundary."""
    y_score = np.asarray(y_score, dtype=float)
    predicted_class = (y_score >= decision_threshold).astype(np.uint8)
    confidence = np.zeros_like(y_score, dtype=float)

    positive = predicted_class == 1
    negative = ~positive
    if decision_threshold < 1.0:
        confidence[positive] = (
            y_score[positive] - decision_threshold
        ) / (1.0 - decision_threshold)
    if decision_threshold > 0.0:
        confidence[negative] = (
            decision_threshold - y_score[negative]
        ) / decision_threshold

    return np.clip(confidence, 0.0, 1.0), predicted_class


def compute_selective_classification(predictions, ensemble_name, n_splits, out_dir):
    """Evaluate ensemble abstention using each fold's learned decision threshold."""
    rows = []
    certainty_thresholds = np.linspace(0.0, 1.0, 101)

    for fold in range(1, n_splits + 1):
        key = f"{ensemble_name}_fold{fold}"
        if key not in predictions:
            continue

        pred_data = predictions[key]
        y_true = np.asarray(pred_data['y_true'])
        y_score = np.asarray(pred_data['y_score'])
        decision_threshold = float(pred_data['threshold'])
        confidence, predicted_class = get_threshold_relative_confidence(
            y_score,
            decision_threshold,
        )

        for certainty_threshold in certainty_thresholds:
            retained = confidence >= certainty_threshold
            n_retained = int(retained.sum())
            if n_retained == 0:
                risk = np.nan
                accuracy = np.nan
            else:
                retained_correct = y_true[retained] == predicted_class[retained]
                accuracy = float(retained_correct.mean())
                risk = 1.0 - accuracy

            rows.append({
                'model': ensemble_name,
                'fold': fold,
                'certainty_threshold': certainty_threshold,
                'decision_threshold': decision_threshold,
                'n_total': len(y_true),
                'n_retained': n_retained,
                'coverage': n_retained / len(y_true),
                'rejection': 1.0 - (n_retained / len(y_true)),
                'accuracy': accuracy,
                'risk': risk,
            })

    curve_df = pd.DataFrame(rows)
    if curve_df.empty:
        raise ValueError(f'No predictions found for selective classification: {ensemble_name}')

    pooled = (
        curve_df.groupby(['model', 'certainty_threshold'], as_index=False)
        .agg(n_total=('n_total', 'sum'), n_retained=('n_retained', 'sum'))
    )
    pooled['coverage'] = pooled['n_retained'] / pooled['n_total']
    pooled['rejection'] = 1.0 - pooled['coverage']

    correct_by_threshold = []
    for certainty_threshold in certainty_thresholds:
        correct = 0
        retained = 0
        for fold in range(1, n_splits + 1):
            key = f"{ensemble_name}_fold{fold}"
            if key not in predictions:
                continue
            pred_data = predictions[key]
            y_true = np.asarray(pred_data['y_true'])
            y_score = np.asarray(pred_data['y_score'])
            decision_threshold = float(pred_data['threshold'])
            confidence, predicted_class = get_threshold_relative_confidence(
                y_score,
                decision_threshold,
            )
            keep = confidence >= certainty_threshold
            retained += int(keep.sum())
            correct += int((y_true[keep] == predicted_class[keep]).sum())
        correct_by_threshold.append((correct, retained))

    pooled['accuracy'] = [
        correct / retained if retained else np.nan
        for correct, retained in correct_by_threshold
    ]
    pooled['risk'] = 1.0 - pooled['accuracy']
    pooled['fold'] = 'pooled'
    pooled['decision_threshold'] = np.nan
    curve_df = pd.concat([curve_df, pooled[curve_df.columns]], ignore_index=True)
    curve_df.to_csv(out_dir / 'selective_classification_ensemble.csv', index=False)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('Selective-classification CSV saved. Install matplotlib to render the PNG curve.')
        return curve_df

    pooled_curve = curve_df[
        (curve_df['fold'] == 'pooled') & (curve_df['coverage'] >= 0.25)
    ].sort_values('coverage')
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Inter', 'DejaVu Sans'],
    })
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    axes[0].plot(pooled_curve['coverage'] * 100, pooled_curve['risk'] * 100, color='#FCB358', linewidth=2)
    axes[0].set_xlim(25, 100)
    axes[0].set(title='Risk-Coverage Curve', xlabel='Coverage (%)', ylabel='Risk / error rate (%)')
    axes[0].grid(alpha=0.25)
    axes[1].plot(pooled_curve['rejection'] * 100, pooled_curve['accuracy'] * 100, color='#D97A4A', linewidth=2)
    axes[1].set_xlim(0, 75)
    axes[1].set(title='Accuracy-Rejection Curve', xlabel='Rejection (%)', ylabel='Accuracy (%)')
    axes[1].grid(alpha=0.25)
    fig.suptitle(f'{ensemble_name}: selective classification')
    fig.savefig(out_dir / 'selective_classification_ensemble.png', dpi=180)
    plt.close(fig)
    return curve_df


def compute_pairwise_comparisons(df_per_fold, out_dir):
    """Compute paired statistical tests between all model pairs."""
    models = df_per_fold['model'].unique()
    comparison_results = []
    
    for i, model1 in enumerate(models):
        for j, model2 in enumerate(models):
            if i >= j:  
                continue
            
            auc1 = df_per_fold[df_per_fold['model'] == model1]['auc'].values
            auc2 = df_per_fold[df_per_fold['model'] == model2]['auc'].values
            
            stat, p_value = stats.wilcoxon(auc1, auc2)
            
            comparison_results.append({
                'model_1': model1,
                'model_2': model2,
                'model_1_mean_auc': auc1.mean(),
                'model_2_mean_auc': auc2.mean(),
                'auc_diff': auc1.mean() - auc2.mean(),
                'p_value': p_value,
                'significant': 'Yes' if p_value < 0.05 else 'No',
            })
    
    df_comparisons = pd.DataFrame(comparison_results)
    df_comparisons = df_comparisons.sort_values('p_value')
    df_comparisons.to_csv(out_dir / 'pairwise_comparisons.csv', index=False)


def compute_eye_agreement(predictions, n_splits, out_dir):
    """Compute inter-eye agreement (OD vs OS) for each model across all folds, stratified by target class."""
    agreement_results = {}
    
    for model_name in set(key.split('_fold')[0] for key in predictions.keys()):
        agreements_per_fold = []
        agreements_by_class_per_fold = []  # New: stratified by class
        
        for fold in range(1, n_splits + 1):
            key = f"{model_name}_fold{fold}"
            if key not in predictions:
                continue
                
            pred_data = predictions[key]
            y_true = pred_data['y_true']
            y_pred = pred_data['y_pred']
            groups = pred_data['groups']
            eyes = pred_data['eyes']
            
            # Create a dataframe for this fold with true labels
            fold_data = pd.DataFrame({
                'patient': groups,
                'eye': eyes,
                'y_true': y_true,
                'y_pred': y_pred,
            })
            
            # ===== TOTAL AGREEMENT =====
            patient_agreements = []
            patients_with_both_eyes = 0
            agreeing_patients = 0
            
            for patient_id, group in fold_data.groupby('patient'):
                if len(group) == 2:  # Only consider patients with both eyes
                    patients_with_both_eyes += 1
                    predictions_per_eye = group.groupby('eye')['y_pred'].first().to_dict()
                    
                    if len(predictions_per_eye) == 2:  # Verify we have both OD and OS
                        eye_preds = list(predictions_per_eye.values())
                        if eye_preds[0] == eye_preds[1]:  # Same prediction for both eyes
                            agreeing_patients += 1
                            patient_agreements.append(1)
                        else:
                            patient_agreements.append(0)
            
            if patients_with_both_eyes > 0:
                agreement_pct = (agreeing_patients / patients_with_both_eyes) * 100
            else:
                agreement_pct = np.nan
            
            agreements_per_fold.append({
                'fold': fold,
                'patients_with_both_eyes': patients_with_both_eyes,
                'agreeing_patients': agreeing_patients,
                'agreement_pct': agreement_pct,
            })
            
            # ===== AGREEMENT BY CLASS =====
            fold_class_agreements = {'fold': fold}
            
            for class_label in [0, 1]:
                class_label_str = f"class_{class_label}"
                
                # Filter patients where BOTH eyes have the same true label
                class_patients = 0
                class_agreeing = 0
                
                for patient_id, group in fold_data.groupby('patient'):
                    if len(group) == 2:  # Only consider patients with both eyes
                        true_labels = group['y_true'].values
                        
                        # Both eyes must belong to the same class
                        if len(np.unique(true_labels)) == 1 and true_labels[0] == class_label:
                            class_patients += 1
                            predictions_per_eye = group.groupby('eye')['y_pred'].first().to_dict()
                            
                            if len(predictions_per_eye) == 2:
                                eye_preds = list(predictions_per_eye.values())
                                if eye_preds[0] == eye_preds[1]:
                                    class_agreeing += 1
                
                if class_patients > 0:
                    class_agreement_pct = (class_agreeing / class_patients) * 100
                else:
                    class_agreement_pct = np.nan
                
                fold_class_agreements[f'{class_label_str}_patients'] = class_patients
                fold_class_agreements[f'{class_label_str}_agreeing'] = class_agreeing
                fold_class_agreements[f'{class_label_str}_agreement_pct'] = class_agreement_pct
            
            agreements_by_class_per_fold.append(fold_class_agreements)
        
        if agreements_per_fold:
            df_fold_agreements = pd.DataFrame(agreements_per_fold)
            mean_agreement = df_fold_agreements['agreement_pct'].mean()
            std_agreement = df_fold_agreements['agreement_pct'].std()
            
            df_fold_class_agreements = pd.DataFrame(agreements_by_class_per_fold)
            
            agreement_results[model_name] = {
                'mean_agreement_pct': mean_agreement,
                'std_agreement_pct': std_agreement,
                'fold_details': df_fold_agreements,
                'fold_class_details': df_fold_class_agreements,
            }
    
    # Save aggregated results
    agg_rows = []
    for model_name, data in agreement_results.items():
        agg_rows.append({
            'model': model_name,
            'mean_agreement_pct': data['mean_agreement_pct'],
            'std_agreement_pct': data['std_agreement_pct'],
        })
    
    df_agg_agreement = pd.DataFrame(agg_rows)
    df_agg_agreement = df_agg_agreement.sort_values('mean_agreement_pct', ascending=False)
    df_agg_agreement.to_csv(out_dir / 'eye_agreement_summary.csv', index=False)
    
    # Save detailed fold-level results with class stratification
    with open(out_dir / 'eye_agreement_detailed.txt', 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("INTER-EYE AGREEMENT ANALYSIS (OD vs OS)\n")
        f.write("=" * 80 + "\n\n")
        f.write("Summary - Mean Agreement % across all folds (TOTAL):\n\n")
        f.write(df_agg_agreement.to_string(index=False))
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("Fold-level Details (TOTAL):\n")
        f.write("=" * 80 + "\n\n")
        
        for model_name, data in sorted(agreement_results.items()):
            f.write(f"\n{model_name}:\n")
            f.write(data['fold_details'].to_string(index=False))
            f.write(f"\n  Mean Agreement (Total): {data['mean_agreement_pct']:.2f}% (±{data['std_agreement_pct']:.2f}%)\n")
    
    # Save class-stratified results
    with open(out_dir / 'eye_agreement_by_class.txt', 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("INTER-EYE AGREEMENT ANALYSIS BY TARGET CLASS\n")
        f.write("=" * 80 + "\n\n")
        f.write("Class 0 = EDSS < 3 (No Cognitive Decline)\n")
        f.write("Class 1 = EDSS >= 3 (Cognitive Decline)\n\n")
        
        for model_name, data in sorted(agreement_results.items()):
            f.write("\n" + "-" * 80 + "\n")
            f.write(f"Model: {model_name}\n")
            f.write("-" * 80 + "\n\n")
            f.write("Fold-level Agreement by Class:\n")
            f.write(data['fold_class_details'].to_string(index=False))
            
            # Compute and display mean agreement per class
            f.write("\n\nMean Agreement by Class:\n")
            for class_label in [0, 1]:
                class_label_str = f"class_{class_label}"
                col_name = f'{class_label_str}_agreement_pct'
                mean_val = data['fold_class_details'][col_name].mean()
                std_val = data['fold_class_details'][col_name].std()
                n_patients = data['fold_class_details'][f'{class_label_str}_patients'].sum()
                f.write(f"  Class {class_label} (n={n_patients} patient-pairs): {mean_val:.2f}% (±{std_val:.2f}%)\n")
    
    print("\n" + "=" * 80)
    print("EYE AGREEMENT SUMMARY")
    print("=" * 80)
    print(df_agg_agreement.to_string(index=False))
    
    print("\n" + "=" * 80)
    print("EYE AGREEMENT BY CLASS")
    print("=" * 80)
    for model_name, data in sorted(agreement_results.items()):
        print(f"\n{model_name}:")
        for class_label in [0, 1]:
            class_label_str = f"class_{class_label}"
            col_name = f'{class_label_str}_agreement_pct'
            mean_val = data['fold_class_details'][col_name].mean()
            std_val = data['fold_class_details'][col_name].std()
            n_patients = data['fold_class_details'][f'{class_label_str}_patients'].sum()
            print(f"  Class {class_label} (n={n_patients} patient-pairs): {mean_val:.2f}% (±{std_val:.2f}%)")
    
    return df_agg_agreement, agreement_results


def compute_transition_type_performance(predictions, n_splits, out_dir):
    """Compute performance by valid transition_type values.

    Rows with an unknown transition_type are excluded from this secondary
    stratified analysis only. They remain part of the main model evaluation.
    """
    transition_results = []
    model_transition_details = {}
    excluded_rows = 0

    for model_name in sorted(set(key.split('_fold')[0] for key in predictions.keys())):
        rows = []
        for fold in range(1, n_splits + 1):
            key = f"{model_name}_fold{fold}"
            if key not in predictions:
                continue

            pred_data = predictions[key]
            transition_type = pred_data.get('transition_type', None)
            if transition_type is None:
                continue

            fold_df = pd.DataFrame({
                'transition_type': pd.to_numeric(
                    pd.Series(transition_type), errors='coerce'
                ),
                'patient': pred_data['groups'],
                'y_true': pred_data['y_true'],
                'y_pred': pred_data['y_pred'],
                'y_score': pred_data['y_score'],
            })

            if len(fold_df) != len(pred_data['y_true']):
                raise ValueError(
                    f"transition_type length does not match predictions for {key}."
                )

            valid_transition_mask = fold_df['transition_type'].notna()
            excluded_rows += int((~valid_transition_mask).sum())
            fold_df = fold_df.loc[valid_transition_mask].copy()

            if fold_df.empty:
                continue

            for t_type in sorted(fold_df['transition_type'].unique()):
                subset = fold_df[fold_df['transition_type'] == t_type]
                if subset.empty:
                    continue
                n_eyes = len(subset)
                correct_predictions = int(
                    (subset['y_true'].to_numpy() == subset['y_pred'].to_numpy()).sum()
                )
                n_patients = int(subset['patient'].nunique())
                accuracy = correct_predictions / n_eyes
                predicted_positive_rate = float((subset['y_pred'] == 1).mean())
                predicted_negative_rate = float((subset['y_pred'] == 0).mean())

                rows.append({
                    'fold': fold,
                    'model': model_name,
                    'transition_type': int(t_type),
                    'n_eyes': n_eyes,
                    'n_patients': n_patients,
                    'correct_predictions': correct_predictions,
                    'accuracy': accuracy,
                    'predicted_positive_rate': predicted_positive_rate,
                    'predicted_negative_rate': predicted_negative_rate,
                })

        if rows:
            details_df = pd.DataFrame(rows)
            model_transition_details[model_name] = details_df

            agg = details_df.groupby('transition_type').agg(
                n_patients=('n_patients', 'sum'),
                n_eyes=('n_eyes', 'sum'),
                correct_predictions=('correct_predictions', 'sum'),
            )
            agg = agg.reset_index()
            agg['accuracy'] = (
                agg['correct_predictions'] / agg['n_eyes']
            )
            agg['predicted_positive_rate'] = (
                details_df.assign(
                    predicted_positive_eyes=details_df['n_eyes']
                    * details_df['predicted_positive_rate']
                )
                .groupby('transition_type')['predicted_positive_eyes']
                .sum()
                .to_numpy()
                / agg['n_eyes'].to_numpy()
            )
            agg['predicted_negative_rate'] = 1 - agg['predicted_positive_rate']

            for _, row in agg.iterrows():
                transition_results.append({
                    'model': model_name,
                    'transition_type': int(row['transition_type']),
                    'n_patients': int(row['n_patients']),
                    'n_eyes': int(row['n_eyes']),
                    'correct_predictions': int(row['correct_predictions']),
                    'accuracy': row['accuracy'],
                    'predicted_positive_rate': row['predicted_positive_rate'],
                    'predicted_negative_rate': row['predicted_negative_rate'],
                })

    df_transition_perf = pd.DataFrame(transition_results)
    df_transition_perf.to_csv(out_dir / 'transition_type_performance_summary.csv', index=False)

    with open(out_dir / 'transition_type_performance_detailed.txt', 'w') as f:
        f.write('=' * 80 + '\n')
        f.write('MODEL PERFORMANCE BY TRANSITION_TYPE\n')
        f.write('=' * 80 + '\n\n')
        f.write(
            'Rows with NaN/invalid transition_type excluded from this analysis: '
            f'{excluded_rows}\n\n'
        )
        for model_name, details_df in model_transition_details.items():
            f.write(f'Model: {model_name}\n')
            f.write('-' * 80 + '\n')
            f.write(details_df.to_string(index=False))
            f.write('\n\n')

    return df_transition_perf, model_transition_details


def main():
    parser = argparse.ArgumentParser(description='Run ML classifiers for EDSS Group Classification')
    parser.add_argument('--experiment', choices=['OCT', 'OCTall', 'Task2'], default='OCT', help='Field selection preset')
    parser.add_argument('--splits', type=int, default=3, help='Number of CV folds')
    parser.add_argument('--seed', type=int, default=100, help='Random seed')
    parser.add_argument('--ml_dataset_path', type=str, required=True, help='Path to the ml_dataset_Task2.csv from notebook')
    parser.add_argument('--out_dir', type=str, default='./final_experiments/experiments/ML_classifiers_Task2',
                        help='Output directory')
    parser.add_argument('--ensemble_top_k', type=int, default=3, help='Number of top models to combine in the ensemble')
    args = parser.parse_args()

    load_dotenv('.env')
    #Llama a set_seed() para fijar la semilla aleatoria en bibliotecas como random y numpy 
    set_seed(args.seed)

    print(f"Dataset root: {dataset_path}")
    print(f"Experiment: {args.experiment} | folds: {args.splits} | seed: {args.seed}")

    # Construir DataFrame uniendo datos anatómicos + clínicos
    df = build_feature_dataframe(
        experiment=args.experiment,
        ml_dataset_path=args.ml_dataset_path,
        include_age=True,
        include_sex=True,
    )

    # === DEBUG ===
    debug_pipeline_data(df)
    # ================================
    
    X, y, groups, eyes, feature_cols, transition_types = get_xy_groups(df)

    print(f"Samples (Eyes): {len(y)} | Group 1 (Edss>3): {int(y.sum())} | Group 0 (Edss<=3): {int((1-y).sum())}")
    print(f"Features mapped: {len(feature_cols)}")

    # PARTICIÓN LONGITUDINAL de los datos en Folds para validación cruzada - respetando grupos (pacientes)
    print(f"\nGenerating Stratified Group {args.splits}-Fold cross-validation splits...")
    cv_indices = generate_valid_stratified_group_splits(X, y, groups, args.splits, args.seed)

    out_dir = Path(args.out_dir).resolve()
    timestamp = datetime.now().strftime("%m%d_%H%M")
    #Construye la ruta del subdirectorio específico para esta ejecución (basado en fecha, experimento, pliegues y semilla)
    run_dir = out_dir / f"{timestamp}_{args.experiment}_{args.splits}fold_{args.seed}_EDSS_groups"
    run_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(run_dir / 'ml_input_dataframe.csv', index=False)

    # GUARDAR EL NUEVO SPLIT
    # Lo guardamos en disco en un archivo pickle por si luego entrenamos Deep Learning y hay que compararlo 
    new_cv_split_path = run_dir / 'cv_split_edss_groups.pkl'
    with open(new_cv_split_path, 'wb') as f:
        pickle.dump(cv_indices, f)
    print(f"Saved new CV indices to {new_cv_split_path} for future DL compatibility.")

    config = {
        'timestamp': datetime.now().isoformat(),
        'experiment': args.experiment,
        'n_splits': args.splits,
        'seed': args.seed,
        'n_samples': len(y),
        'n_features': len(feature_cols),
        'n_group1': int(y.sum()),
        'n_group0': int((1-y).sum()),
    }
    with open(run_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # MODELOS ML - EVALUACIÓN Y COMPARACIÓN
    df_per_fold, agg, predictions = evaluate_models(X, y, groups, eyes, transition_types, cv_indices, args.seed, run_dir, feature_cols)

    # CREAR ENSEMBLE A PARTIR DE LOS MEJORES MODELOS
    ensemble_name = f"Ensemble_top{args.ensemble_top_k}"
    ensemble_models, df_per_fold, predictions = build_ensemble_predictions(
        predictions,
        df_per_fold,
        args.splits,
        top_k=args.ensemble_top_k,
        ensemble_name=ensemble_name,
    )
    print(f"\nModels included in {ensemble_name}: {', '.join(ensemble_models)}")

    with open(run_dir / 'predictions.pkl', 'wb') as f:
        pickle.dump(predictions, f)

    df_per_fold.to_csv(run_dir / 'results_per_fold.csv', index=False)
    agg = write_results_summary(df_per_fold, run_dir, ensemble_models=[ensemble_name])

    compute_selective_classification(
        predictions,
        ensemble_name,
        args.splits,
        run_dir,
    )

    # ANÁLISIS POR TRANSITION_TYPE
    df_transition_perf, transition_perf_results = compute_transition_type_performance(predictions, args.splits, run_dir)

    # ANÁLISIS DE ACUERDO INTER-OJO (OD vs OS)
    df_eye_agreement, eye_agreement_results = compute_eye_agreement(predictions, args.splits, run_dir)
    
    print("\n" + "=" * 80)
    print("RESULTS SAVED")
    print("=" * 80)
    print("Summary with CI:", run_dir / 'results_summary.csv')
    
    print("\n" + "=" * 80)
    print("SUMMARY (AUC with 95% CI)")
    print("=" * 80)
    agg_sorted = agg.sort_values('auc_mean', ascending=False)
    display_cols = ['model', 'auc_with_ci', 'accuracy_mean', 'f1_mean']
    print(agg_sorted[display_cols].to_string(index=False))

    # Compute and display confusion matrix for the best model
    best_model = agg_sorted['model'].iloc[0]
    print(f"\nBest model: {best_model}")

    # Collect all predictions for best model
    y_true_all = []
    y_pred_all = []
    for fold in range(1, args.splits + 1):
        key = f"{best_model}_fold{fold}"
        y_true_all.extend(predictions[key]['y_true'])
        y_pred_all.extend(predictions[key]['y_pred'])

    # Compute confusion matrix
    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])
    print("\nConfusion Matrix for Best Model:")
    print(cm)
    print("\n[[TN, FP]")
    print(" [FN, TP]]")

    # Store the ensemble confusion matrix using the same outer-fold predictions.
    ensemble_y_true = []
    ensemble_y_pred = []
    for fold in range(1, args.splits + 1):
        key = f"{ensemble_name}_fold{fold}"
        ensemble_y_true.extend(predictions[key]['y_true'])
        ensemble_y_pred.extend(predictions[key]['y_pred'])

    ensemble_cm = confusion_matrix(
        ensemble_y_true,
        ensemble_y_pred,
        labels=[0, 1],
    )
    pd.DataFrame(
        ensemble_cm,
        index=['true_0', 'true_1'],
        columns=['pred_0', 'pred_1'],
    ).to_csv(run_dir / 'confusion_matrix_ensemble.csv')

    with open(run_dir / 'confusion_matrices.txt', 'w') as f:
        f.write(f"Best model: {best_model}\n")
        f.write("[[TN, FP], [FN, TP]]\n")
        f.write(f"{cm.tolist()}\n\n")
        f.write(f"Ensemble: {ensemble_name}\n")
        f.write("[[TN, FP], [FN, TP]]\n")
        f.write(f"{ensemble_cm.tolist()}\n")

    print(f"\nConfusion Matrix for {ensemble_name}:")
    print(ensemble_cm)
    print("Saved ensemble confusion matrix to:", run_dir / 'confusion_matrix_ensemble.csv')


if __name__ == '__main__':
    main()