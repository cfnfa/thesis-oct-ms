import argparse
import sys
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from definitions import dataset_path
from study_dataset_lib.data_loader import get_study_analysis_dataframe
from upm_oct_dataset_utils import dataset_classes as ds

def set_seed(seed: int = 100):
    random.seed(seed)
    np.random.seed(seed)

def load_and_merge_data(ml_dataset_path: str, experiment: str = "OCTall") -> pd.DataFrame:
    """Carga los datos XML y los cruza con la cohorte CDA."""
    exclude_samples = {ds.MS: ["patient-17_OD", "patient-17_OS"]}
    analysis = ["GCA", "MTA", "OPTIC_DISC"] # Solo OCT
    rm_keys = ['GROUP', 'PATIENT', 'STUDY_DATE', 'EYE']

    features_dataset = get_study_analysis_dataframe(
        [ds.CONTROL, ds.MS], analysis, balance_mode=None, include_sex=True, include_age=True
    )

    ml_df = pd.read_csv(ml_dataset_path)
    ml_df['baseline_date'] = pd.to_datetime(ml_df['baseline_date'])
    features_dataset['STUDY_DATE'] = pd.to_datetime(features_dataset['STUDY_DATE'])

    merged_dataset = pd.merge(
        features_dataset, ml_df,
        left_on=['PATIENT', 'STUDY_DATE'], right_on=['clean_id', 'baseline_date'],
        how='inner'
    )

    for grp, p_list in exclude_samples.items():
        for p_str in p_list:
            num, eye = p_str.split("_")
            num = int(num.split("-")[1])
            merged_dataset.query("GROUP != @grp or PATIENT != @num or EYE != @eye", inplace=True)

    # Cargamos TODAS las variables posibles de OCT para luego dejar que el modelo decida cuáles son relevantes para predecir el EDSS
    custom_fields_oct_gca = ["GC_AVERAGE", "GC_MINIMUM", "GC_TEMPSUP", "GC_SUP", "GC_NASSUP", "GC_NASINF", "GC_INF", "GC_TEMPINF", "RNFL_AVERAGE", "RNFL_MINIMUM", "RNFL_TEMPSUP", "RNFL_SUP", "RNFL_NASSUP", "RNFL_NASINF", "RNFL_INF", "RNFL_TEMPINF", "OR_AVERAGE", "OR_MINIMUM", "OR_TEMPSUP", "OR_SUP", "OR_NASSUP", "OR_NASINF", "OR_INF", "OR_TEMPINF"]
    custom_fields_oct_mta = ["Z_CENTER", 'Z_INNERTEMPORAL', "Z_INNERSUPERIOR", "Z_INNERNASAL", "Z_INNERINFERIOR", 'Z_OUTERTEMPORAL', 'Z_OUTERSUPERIOR', 'Z_OUTERNASAL', "Z_OUTERINFERIOR", "FOVEA_LOCATION", "CENTRALSUBFIELDTHICKNESS-ILMRPE", "CENTRALSUBFIELDTHICKNESS-ILMRPEFIT","CENTRALSUBFIELDTHICKNESS-RPERPEFIT", 'CUBEVOLUME-ILMRPE', 'CUBEVOLUME-ILMRPEFIT', 'CUBEVOLUME-RPERPEFIT', 'CUBEAVGTHICKNESS-ILMRPE', 'CUBEAVGTHICKNESS-ILMRPEFIT', 'CUBEAVGTHICKNESS-RPERPEFIT',]
    custom_fields_oct_od = ["CLOCKHOUR-1", "CLOCKHOUR-2", "CLOCKHOUR-3", "CLOCKHOUR-4", "CLOCKHOUR-5", "CLOCKHOUR-6", "CLOCKHOUR-7", "CLOCKHOUR-8", "CLOCKHOUR-9", "CLOCKHOUR-10", "CLOCKHOUR-11", "CLOCKHOUR-12", "QUADRANT_T", "QUADRANT_S", "QUADRANT_N", "QUADRANT_I", "SYMMETRY", "RIMAREA", "DISCAREA", "AVERAGE_CD_RATIO", "AVERAGETHICKNESS", "VERTICAL_CD_RATIO", "CUPVOLUME", "ONHCENTER_X", "ONHCENTER_Y", "DISK_DIAMETER"]
    all_fields = custom_fields_oct_gca + custom_fields_oct_mta + custom_fields_oct_od
    
    keep_cols = [c for c in merged_dataset.columns if c in (all_fields + rm_keys + ['group_label', 'AGE', 'SEX', 'transition_type', 'CDA'])]
    return merged_dataset[keep_cols].copy()

def get_xy_groups(df: pd.DataFrame):
    ignore_cols = ['GROUP', 'PATIENT', 'STUDY_DATE', 'EYE', 'group_label', 'transition_type', 'CDA']
    feature_cols = [c for c in df.columns if c not in ignore_cols]
    
    X = df[feature_cols].to_numpy()
    y = df['group_label'].astype(np.uint8).to_numpy()
    groups = df['PATIENT'].to_numpy()
    return X, y, groups, feature_cols

def main():
    parser = argparse.ArgumentParser(description='Feature Selection via Ensemble de Métodos para CDA')
    parser.add_argument('--ml_dataset_path', type=str, required=True, help='Ruta al ml_dataset.csv')
    parser.add_argument('--splits', type=int, default=5, help='Folds de validación cruzada')
    parser.add_argument('--seed', type=int, default=42, help='Semilla de reproducibilidad')
    parser.add_argument('--k_best', type=int, default=20, help='Número de top features para SelectKBest')
    parser.add_argument('--top_n', type=int, default=15, help='Número máximo de features finales a devolver')
    args = parser.parse_args()

    load_dotenv('.env')
    set_seed(args.seed)
    
    print("\n" + "="*70)
    print("FEATURE SELECTION - ENSEMBLE DE MÉTODOS")
    print("Combinando: ExtraTreesClassifier + LASSO + SelectKBest")
    print("="*70)

    # Carga de datos 
    df = load_and_merge_data(args.ml_dataset_path, experiment="OCTall")
    X, y, groups, feature_cols = get_xy_groups(df)
    print(f"Total de muestras: {len(y)} | Variables a evaluar: {len(feature_cols)}\n")
    
    # Guardar la matriz X, el id de paciente y el vector Y en CSV para inspección
    out_dir = Path('./final_experiments/Feature_Selection/FS_Task2prediction')
    out_dir.mkdir(parents=True, exist_ok=True)
    X_df = pd.DataFrame(X, columns=feature_cols)
    X_df.insert(0, 'PATIENT', df['PATIENT'].to_numpy())
    X_df['group_label'] = y
    if 'transition_type' in df.columns:
        X_df['transition_type'] = df['transition_type'].to_numpy()
    if 'CDA' in df.columns:
        X_df['CDA'] = df['CDA'].to_numpy()
    X_df.to_csv(out_dir / 'X_matrix.csv', index=False)
    print(f"Saved X matrix with target to {out_dir/ 'X_matrix.csv'}")

    # Configurar Partición 5 folds y Modelos de Selección (ensemble)
    sgkf = StratifiedGroupKFold(n_splits=args.splits, shuffle=True, random_state=args.seed)
    
    # Definir los tres métodos
    extratrees_estimator = ExtraTreesClassifier(n_estimators=100, max_depth=15, 
                                                 min_samples_split=10, random_state=args.seed)
    lasso_estimator = LogisticRegression(penalty='l1', solver='liblinear', 
                                          C=1.0, max_iter=1000, random_state=args.seed)
    
    # Aquí guardaremos qué variables sobreviven en cada pliegue para cada método
    selected_features_extratrees = []
    selected_features_lasso = []
    selected_features_kbest = []
    
    # Para análisis detallado por método
    method_votes = {}  # Contar votos de cada método

    # Bucle de Validación Cruzada 5 folds
    for fold, (train_idx, _) in enumerate(sgkf.split(X, y, groups=groups), start=1):
        X_tr, y_tr = X[train_idx], y[train_idx]

        # ===== MÉTODO 1: ExtraTreesClassifier =====
        pipe_et = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('selector', SelectFromModel(extratrees_estimator, prefit=False))
        ])
        pipe_et.fit(X_tr, y_tr)
        mask_et = pipe_et.named_steps['selector'].get_support()
        features_et = np.array(feature_cols)[mask_et]
        selected_features_extratrees.extend(features_et)
        
        # ===== MÉTODO 2: LASSO (LogisticRegression L1) =====
        pipe_lasso = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('selector', SelectFromModel(lasso_estimator, prefit=False))
        ])
        pipe_lasso.fit(X_tr, y_tr)
        mask_lasso = pipe_lasso.named_steps['selector'].get_support()
        features_lasso = np.array(feature_cols)[mask_lasso]
        selected_features_lasso.extend(features_lasso)
        
        # ===== MÉTODO 3: SelectKBest (univariante) =====
        pipe_kbest = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('selector', SelectKBest(f_classif, k=args.k_best))
        ])
        pipe_kbest.fit(X_tr, y_tr)
        mask_kbest = pipe_kbest.named_steps['selector'].get_support()
        features_kbest = np.array(feature_cols)[mask_kbest]
        selected_features_kbest.extend(features_kbest)
        
        print(f"Fold {fold}:")
        print(f"  - ExtraTreesClassifier: {len(features_et)} variables")
        print(f"  - LASSO: {len(features_lasso)} variables")
        print(f"  - SelectKBest: {len(features_kbest)} variables")

    # ===== ANÁLISIS DE CONSISTENCIA POR MÉTODO =====
    consistency_et = Counter(selected_features_extratrees)
    consistency_lasso = Counter(selected_features_lasso)
    consistency_kbest = Counter(selected_features_kbest)
    
    # Crear DataFrames de consistencia para cada método
    df_et = pd.DataFrame.from_dict(consistency_et, orient='index', columns=['Freq_ET'])
    df_et['Supervivencia_%_ET'] = (df_et['Freq_ET'] / args.splits) * 100
    
    df_lasso = pd.DataFrame.from_dict(consistency_lasso, orient='index', columns=['Freq_LASSO'])
    df_lasso['Supervivencia_%_LASSO'] = (df_lasso['Freq_LASSO'] / args.splits) * 100
    
    df_kbest = pd.DataFrame.from_dict(consistency_kbest, orient='index', columns=['Freq_KBest'])
    df_kbest['Supervivencia_%_KBest'] = (df_kbest['Freq_KBest'] / args.splits) * 100
    
    # Merge de los tres métodos
    combined_df = pd.concat([df_et, df_lasso, df_kbest], axis=1).fillna(0)
    combined_df['Total_Votos'] = combined_df[['Freq_ET', 'Freq_LASSO', 'Freq_KBest']].sum(axis=1)
    combined_df['Metodos_Coincidentes'] = (combined_df[['Freq_ET', 'Freq_LASSO', 'Freq_KBest']] > 0).sum(axis=1)
    combined_df = combined_df.sort_values(by=['Metodos_Coincidentes', 'Total_Votos'], ascending=False)
    combined_df = combined_df.head(args.top_n)
    
    out_dir = Path('./final_experiments/Feature_Selection/FS_Task2prediction')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Guardar análisis completo
    out_file_combined = out_dir / 'robust_features_ensemble_all_methods.csv'
    combined_df.to_csv(out_file_combined)
    print(f"\n📊 Análisis completo exportado a: {out_file_combined}")
    
    # ===== FEATURES CONSENSUADAS (Que aparecen en TODOS los métodos) =====
    consensus_features = combined_df[combined_df['Metodos_Coincidentes'] == 3].copy()
    consensus_features = consensus_features.sort_values(by=['Total_Votos'], ascending=False)
    consensus_features = consensus_features.head(args.top_n)
    
    out_file_consensus = out_dir / 'robust_features_cda_consensus.csv'
    consensus_features.to_csv(out_file_consensus)

    print("\n" + "="*70)
    print("RESULTADOS - ANÁLISIS POR MÉTODO")
    print("="*70)
    
    # Resumen por método
    print(f"\n📌 ExtraTreesClassifier: {len(consistency_et)} features únicos seleccionados")
    print(f"📌 LASSO: {len(consistency_lasso)} features únicos seleccionados")
    print(f"📌 SelectKBest: {len(consistency_kbest)} features únicos seleccionados")
    
    print("\n" + "="*70)
    print("FEATURES CONSENSUADAS (Aparecen en TODOS los métodos)")
    print("="*70)
    
    if consensus_features.empty:
        print("\n❌ No hay features consensuadas entre los 3 métodos.")
        print("\nIntentando con al menos 2 métodos de acuerdo...\n")
        
        # Fallback: features que aparecen en al menos 2 métodos
        two_methods_features = combined_df[combined_df['Metodos_Coincidentes'] >= 2].copy()
        two_methods_features = two_methods_features.sort_values(by=['Total_Votos'], ascending=False)
        two_methods_features = two_methods_features.head(args.top_n)
        
        if two_methods_features.empty:
            print("❌ Tampoco hay features que aparezcan en 2+ métodos.")
            print("\nAltísimo ruido en los datos anatómicos respecto a la etiqueta CDA.")
            print("Ningún método encuentra relaciones consistentes OCT → CDA.")
        else:
            print(f"✅ Encontrados {len(two_methods_features)} features en al menos 2 métodos:\n")
            print(two_methods_features.to_string())
            
            print("\n\nCopiar la siguiente lista para pegar en script principal (entrenar_cda.py):")
            print("-" * 50)
            print("custom_fields_cda_optimizado = [")
            for feat in two_methods_features.index:
                print(f"    '{feat}',")
            print("]")
            print("-" * 50)
            
            out_file_final = out_dir / 'robust_features_cda.csv'
            two_methods_features.to_csv(out_file_final)
            print(f"\n✅ Features guardadas en: {out_file_final}")
    else:
        print(f"\n✅ Encontrados {len(consensus_features)} features consensuados:\n")
        print(consensus_features.to_string())
        
        print("\n\nCopiar la siguiente lista para pegar en script principal (entrenar_cda.py):")
        print("-" * 50)
        print("custom_fields_cda_optimizado = [")
        for feat in consensus_features.index:
            print(f"    '{feat}',")
        print("]")
        print("-" * 50)
    
    print(f"\n📊 Análisis detallado exportado a:")
    print(f"   - Todos los métodos: {out_file_combined}")
    print(f"   - Consenso (3/3): {out_file_consensus}")

if __name__ == '__main__':
    main()