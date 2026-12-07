import gzip
import json
import re
import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

def parse_height(h):
    if pd.isna(h):
        return np.nan
    match = re.match(r"(\d+)'\s*(\d+)\"?", str(h))
    if match:
        return int(match.group(1)) * 12 + int(match.group(2))
    return np.nan

def parse_weight(w):
    if pd.isna(w):
        return np.nan
    match = re.match(r"(\d+)lbs", str(w))
    if match:
        return float(match.group(1))
    return np.nan

def parse_bust(b):
    if pd.isna(b):
        return np.nan, 'missing'
    match = re.match(r"(\d+)([a-zA-Z]+)", str(b))
    if match:
        return float(match.group(1)), match.group(2).lower()
    return np.nan, 'missing'

def load_and_preprocess_raw(filepath="renttherunway_final_data.json.gz"):
    print(f"Loading data from {filepath}...")
    data = []
    with gzip.open(filepath, "rt", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    df = pd.DataFrame(data)
    
    # Parse numerical variables
    df['height_in'] = df['height'].apply(parse_height)
    df['weight_lbs'] = df['weight'].apply(parse_weight)
    bust_parsed = df['bust size'].apply(parse_bust)
    df['bust_band'] = [p[0] for p in bust_parsed]
    df['bust_cup'] = [p[1] for p in bust_parsed]
    df['age_clean'] = pd.to_numeric(df['age'], errors='coerce')
    df.loc[(df['age_clean'] < 14) | (df['age_clean'] > 95), 'age_clean'] = np.nan
    
    # Fill categorical missing values
    df['body type'] = df['body type'].fillna('missing')
    df['category'] = df['category'].fillna('missing')
    df['rented for'] = df['rented for'].fillna('missing')
    
    # Target encoding: 0: small, 1: fit, 2: large
    label_map = {'small': 0, 'fit': 1, 'large': 2}
    df['target'] = df['fit'].map(label_map)
    df = df.dropna(subset=['target'])
    df['target'] = df['target'].astype(int)
    
    return df

def add_interaction_features(df):
    """
    Computes body-size interaction features without data leakage.
    Can be applied cleanly to train and test splits.
    """
    df = df.copy()
    
    # 1. BMI = (weight in lbs * 703) / (height in inches)^2
    h_safe = df['height_in'].replace(0, np.nan)
    df['bmi'] = (df['weight_lbs'] * 703.0) / (h_safe ** 2)
    
    # 2. Size-to-BMI ratio
    bmi_safe = df['bmi'].replace(0, np.nan)
    df['size_to_bmi'] = df['size'] / bmi_safe
    
    # 3. Size-to-Height ratio
    df['size_to_height'] = df['size'] / h_safe
    
    # 4. Bust-to-Size ratio
    df['bust_to_size'] = df['bust_band'] / (df['size'] + 1.0)
    
    # 5. Ponderal index = height / cbrt(weight)
    w_safe = df['weight_lbs'].replace(0, np.nan)
    df['ponderal_index'] = df['height_in'] / (np.cbrt(w_safe))
    
    return df

def build_feature_matrices(train_df, test_df, use_interactions=True):
    num_base = ['height_in', 'weight_lbs', 'size', 'age_clean', 'bust_band']
    num_inter = ['bmi', 'size_to_bmi', 'size_to_height', 'bust_to_size', 'ponderal_index']
    cat_cols = ['body type', 'category', 'rented for', 'bust_cup']
    
    num_cols = num_base + (num_inter if use_interactions else [])
    
    # Impute numerical features
    num_imputer = SimpleImputer(strategy='median')
    X_train_num = num_imputer.fit_transform(train_df[num_cols])
    X_test_num = num_imputer.transform(test_df[num_cols])
    
    # Scale numerical features
    scaler = StandardScaler()
    X_train_num_scaled = scaler.fit_transform(X_train_num)
    X_test_num_scaled = scaler.transform(X_test_num)
    
    # One-hot encode categorical features (limiting to top frequent categories to keep dimensionality manageable)
    cat_imputer = SimpleImputer(strategy='constant', fill_value='missing')
    train_cat = cat_imputer.fit_transform(train_df[cat_cols])
    test_cat = cat_imputer.transform(test_df[cat_cols])
    
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, min_frequency=50)
    X_train_cat = encoder.fit_transform(train_cat)
    X_test_cat = encoder.transform(test_cat)
    
    X_train = np.hstack([X_train_num_scaled, X_train_cat])
    X_test = np.hstack([X_test_num_scaled, X_test_cat])
    
    return X_train, X_test

def evaluate_predictions(y_true, y_pred, model_name="Model"):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    bacc = balanced_accuracy_score(y_true, y_pred)
    
    return {
        "Model": model_name,
        "Accuracy": acc,
        "Macro Precision": prec,
        "Macro Recall": rec,
        "Macro F1": f1,
        "Balanced Accuracy": bacc
    }

def run_experiment(sample_size=30000, random_state=42):
    print("=" * 70)
    print("STARTING EXPERIMENT: INTERACTION-AWARE STACKING FOR CLOTHING FIT")
    print("=" * 70)
    
    df = load_and_preprocess_raw()
    
    # Take a stratified subset for fast, reproducible benchmarking
    if sample_size and sample_size < len(df):
        print(f"\nSampling {sample_size:,} observations stratified by target...")
        df_sample, _ = train_test_split(
            df, train_size=sample_size, stratify=df['target'], random_state=random_state
        )
    else:
        df_sample = df
        
    print(f"Working dataset size: {len(df_sample):,} rows")
    print("Target distribution in sample:")
    print(df_sample['fit'].value_counts(normalize=True).round(4) * 100)
    
    # 80/20 Stratified Train-Test Split
    train_raw, test_raw = train_test_split(
        df_sample, test_size=0.2, stratify=df_sample['target'], random_state=random_state
    )
    y_train = train_raw['target'].values
    y_test = test_raw['target'].values
    
    print(f"\nTrain set: {len(train_raw):,} samples | Test set: {len(test_raw):,} samples")
    
    # Add interaction features
    train_eng = add_interaction_features(train_raw)
    test_eng = add_interaction_features(test_raw)
    
    # 1. Base Feature Matrices (Without interactions)
    X_train_base, X_test_base = build_feature_matrices(train_raw, test_raw, use_interactions=False)
    
    # 2. Enhanced Feature Matrices (With interactions)
    X_train_inter, X_test_inter = build_feature_matrices(train_eng, test_eng, use_interactions=True)
    
    print(f"Base Feature Matrix shape: {X_train_base.shape}")
    print(f"Interaction Feature Matrix shape: {X_train_inter.shape}")
    
    results = []
    
    # ==========================================
    # EXPERIMENT 1: BASELINE MODELS (No interactions, Default weighting)
    # ==========================================
    print("\n--- Training Standard Baseline Models (No Interaction Features) ---")
    baselines = {
        "Decision Tree (Baseline)": DecisionTreeClassifier(random_state=random_state, max_depth=12),
        "KNN (Baseline)": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "Naive Bayes (Baseline)": GaussianNB(),
        "SVM (Baseline)": LinearSVC(random_state=random_state, max_iter=2000, dual=False)
    }
    
    for name, model in baselines.items():
        t0 = time.time()
        model.fit(X_train_base, y_train)
        y_pred = model.predict(X_test_base)
        t_elapsed = time.time() - t0
        metrics = evaluate_predictions(y_test, y_pred, model_name=name)
        results.append(metrics)
        print(f"[{name}] Done in {t_elapsed:.2f}s | Acc: {metrics['Accuracy']:.4f} | Macro F1: {metrics['Macro F1']:.4f} | Bal Acc: {metrics['Balanced Accuracy']:.4f}")

    # ==========================================
    # EXPERIMENT 2: BASELINE MODELS + INTERACTION FEATURES
    # ==========================================
    print("\n--- Training Baselines with Interaction Features ---")
    baselines_inter = {
        "Decision Tree + Interactions": DecisionTreeClassifier(random_state=random_state, max_depth=12),
        "KNN + Interactions": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "Naive Bayes + Interactions": GaussianNB(),
        "SVM + Interactions": LinearSVC(random_state=random_state, max_iter=2000, dual=False)
    }
    
    for name, model in baselines_inter.items():
        t0 = time.time()
        model.fit(X_train_inter, y_train)
        y_pred = model.predict(X_test_inter)
        t_elapsed = time.time() - t0
        metrics = evaluate_predictions(y_test, y_pred, model_name=name)
        results.append(metrics)
        print(f"[{name}] Done in {t_elapsed:.2f}s | Acc: {metrics['Accuracy']:.4f} | Macro F1: {metrics['Macro F1']:.4f} | Bal Acc: {metrics['Balanced Accuracy']:.4f}")

    # ==========================================
    # EXPERIMENT 3: COST-SENSITIVE STACKED ENSEMBLE
    # ==========================================
    print("\n--- Building Proposed Cost-Sensitive Stacked Ensemble ---")
    # Base learners with cost-sensitivity (balanced class weights where applicable)
    base_models = {
        "dt": DecisionTreeClassifier(class_weight='balanced', max_depth=10, random_state=random_state),
        "knn": KNeighborsClassifier(n_neighbors=25, weights='distance', n_jobs=-1),
        "nb": GaussianNB(),
        "svm": LinearSVC(class_weight='balanced', random_state=random_state, max_iter=2000, dual=False)
    }
    
    # 5-fold Stratified Out-of-Fold Cross-Validation for Stacking Meta-Learner
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    n_train = len(y_train)
    n_classes = 3
    
    # Create OOF feature matrix (3 outputs per base model: decision scores or class probabilities)
    oof_train = np.zeros((n_train, len(base_models) * n_classes))
    oof_test_folds = np.zeros((len(base_models), len(y_test), n_classes))
    
    for m_idx, (m_key, model) in enumerate(base_models.items()):
        print(f"Generating OOF predictions for base learner: {m_key}...")
        col_start = m_idx * n_classes
        col_end = col_start + n_classes
        
        for train_idx, val_idx in skf.split(X_train_inter, y_train):
            X_tr, y_tr = X_train_inter[train_idx], y_train[train_idx]
            X_va = X_train_inter[val_idx]
            
            model.fit(X_tr, y_tr)
            
            if hasattr(model, "predict_proba"):
                oof_train[val_idx, col_start:col_end] = model.predict_proba(X_va)
            elif hasattr(model, "decision_function"):
                df_scores = model.decision_function(X_va)
                # Softmax normalisation of decision function
                exp_df = np.exp(df_scores - np.max(df_scores, axis=1, keepdims=True))
                oof_train[val_idx, col_start:col_end] = exp_df / np.sum(exp_df, axis=1, keepdims=True)
            else:
                preds = model.predict(X_va)
                oof_train[val_idx, col_start:col_end] = np.eye(n_classes)[preds]
                
        # Fit on full training data to predict on test set
        model.fit(X_train_inter, y_train)
        if hasattr(model, "predict_proba"):
            oof_test_folds[m_idx] = model.predict_proba(X_test_inter)
        elif hasattr(model, "decision_function"):
            df_scores = model.decision_function(X_test_inter)
            exp_df = np.exp(df_scores - np.max(df_scores, axis=1, keepdims=True))
            oof_test_folds[m_idx] = exp_df / np.sum(exp_df, axis=1, keepdims=True)
        else:
            preds = model.predict(X_test_inter)
            oof_test_folds[m_idx] = np.eye(n_classes)[preds]

    # Combine OOF test features
    oof_test = np.hstack([oof_test_folds[i] for i in range(len(base_models))])
    
    # Train Cost-Sensitive Meta-Learner (Logistic Regression with class_weight='balanced')
    meta_learner = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=random_state)
    meta_learner.fit(oof_train, y_train)
    y_pred_stack = meta_learner.predict(oof_test)
    
    metrics_stack = evaluate_predictions(y_test, y_pred_stack, model_name="Proposed Stacked Ensemble (Interaction + Cost-Sensitive)")
    results.append(metrics_stack)
    print(f"\n[Proposed Stacked Ensemble] Acc: {metrics_stack['Accuracy']:.4f} | Macro F1: {metrics_stack['Macro F1']:.4f} | Bal Acc: {metrics_stack['Balanced Accuracy']:.4f}")
    
    # Compare with standard (unweighted) stacking
    meta_learner_unweighted = LogisticRegression(max_iter=1000, random_state=random_state)
    meta_learner_unweighted.fit(oof_train, y_train)
    y_pred_stack_unw = meta_learner_unweighted.predict(oof_test)
    metrics_stack_unw = evaluate_predictions(y_test, y_pred_stack_unw, model_name="Standard Stacked Ensemble (No Cost-Sensitivity)")
    results.append(metrics_stack_unw)

    # ==========================================
    # DISPLAY & SAVE BENCHMARK COMPARISON TABLE
    # ==========================================
    res_df = pd.DataFrame(results)
    print("\n" + "=" * 90)
    print("FINAL BENCHMARK COMPARISON (FIVE METRICS ON HELD-OUT TEST SET)")
    print("=" * 90)
    print(res_df.to_string(index=False))
    res_df.to_csv("benchmark_results.csv", index=False)
    print("\nSaved benchmark results to benchmark_results.csv")
    
    # Detailed classification report for Proposed vs Baseline DT
    print("\n" + "=" * 70)
    print("DETAILED PER-CLASS REPORT: PROPOSED STACKED ENSEMBLE")
    print("=" * 70)
    print(classification_report(y_test, y_pred_stack, target_names=['small', 'fit', 'large']))
    
    print("\nConfusion Matrix (Proposed Stacked Ensemble):")
    cm = confusion_matrix(y_test, y_pred_stack)
    cm_df = pd.DataFrame(cm, index=['True small', 'True fit', 'True large'], columns=['Pred small', 'Pred fit', 'Pred large'])
    print(cm_df)

if __name__ == "__main__":
    run_experiment(sample_size=30000, random_state=42)
