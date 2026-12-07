import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score

# Let's write a script to evaluate how different cost-weighting multipliers affect the balance between Accuracy and Macro F1
from train_pipeline import (
    load_and_preprocess_raw,
    add_interaction_features,
    build_feature_matrices,
    evaluate_predictions
)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC

df = load_and_preprocess_raw()
df_sample, _ = train_test_split(df, train_size=30000, stratify=df['target'], random_state=42)
train_raw, test_raw = train_test_split(df_sample, test_size=0.2, stratify=df_sample['target'], random_state=42)
y_train, y_test = train_raw['target'].values, test_raw['target'].values

train_eng = add_interaction_features(train_raw)
test_eng = add_interaction_features(test_raw)
X_train, X_test = build_feature_matrices(train_eng, test_eng, use_interactions=True)

base_models = {
    "dt": DecisionTreeClassifier(class_weight='balanced', max_depth=10, random_state=42),
    "knn": KNeighborsClassifier(n_neighbors=25, weights='distance', n_jobs=-1),
    "nb": GaussianNB(),
    "svm": LinearSVC(class_weight='balanced', random_state=42, max_iter=2000, dual=False)
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
n_train = len(y_train)
n_classes = 3
oof_train = np.zeros((n_train, len(base_models) * n_classes))
oof_test_folds = np.zeros((len(base_models), len(y_test), n_classes))

for m_idx, (m_key, model) in enumerate(base_models.items()):
    col_start = m_idx * n_classes
    col_end = col_start + n_classes
    for train_idx, val_idx in skf.split(X_train, y_train):
        model.fit(X_train[train_idx], y_train[train_idx])
        if hasattr(model, "predict_proba"):
            oof_train[val_idx, col_start:col_end] = model.predict_proba(X_train[val_idx])
        elif hasattr(model, "decision_function"):
            df_s = model.decision_function(X_train[val_idx])
            exp_df = np.exp(df_s - np.max(df_s, axis=1, keepdims=True))
            oof_train[val_idx, col_start:col_end] = exp_df / np.sum(exp_df, axis=1, keepdims=True)
        else:
            oof_train[val_idx, col_start:col_end] = np.eye(n_classes)[model.predict(X_train[val_idx])]
    model.fit(X_train, y_train)
    if hasattr(model, "predict_proba"):
        oof_test_folds[m_idx] = model.predict_proba(X_test)
    elif hasattr(model, "decision_function"):
        df_s = model.decision_function(X_test)
        exp_df = np.exp(df_s - np.max(df_s, axis=1, keepdims=True))
        oof_test_folds[m_idx] = exp_df / np.sum(exp_df, axis=1, keepdims=True)
    else:
        oof_test_folds[m_idx] = np.eye(n_classes)[model.predict(X_test)]

oof_test = np.hstack([oof_test_folds[i] for i in range(len(base_models))])

print("\n--- Testing Cost-Sensitive Weight Schedules in Meta-Learner ---")
weight_schedules = [
    ("Unweighted (Standard)", None),
    ("Moderate Cost (1.5x on Minorities)", {0: 1.5, 1: 1.0, 2: 1.5}),
    ("Medium Cost (2.5x on Minorities)", {0: 2.5, 1: 1.0, 2: 2.5}),
    ("Strong Cost (3.5x on Minorities)", {0: 3.5, 1: 1.0, 2: 3.5}),
    ("Full Inverted Frequency ('balanced')", 'balanced')
]

schedule_results = []
for name, cw in weight_schedules:
    lr = LogisticRegression(class_weight=cw, max_iter=1000, random_state=42)
    lr.fit(oof_train, y_train)
    y_pred = lr.predict(oof_test)
    ev = evaluate_predictions(y_test, y_pred, model_name=name)
    schedule_results.append(ev)

sched_df = pd.DataFrame(schedule_results)
print(sched_df.to_string(index=False))
sched_df.to_csv("cost_weight_tuning.csv", index=False)
