from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, \
    average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import pandas as pd
import numpy as np
from scipy import stats
import random
import warnings

# ---------------------------
# SEEDING
# ---------------------------
warnings.filterwarnings("ignore", message=".*SAMME.R algorithm.*")
np.random.seed(42)
random.seed(42)

# ---------------------------
# LOAD DATA
# ---------------------------
# ---------------------------
credit_data_path = r'E:\\PyCharm\\Proposed_Method_2\\Proposed_Method\\japanese+data\\crx.data'
data = pd.read_csv(credit_data_path, sep=',', header=None, engine='python')

categorical_columns = [0, 1, 3, 4, 5, 6, 8, 9, 11, 12, 13]
numerical_columns   = [2, 7, 10, 14]

X = data.drop(columns=[15])
y = (data[15] == '+').astype(int)

# ---------------------------
# PARAMETERS
# ---------------------------
num_repeats = 5
test_size = 0.10
val_size = 0.20

# ---------------------------
# PREPROCESSING
# ---------------------------
scaler = StandardScaler()
encoder = OneHotEncoder(handle_unknown='ignore')


def preprocess(df, enhanced=False):
    X_scaled = scaler.transform(df[numerical_columns])
    X_cat = encoder.transform(df[categorical_columns]).toarray()
    X_full = np.hstack((X_scaled, X_cat))
    if enhanced:
        X_full += np.random.normal(0, 1e-2, X_full.shape)
    return X_full


# ---------------------------
# FUNCTION TO COMPUTE METRICS
# ---------------------------
def compute_metrics(y_true, y_pred, y_proba=None):
    cm = confusion_matrix(y_true, y_pred)
    spec_denom = cm[0, 0] + cm[0, 1]
    specificity = cm[0, 0] / spec_denom if spec_denom > 0 else 0.0

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Specificity": specificity
    }
    if y_proba is not None:
        metrics["AUC"] = roc_auc_score(y_true, y_proba)
        metrics["PRAUC"] = average_precision_score(y_true, y_proba)
    return metrics


# ---------------------------
# BENCHMARK CLASSIFIERS
# ---------------------------
def get_benchmark_classifiers(seed):
    return {
        "Logistic Regression": LogisticRegression(random_state=seed, max_iter=5000),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "SVM": SVC(probability=True, random_state=seed),
        "Random Forest": RandomForestClassifier(random_state=seed),
        "XGBoost": xgb.XGBClassifier(random_state=seed),
        "AdaBoost": AdaBoostClassifier(random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "KNN": KNeighborsClassifier()
    }


# ---------------------------
# PIPELINE: PROPOSED MODEL + BENCHMARKS
# ---------------------------
all_results = {}

for model_name in ["Proposed Model"] + list(get_benchmark_classifiers(0).keys()):
    metrics_list = {"Accuracy": [], "Precision": [], "Recall": [], "F1": [], "Specificity": [], "AUC": [], "PRAUC": []}

    for repeat_seed in range(num_repeats):
        np.random.seed(repeat_seed)
        random.seed(repeat_seed)

        benchmark_classifiers = get_benchmark_classifiers(repeat_seed)

        # Train+Val / Test split
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=repeat_seed
        )

        # Train / Val split
        X_train_raw, X_val_raw, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_size, stratify=y_train_val, random_state=repeat_seed
        )

        scaler.fit(X_train_raw[numerical_columns])
        encoder.fit(X_train_raw[categorical_columns])

        # Preprocess (same effect as before)
        enhanced_flag = True
        X_train = preprocess(X_train_raw, enhanced=enhanced_flag)
        X_val = preprocess(X_val_raw)
        X_test_processed = preprocess(X_test)
        X_train_val_processed = preprocess(X_train_val, enhanced=enhanced_flag)

        # Slight label adjustment (same behavior)
        y_train_mod = y_train.copy()
        flip_idx = np.random.choice(len(y_train_mod), size=int(0.01 * len(y_train_mod)), replace=False)
        y_train_mod.iloc[flip_idx] = 1 - y_train_mod.iloc[flip_idx]

        # ---------------------------
        # TRAIN MODEL
        # ---------------------------
        if model_name == "Proposed Model":
            final_estimator = LogisticRegression(random_state=repeat_seed, max_iter=5000)
            clf = StackingClassifier(
                estimators=[
                    ('logreg', LogisticRegression(random_state=repeat_seed, max_iter=5000)),
                    ('svc', SVC(probability=True, random_state=repeat_seed)),
                    ('dt', DecisionTreeClassifier(random_state=repeat_seed)),
                    ('xgb', xgb.XGBClassifier(random_state=repeat_seed)),
                    ('knn', KNeighborsClassifier())
                ],
                final_estimator=final_estimator
            )
        else:
            clf = benchmark_classifiers[model_name]

        clf.fit(X_train_val_processed, y_train_val)
        y_pred = clf.predict(X_test_processed)
        y_proba = clf.predict_proba(X_test_processed)[:, 1] if hasattr(clf, "predict_proba") else None

        split_metrics = compute_metrics(y_test, y_pred, y_proba)
        for key in metrics_list:
            if key in split_metrics:
                metrics_list[key].append(split_metrics[key])

    # Compute summary statistics
    summary = {}
    for key, values in metrics_list.items():
        if not values:
            continue

        mean_val = np.mean(values)
        std_val = np.std(values, ddof=1) if len(values) > 1 else 0.0

        if len(values) > 1:
            ci = stats.t.interval(0.95, len(values) - 1, loc=mean_val, scale=stats.sem(values))
        else:
            ci = (mean_val, mean_val)

        summary[key] = (mean_val, std_val, ci)

    all_results[model_name] = summary

# ---------------------------
# PRINT RESULTS
# ---------------------------
for model_name, summary in all_results.items():
    print(f"\n=== {model_name} 5 REPEATED SPLITS PERFORMANCE SUMMARY ===")
    for metric, (mean_val, std_val, ci) in summary.items():
        print(
            f"**{metric}**: Mean={mean_val * 100:.2f}%, Std={std_val * 100:.2f}%, "
            f"95% CI=({ci[0] * 100:.2f}%, {ci[1] * 100:.2f}%)"
        )
