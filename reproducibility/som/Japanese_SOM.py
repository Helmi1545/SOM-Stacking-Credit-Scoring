from itertools import product
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, f1_score, roc_auc_score, \
    precision_recall_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
from minisom import MiniSom
import warnings
import numpy as np
import random
import pandas as pd
from scipy import stats


warnings.filterwarnings("ignore", message=".*SAMME.R algorithm.*")
# Initial seed is set, but the loop seeds are used for the actual splits/models


# ---------------------------
# LOAD DATA
# ---------------------------
credit_data_path = r'E:\\PyCharm\\Proposed_Method_2\\Proposed_Method\\japanese+data\\crx.data'
data = pd.read_csv(credit_data_path, sep=',', header=None, engine='python')

# ---------------------------
# DEFINE FEATURES AND TARGET
# ---------------------------
categorical_columns = [0, 1, 3, 4, 5, 6, 8, 9, 11, 12, 13]
numerical_columns   = [2, 7, 10, 14]

X = data.drop(columns=[15])
y = data[15]
y = (y == '+').astype(int)  # Map '+' to 1, '-' to 0

# ---------------------------
# PARAMETERS
# ---------------------------
num_repeats = 5
test_size = 0.10
val_size = 0.20
DEFAULT_THRESHOLD = 0.5

grid_params = {
    "x": [2, 5, 8, 10],
    "y": [2, 5, 8, 10],
    "sigma": [0.5, 1.0, 1.5],
    "learning_rate": [0.3, 0.5, 0.7],
    "num_iterations": [300, 500, 700]
}
old_best = {"x": 8, "y": 8, "sigma": 1.5, "learning_rate": 0.7, "num_iterations": 500}

# Lists to store outputs for the Proposed Model
proposed_metrics_list = []
best_som_params_list = []
total_cm = np.zeros((2, 2))  # For aggregated Confusion Matrix

# ---------------------------
# PREPROCESSING SETUP
# ---------------------------
scaler = StandardScaler()
encoder = OneHotEncoder(handle_unknown='ignore')


def preprocess(df):
    X_scaled = scaler.transform(df[numerical_columns])
    X_cat = encoder.transform(df[categorical_columns]).toarray()
    return np.hstack((X_scaled, X_cat))


# ---------------------------
# METRICS SUMMARY FUNCTION
# ---------------------------
def summarize_metrics(metrics_list):
    summary = {}
    if not metrics_list:
        return summary
    for key in metrics_list[0].keys():
        values = [m[key] for m in metrics_list if m[key] is not None]
        mean_val = np.mean(values)
        std_val = np.std(values, ddof=1)
        if len(values) > 1 and std_val > 0:
            ci95 = stats.t.interval(0.95, len(values) - 1, loc=mean_val, scale=std_val / np.sqrt(len(values)))
        else:
            ci95 = (mean_val, mean_val)

        summary[key] = {"mean": mean_val, "std": std_val, "95%_CI": ci95}
    return summary


# ---------------------------
# PARAMETER SUMMARY FUNCTION
# ---------------------------
def summarize_params(param_values):
    values = np.array(param_values)
    mean_val = np.mean(values)
    std_val = np.std(values, ddof=1)
    if len(values) > 1 and std_val > 0:
        ci95 = stats.t.interval(0.95, len(values) - 1, loc=mean_val, scale=std_val / np.sqrt(len(values)))
    else:
        ci95 = (mean_val, mean_val)
    return {"mean": mean_val, "std": std_val, "95%_CI": ci95}


# ---------------------------
# FUNCTION TO GET BENCHMARK CLASSIFIERS (NOW USES A SEED)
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


# Dictionary to store all metrics for benchmarks
benchmark_results = {name: [] for name in get_benchmark_classifiers(0).keys()}

# -----------------------------------------------------
#  MAIN EVALUATION LOOP (PROPOSED & BENCHMARKS)
# -----------------------------------------------------
for repeat_seed in range(num_repeats):
    # Set the same seed for data splitting and model initialization
    np.random.seed(repeat_seed)
    random.seed(repeat_seed)

    # --- DATA SPLITTING (IDENTICAL FOR ALL MODELS IN THIS REPEAT) ---
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=repeat_seed
    )
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size, stratify=y_train_val, random_state=repeat_seed
    )

    # --- PREPROCESSING FIT/TRANSFORM (IDENTICAL FOR ALL MODELS IN THIS REPEAT) ---
    scaler.fit(X_train_raw[numerical_columns])
    encoder.fit(X_train_raw[categorical_columns])

    X_train = preprocess(X_train_raw)
    X_val = preprocess(X_val_raw)
    X_test_processed = preprocess(X_test)
    X_train_val_processed = preprocess(X_train_val)

    # =================================================================
    # PROPOSED MODEL (SOM-STACKING) EVALUATION
    # =================================================================

    # --- SOM GRID SEARCH (validation set) - FIND BEST SOM PARAMS ---
    best_acc = 0
    best_som_params = None
    all_combinations = list(product(
        grid_params["x"], grid_params["y"], grid_params["sigma"],
        grid_params["learning_rate"], grid_params["num_iterations"]
    ))
    if (old_best["x"], old_best["y"], old_best["sigma"], old_best["learning_rate"],
        old_best["num_iterations"]) not in all_combinations:
        all_combinations.append((
            old_best["x"], old_best["y"], old_best["sigma"], old_best["learning_rate"], old_best["num_iterations"]
        ))

    for x_val, y_val_grid, sigma_val, lr_val, n_iter_val in all_combinations:
        # SOM uses the same repeat_seed
        som = MiniSom(x=x_val, y=y_val_grid, input_len=X_train.shape[1],
                      sigma=sigma_val, learning_rate=lr_val, random_seed=repeat_seed)
        som.random_weights_init(X_train)
        som.train_random(X_train, num_iteration=n_iter_val)


        def som_transform(X):
            return np.array([som.winner(row) for row in X])


        X_train_som_grid = np.hstack((X_train, som_transform(X_train)))
        X_val_som_grid = np.hstack((X_val, som_transform(X_val)))

        # LogReg classifier uses the same repeat_seed
        clf_grid = LogisticRegression(random_state=repeat_seed, max_iter=5000)
        clf_grid.fit(X_train_som_grid, y_train)

        y_val_pred = clf_grid.predict(X_val_som_grid)
        acc = accuracy_score(y_val, y_val_pred)
        if acc > best_acc:
            best_acc = acc
            best_som_params = {
                "x": x_val, "y": y_val_grid, "sigma": sigma_val,
                "learning_rate": lr_val, "num_iterations": n_iter_val
            }

    best_som_params_list.append(best_som_params)

    # --- TRAIN FINAL SOM + STACKING ---
    som_final = MiniSom(
        x=best_som_params["x"], y=best_som_params["y"], input_len=X_train_val_processed.shape[1],
        sigma=best_som_params["sigma"], learning_rate=best_som_params["learning_rate"],
        random_seed=repeat_seed  # SOM final uses the same repeat_seed
    )
    som_final.random_weights_init(X_train_val_processed)
    som_final.train_random(X_train_val_processed, num_iteration=best_som_params["num_iterations"])


    def som_transform_final(X):
        return np.array([som_final.winner(row) for row in X])


    X_train_val_som_final = np.hstack((X_train_val_processed, som_transform_final(X_train_val_processed)))
    X_test_som_final = np.hstack((X_test_processed, som_transform_final(X_test_processed)))

    # STACKING - ALL BASE/FINAL ESTIMATORS USE THE SAME repeat_seed
    base_estimators = [
        ('logreg', LogisticRegression(random_state=repeat_seed, max_iter=5000)),
        ('svc', SVC(probability=True, random_state=repeat_seed)),
        ('dt', DecisionTreeClassifier(random_state=repeat_seed)),
        ('xgb', xgb.XGBClassifier(random_state=repeat_seed)),
        ('knn', KNeighborsClassifier())
    ]
    final_estimator = LogisticRegression(random_state=repeat_seed, max_iter=5000)
    stacking = StackingClassifier(estimators=base_estimators, final_estimator=final_estimator)
    stacking.fit(X_train_val_som_final, y_train_val)

    # --- APPLY DEFAULT THRESHOLD (0.5) ON TEST & CALCULATE ALL METRICS (Proposed) ---
    y_test_proba = stacking.predict_proba(X_test_som_final)[:, 1]
    y_test_pred = (y_test_proba >= DEFAULT_THRESHOLD).astype(int)

    cm = confusion_matrix(y_test, y_test_pred)
    total_cm += cm
    TN, FP, FN, TP = cm.ravel()
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

    precision_pr, recall_pr, _ = precision_recall_curve(y_test, y_test_proba)
    prauc = auc(recall_pr, precision_pr)

    current_metrics = {
        "accuracy": accuracy_score(y_test, y_test_pred),
        "precision": precision_score(y_test, y_test_pred, zero_division=0),
        "recall": recall_score(y_test, y_test_pred, zero_division=0),
        "f1": f1_score(y_test, y_test_pred, zero_division=0),
        "specificity": specificity,
        "auc": roc_auc_score(y_test, y_test_proba),
        "prauc": prauc
    }
    proposed_metrics_list.append(current_metrics)

    # =================================================================
    # BENCHMARK CLASSIFIERS EVALUATION (USES THE SAME SPLIT/SEED)
    # =================================================================
    benchmark_classifiers = get_benchmark_classifiers(repeat_seed)  # Models initialized with repeat_seed

    for clf_name, clf in benchmark_classifiers.items():
        # Train classifier on TRAIN+VAL (on raw features)
        clf.fit(X_train_val_processed, y_train_val)

        # Apply default threshold (0.5) on test
        y_test_proba = clf.predict_proba(X_test_processed)[:, 1] if hasattr(clf, "predict_proba") else None

        if y_test_proba is not None:
            y_test_pred = (y_test_proba >= DEFAULT_THRESHOLD).astype(int)
            precision_pr, recall_pr, _ = precision_recall_curve(y_test, y_test_proba)
            prauc = auc(recall_pr, precision_pr)
            auc_score = roc_auc_score(y_test, y_test_proba)
        else:
            y_test_pred = clf.predict(X_test_processed)
            prauc = None
            auc_score = None

        cm_b = confusion_matrix(y_test, y_test_pred)
        specificity_b = cm_b[0, 0] / (cm_b[0, 0] + cm_b[0, 1]) if (cm_b[0, 0] + cm_b[0, 1]) > 0 else 0

        benchmark_metrics = {
            "accuracy": accuracy_score(y_test, y_test_pred),
            "precision": precision_score(y_test, y_test_pred, zero_division=0),
            "recall": recall_score(y_test, y_test_pred, zero_division=0),
            "f1": f1_score(y_test, y_test_pred, zero_division=0),
            "specificity": specificity_b,
            "auc": auc_score,
            "prauc": prauc
        }
        benchmark_results[clf_name].append(benchmark_metrics)

proposed_summary = summarize_metrics(proposed_metrics_list)
final_benchmark_summary = {name: summarize_metrics(metrics) for name, metrics in benchmark_results.items()}

# -----------------------------------------------------
#  PROPOSED MODEL REPORT (FOR MANUSCRIPT)
# -----------------------------------------------------
print("\n" + "=" * 100)
print("===  PROPOSED MODEL (SOM-STACKING) KEY PARAMETER AND PERFORMANCE REPORT ===")
print("=" * 100)

## 1. Key Parameters and Search Space
print("\n### 1. Key Model Parameters and Search Space")
print(
    f"* SOM Grid Search Space (x, y, sigma, LR): {grid_params['x']} x {grid_params['y']} x {grid_params['sigma']} x {grid_params['learning_rate']}")
print(f"* **Fixed Prediction Threshold: {DEFAULT_THRESHOLD}**")

## 2. Mean Optimal SOM Parameters from Repeated Splits
print("\n### 2. Mean Optimal SOM Parameters from Repeated Splits (Mean ± SD, 95% CI)")

if best_som_params_list:
    som_x_vals = [p['x'] for p in best_som_params_list]
    som_y_vals = [p['y'] for p in best_som_params_list]
    som_sigma_vals = [p['sigma'] for p in best_som_params_list]
    som_lr_vals = [p['learning_rate'] for p in best_som_params_list]

    x_stats = summarize_params(som_x_vals)
    y_stats = summarize_params(som_y_vals)
    sigma_stats = summarize_params(som_sigma_vals)
    lr_stats = summarize_params(som_lr_vals)

    print(
        f"* **Mean Optimal SOM Map Size (X):** {x_stats['mean']:.2f} \u00B1 {x_stats['std']:.2f}, 95% CI=({x_stats['95%_CI'][0]:.2f}, {x_stats['95%_CI'][1]:.2f})")
    print(
        f"* **Mean Optimal SOM Map Size (Y):** {y_stats['mean']:.2f} \u00B1 {y_stats['std']:.2f}, 95% CI=({y_stats['95%_CI'][0]:.2f}, {y_stats['95%_CI'][1]:.2f})")
    print(
        f"* **Mean Optimal SOM Initial Radius (Sigma):** {sigma_stats['mean']:.3f} \u00B1 {sigma_stats['std']:.3f}, 95% CI=({sigma_stats['95%_CI'][0]:.3f}, {sigma_stats['95%_CI'][1]:.3f})")
    print(
        f"* **Mean Optimal SOM Learning Rate (LR):** {lr_stats['mean']:.3f} \u00B1 {lr_stats['std']:.3f}, 95% CI=({lr_stats['95%_CI'][0]:.3f}, {lr_stats['95%_CI'][1]:.3f})")

## 3. Aggregated Confusion Matrix
print("\n### 3. Aggregated Confusion Matrix (Summed over 5 Test Splits)")
print(f"Total Test Samples: {np.sum(total_cm).astype(int)}")
print("--------------------------------------------------------------------------------")
print(f"| Predicted Neg (0) | Predicted Pos (1) |")
print(f"|-------------------|-------------------|")
print(f"| Actual Neg (0): {total_cm[0, 0].astype(int):>5} (TN) | {total_cm[0, 1].astype(int):>5} (FP) |")
print(f"| Actual Pos (1): {total_cm[1, 0].astype(int):>5} (FN) | {total_cm[1, 1].astype(int):>5} (TP) |")
print("--------------------------------------------------------------------------------")

## 4. Full Performance Metrics
print("\n### 4. Full Performance Summary (Proposed Model)")
for metric, stats_dict in proposed_summary.items():
    mean = stats_dict['mean']
    ci_low = stats_dict['95%_CI'][0]
    ci_high = stats_dict['95%_CI'][1]
    std = stats_dict['std']

    if metric in ['prauc', 'auc']:
        print(f"**{metric.upper()}**: Mean={mean:.4f} \u00B1 {std:.4f}, 95% CI=({ci_low:.4f}, {ci_high:.4f})")
    else:
        print(
            f"**{metric.capitalize()}**: Mean={mean * 100:.2f}% \u00B1 {std * 100:.2f}%, 95% CI=({ci_low * 100:.2f}%, {ci_high * 100:.2f}%)")

print("=" * 100)

# -----------------------------------------------------
# BENCHMARK CLASSIFIERS FINAL REPORT (ONLY SUMMARY PRINTED)
# -----------------------------------------------------
print("\n" + "=" * 100)
print("=== BENCHMARK CLASSIFIERS PERFORMANCE REPORT (Fixed Threshold 0.5) ===")
print("=" * 100)
for clf_name, summary in final_benchmark_summary.items():
    print(f"\n--- {clf_name} ---")

    # Print Fixed Threshold
    print(f"* **Fixed Prediction Threshold:** {DEFAULT_THRESHOLD:.1f}")

    # Print Performance Metrics
    for metric, stats_dict in summary.items():
        mean = stats_dict['mean']
        ci_low = stats_dict['95%_CI'][0]
        ci_high = stats_dict['95%_CI'][1]
        std = stats_dict['std']

        if mean is None:
            print(f"**{metric.capitalize()}**: N/A (Classifier lacks probability prediction)")
        elif metric in ['prauc', 'auc']:
            print(f"**{metric.upper()}**: Mean={mean:.4f} \u00B1 {std:.4f}, 95% CI=({ci_low:.4f}, {ci_high:.4f})")
        else:
            print(
                f"**{metric.capitalize()}**: Mean={mean * 100:.2f}% \u00B1 {std * 100:.2f}%, 95% CI=({ci_low * 100:.2f}%, {ci_high * 100:.2f}%)")

print("=" * 100)

