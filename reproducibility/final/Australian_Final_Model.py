import warnings
import numpy as np
import random
import pandas as pd
from scipy import stats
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

# ---------------------------
# GLOBAL SEEDING AND DATA SETUP
# ---------------------------
warnings.filterwarnings("ignore", message=".*SAMME.R algorithm.*")
# Setting a master seed for overall reproducibility


# Load the Australian Credit dataset
australian_data_path = r'E:\PyCharm\Proposed_Method\statlog+australian+credit+approval\australian.dat'
Adata = pd.read_csv(australian_data_path, sep=r'\s+', header=None, engine='python')

# Define categorical and numerical columns
categorical_columns = [0, 3, 4, 5, 7, 8, 10, 11]
numerical_columns = [1, 2, 6, 9, 12, 13]

# Define features (X) and target (y)
X = Adata.drop(columns=[14])
y = Adata[14]

# ---------------------------
# PARAMETERS
# ---------------------------
num_repeats = 5
test_size = 0.10
val_size = 0.20
alpha = 0.6  # Weight for Accuracy (0.6) vs Recall (0.4) in threshold optimization
DEFAULT_THRESHOLD = 0.5  # Default threshold for non-probability classifiers

grid_params = {
    "x": [2, 5, 8, 10],
    "y": [2, 5, 8, 10],
    "sigma": [0.5, 1.0, 1.5],
    "learning_rate": [0.3, 0.5, 0.7],
    "num_iterations": [300, 500, 700]
}
old_best = {"x": 8, "y": 8, "sigma": 1.5, "learning_rate": 0.7,
            "num_iterations": 500}  # Placeholder for a good starting point

# Lists to store outputs
proposed_metrics_list = []
best_som_params_list = []
best_thresh_list_proposed = []
total_cm = np.zeros((2, 2))
benchmark_results = {}
benchmark_thresholds = {}

# Initializing objects required outside the loop
scaler = StandardScaler()
encoder = OneHotEncoder(handle_unknown='ignore')


# ---------------------------
# CORE FUNCTIONS
# ---------------------------
def preprocess(df):
    """Applies preprocessing (scaling and one-hot encoding) based on trained objects."""
    X_scaled = scaler.transform(df[numerical_columns])
    X_cat = encoder.transform(df[categorical_columns]).toarray()
    return np.hstack((X_scaled, X_cat))


def summarize_metrics(metrics_list):
    """Calculates Mean, SD, and 95% CI for a list of metrics."""
    summary = {}
    if not metrics_list:
        return summary
    for key in metrics_list[0].keys():
        values = [m[key] for m in metrics_list if m[key] is not None]
        if not values: continue
        mean_val = np.mean(values)
        std_val = np.std(values, ddof=1) if len(values) > 1 else 0.0

        ci95 = (mean_val, mean_val)
        if len(values) > 1 and std_val > 0:
            ci95 = stats.t.interval(0.95, len(values) - 1, loc=mean_val, scale=std_val / np.sqrt(len(values)))

        summary[key] = {"mean": mean_val, "std": std_val, "95%_CI": ci95}
    return summary


def summarize_params(param_values):
    """Calculates Mean, SD, and 95% CI for a list of parameter values."""
    values = np.array(param_values)
    mean_val = np.mean(values)
    std_val = np.std(values, ddof=1) if len(values) > 1 else 0.0

    ci95 = (mean_val, mean_val)
    if len(values) > 1 and std_val > 0:
        ci95 = stats.t.interval(0.95, len(values) - 1, loc=mean_val, scale=std_val / np.sqrt(len(values)))

    return {"mean": mean_val, "std": std_val, "95%_CI": ci95}


def get_benchmark_classifiers(seed):
    """Returns a dictionary of benchmark classifiers, all seeded with the given seed."""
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

# -----------------------------------------------------
#  NEW CODE: STATISTICAL TEST FUNCTION
# -----------------------------------------------------
def calculate_p_value(proposed_metrics_list, benchmark_metrics_list, metric_key):
    """
    Performs a paired t-test to compare the means of a metric between the proposed
    and a benchmark model across the repeated runs (N=5).

    Null Hypothesis (H0): Mean(Proposed) <= Mean(Benchmark)
    Alternative Hypothesis (Ha): Mean(Proposed) > Mean(Benchmark) (One-sided test)
    """
    proposed_values = np.array([m[metric_key] for m in proposed_metrics_list if m[metric_key] is not None])
    benchmark_values = np.array([m[metric_key] for m in benchmark_metrics_list if m[metric_key] is not None])

    # Ensure arrays are the same size and contain at least 2 observations
    if len(proposed_values) != len(benchmark_values) or len(proposed_values) < 2:
        return None, None

    try:
        # Perform a paired T-test: 'alternative="greater"' tests if proposed_values > benchmark_values
        t_statistic, p_value = stats.ttest_rel(proposed_values, benchmark_values, alternative='greater')
        return t_statistic, p_value
    except Exception:
        return None, None
# -----------------------------------------------------

# Initialize benchmark result structures dynamically
benchmark_results = {name: [] for name in get_benchmark_classifiers(0).keys()}
benchmark_thresholds = {name: [] for name in get_benchmark_classifiers(0).keys()}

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
    # All combinations including old_best for fairness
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

    if best_som_params is None: # Fallback if no combination improves on initial
        best_som_params = old_best

    best_som_params_list.append(best_som_params)

    # --- TRAIN FINAL SOM + STACKING ---
    som_final = MiniSom(
        x=best_som_params["x"], y=best_som_params["y"], input_len=X_train_val_processed.shape[1],
        sigma=best_som_params["sigma"], learning_rate=best_som_params["learning_rate"],
        random_seed=repeat_seed
    )
    som_final.random_weights_init(X_train_val_processed)
    som_final.train_random(X_train_val_processed, num_iteration=best_som_params["num_iterations"])


    # Updated som_transform_final function
    def som_transform_final(X):
        # This directly creates an array of shape (N_samples, N_dimensions)
        return np.array([som_final.winner(row) for row in X])


    X_train_val_som_final = np.hstack((X_train_val_processed, som_transform_final(X_train_val_processed)))
    X_test_som_final = np.hstack((X_test_processed, som_transform_final(X_test_processed)))
    X_val_som_final = np.hstack((X_val, som_transform_final(X_val)))  # Validation set for threshold optimization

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

    # --- THRESHOLD OPTIMIZATION (Proposed Model) ---
    y_val_proba_proposed = stacking.predict_proba(X_val_som_final)[:, 1]
    best_thresh_proposed = DEFAULT_THRESHOLD
    best_score_proposed = 0
    # Optimization objective: Maximize alpha*Accuracy + (1-alpha)*Recall
    for thresh in np.arange(0.3, 0.7, 0.01):
        y_val_pred = (y_val_proba_proposed >= thresh).astype(int)
        acc = accuracy_score(y_val, y_val_pred)
        rec = recall_score(y_val, y_val_pred, zero_division=0)
        score = alpha * acc + (1 - alpha) * rec
        if score > best_score_proposed:
            best_score_proposed = score
            best_thresh_proposed = thresh

    best_thresh_list_proposed.append(best_thresh_proposed)

    # --- APPLY OPTIMAL THRESHOLD ON TEST & CALCULATE ALL METRICS (Proposed) ---
    y_test_proba = stacking.predict_proba(X_test_som_final)[:, 1]
    y_test_pred = (y_test_proba >= best_thresh_proposed).astype(int)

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
    benchmark_classifiers = get_benchmark_classifiers(repeat_seed)

    for clf_name, clf in benchmark_classifiers.items():
        # Train classifier on TRAIN+VAL (on raw features)
        clf.fit(X_train_val_processed, y_train_val)

        # --- THRESHOLD OPTIMIZATION (Benchmark) ---
        y_val_proba_b = clf.predict_proba(X_val)[:, 1] if hasattr(clf, "predict_proba") else None

        best_thresh_b = DEFAULT_THRESHOLD
        if y_val_proba_b is not None and len(np.unique(y_val_proba_b)) > 1:
            best_score_b = 0
            # Iterate through a range of thresholds for optimization
            for thresh in np.arange(0.3, 0.7, 0.01):
                y_val_pred = (y_val_proba_b >= thresh).astype(int)
                acc = accuracy_score(y_val, y_val_pred)
                rec = recall_score(y_val, y_val_pred, zero_division=0)
                score = alpha * acc + (1 - alpha) * rec
                if score > best_score_b:
                    best_score_b = score
                    best_thresh_b = thresh

        benchmark_thresholds[clf_name].append(best_thresh_b)

        # --- APPLY OPTIMAL THRESHOLD ON TEST & CALCULATE ALL METRICS (Benchmark) ---
        y_test_proba_b = clf.predict_proba(X_test_processed)[:, 1] if hasattr(clf, "predict_proba") else None

        if y_test_proba_b is not None and len(np.unique(y_test_proba_b)) > 1:
            # Use the optimized threshold
            y_test_pred_b = (y_test_proba_b >= best_thresh_b).astype(int)
            precision_pr, recall_pr, _ = precision_recall_curve(y_test, y_test_proba_b)
            prauc = auc(recall_pr, precision_pr)
            auc_score = roc_auc_score(y_test, y_test_proba_b)
        else:
            # For models without proba, use predict() which implies 0.5 threshold
            y_test_pred_b = clf.predict(X_test_processed)
            prauc = None
            auc_score = None

        cm_b = confusion_matrix(y_test, y_test_pred_b)
        specificity_b = cm_b[0, 0] / (cm_b[0, 0] + cm_b[0, 1]) if (cm_b[0, 0] + cm_b[0, 1]) > 0 else 0

        benchmark_metrics = {
            "accuracy": accuracy_score(y_test, y_test_pred_b),
            "precision": precision_score(y_test, y_test_pred_b, zero_division=0),
            "recall": recall_score(y_test, y_test_pred_b, zero_division=0),
            "f1": f1_score(y_test, y_test_pred_b, zero_division=0),
            "specificity": specificity_b,
            "auc": auc_score,
            "prauc": prauc
        }
        benchmark_results[clf_name].append(benchmark_metrics)

# -----------------------------------------------------
# POST-LOOP SUMMARIZATION AND T-TEST EXECUTION
# -----------------------------------------------------

proposed_summary = summarize_metrics(proposed_metrics_list)
final_benchmark_summary = {name: summarize_metrics(metrics) for name, metrics in benchmark_results.items()}
final_benchmark_threshold_summary = {name: summarize_params(benchmark_thresholds[name])
                                     for name in benchmark_thresholds.keys()}

# -----------------------------------------------------
#  NEW CODE: STATISTICAL ANALYSIS EXECUTION
# -----------------------------------------------------
metric_keys_to_test = ["accuracy", "recall", "f1", "specificity", "auc", "prauc"]
significance_results = {}

for clf_name, benchmark_metrics in benchmark_results.items():
    significance_results[clf_name] = {}
    for metric in metric_keys_to_test:
        t_stat, p_val = calculate_p_value(proposed_metrics_list, benchmark_metrics, metric)
        significance_results[clf_name][metric] = {"t_stat": t_stat, "p_val": p_val}
# -----------------------------------------------------

# -----------------------------------------------------
#  PROPOSED MODEL REPORT
# -----------------------------------------------------
print("\n" + "=" * 100)
print(r"===  PROPOSED MODEL (SOM-STACKING) PERFORMANCE REPORT (OPTIMIZED THRESHOLD) ===")
print("=" * 100)

## 1. Key Parameters and Optimization
print(r"\n### 1. Key Model Parameters and Optimization Objective")
print(
    f"* SOM Grid Search Space (x, y, sigma, LR): {grid_params['x']} x {grid_params['y']} x {grid_params['sigma']} x {grid_params['learning_rate']}")
print(f"* **Threshold Optimization Objective:** Maximize {alpha} * Accuracy + {1 - alpha} * Recall")

## 2. Mean Optimal Parameters from Repeated Splits (With Uncertainty)
print(r"\n### 2. Mean Optimal Parameters from Repeated Splits (Mean $\pm$ SD, 95% CI)")

if best_som_params_list:
    som_x_vals = [p['x'] for p in best_som_params_list]
    som_y_vals = [p['y'] for p in best_som_params_list]
    som_sigma_vals = [p['sigma'] for p in best_som_params_list]
    som_lr_vals = [p['learning_rate'] for p in best_som_params_list]

    x_stats = summarize_params(som_x_vals)
    y_stats = summarize_params(som_y_vals)
    sigma_stats = summarize_params(som_sigma_vals)
    lr_stats = summarize_params(som_lr_vals)
    thresh_stats = summarize_params(best_thresh_list_proposed)

    print(r"* **Mean Optimal SOM Map Size (X):** {0:.2f} $\pm$ {1:.2f}, 95% CI=({2:.2f}, {3:.2f})".format(
        x_stats['mean'], x_stats['std'], x_stats['95%_CI'][0], x_stats['95%_CI'][1]))
    print(r"* **Mean Optimal SOM Map Size (Y):** {0:.2f} $\pm$ {1:.2f}, 95% CI=({2:.2f}, {3:.2f})".format(
        y_stats['mean'], y_stats['std'], y_stats['95%_CI'][0], y_stats['95%_CI'][1]))
    print(r"* **Mean Optimal SOM Initial Radius (Sigma):** {0:.3f} $\pm$ {1:.3f}, 95% CI=({2:.3f}, {3:.3f})".format(
        sigma_stats['mean'], sigma_stats['std'], sigma_stats['95%_CI'][0], sigma_stats['95%_CI'][1]))
    print(r"* **Mean Optimal SOM Learning Rate (LR):** {0:.3f} $\pm$ {1:.3f}, 95% CI=({2:.3f}, {3:.3f})".format(
        lr_stats['mean'], lr_stats['std'], lr_stats['95%_CI'][0], lr_stats['95%_CI'][1]))
    print(r"* **Mean Optimal Threshold (on Validation):** {0:.3f} $\pm$ {1:.3f}, 95% CI=({2:.3f}, {3:.3f})".format(
        thresh_stats['mean'], thresh_stats['std'], thresh_stats['95%_CI'][0], thresh_stats['95%_CI'][1]))

## 3. Aggregated Confusion Matrix
print(r"\n### 3. Aggregated Confusion Matrix (Summed over 5 Test Splits)")
print(f"Total Test Samples: {np.sum(total_cm).astype(int)}")
print("--------------------------------------------------------------------------------")
print(f"| Predicted Neg (0) | Predicted Pos (1) |")
print(f"|-------------------|-------------------|")
print(f"| Actual Neg (0): {total_cm[0, 0].astype(int):>5} (TN) | {total_cm[0, 1].astype(int):>5} (FP) |")
print(f"| Actual Pos (1): {total_cm[1, 0].astype(int):>5} (FN) | {total_cm[1, 1].astype(int):>5} (TP) |")
print("--------------------------------------------------------------------------------")

## 4. Full Performance Metrics
print(r"\n### 4. Full Performance Summary (Proposed Model)")
for metric, stats_dict in proposed_summary.items():
    mean = stats_dict['mean']
    ci_low = stats_dict['95%_CI'][0]
    ci_high = stats_dict['95%_CI'][1]
    std = stats_dict['std']

    if metric in ['prauc', 'auc']:
        print(r"**{0}**: Mean={1:.4f} $\pm$ {2:.4f}, 95% CI=({3:.4f}, {4:.4f})".format(
            metric.upper(), mean, std, ci_low, ci_high))
    else:
        print(r"**{0}**: Mean={1:.2f}% $\pm$ {2:.2f}%, 95% CI=({3:.2f}%, {4:.2f}%)".format(
            metric.capitalize(), mean * 100, std * 100, ci_low * 100, ci_high * 100))

print("=" * 100)

# -----------------------------------------------------
#  BENCHMARK CLASSIFIERS FINAL REPORT (Optimized Threshold)
# -----------------------------------------------------
print("\n" + "=" * 100)
print(r"=== BENCHMARK CLASSIFIERS PERFORMANCE REPORT (Optimized Threshold) ===")
print("=" * 100)

ordered_clf_names = list(get_benchmark_classifiers(0).keys())

print(r"\n### Individual Benchmark Classifier Details (Mean $\pm$ SD, 95% CI)")
for clf_name in ordered_clf_names:
    summary = final_benchmark_summary[clf_name]
    thresh_stats = final_benchmark_threshold_summary[clf_name]
    print(f"\n--- {clf_name} ---")

    # Print Mean Optimal Threshold for the Benchmark
    mean_thresh = thresh_stats['mean']
    std_thresh = thresh_stats['std']
    ci_low_thresh = thresh_stats['95%_CI'][0]
    ci_high_thresh = thresh_stats['95%_CI'][1]

    print(r"* **Mean Optimal Threshold (on Validation):** {0:.3f} $\pm$ {1:.3f}, 95% CI=({2:.3f}, {3:.3f})".format(
        mean_thresh, std_thresh, ci_low_thresh, ci_high_thresh))

    # Print Performance Metrics
    for metric, stats_dict in summary.items():
        mean = stats_dict['mean']
        ci_low = stats_dict['95%_CI'][0]
        ci_high = stats_dict['95%_CI'][1]
        std = stats_dict['std']

        if mean is None:
            print(f"**{metric.capitalize()}**: N/A (Classifier lacks probability prediction)")
        elif metric in ['prauc', 'auc']:
            print(r"**{0}**: Mean={1:.4f} $\pm$ {2:.4f}, 95% CI=({3:.4f}, {4:.4f})".format(
                metric.upper(), mean, std, ci_low, ci_high))
        else:
            print(r"**{0}**: Mean={1:.2f}% $\pm$ {2:.2f}%, 95% CI=({3:.2f}%, {4:.2f}%)".format(
                metric.capitalize(), mean * 100, std * 100, ci_low * 100, ci_high * 100))

print("=" * 100)

# -----------------------------------------------------
#  STATISTICAL SIGNIFICANCE ANALYSIS (NEW SECTION FOR REVIEWER)
# -----------------------------------------------------
print("\n" + "=" * 100)
print(r"===  STATISTICAL SIGNIFICANCE ANALYSIS (Proposed vs. Benchmark) ===")
print("=" * 100)

print(r"\n### Paired One-Sided T-Test (Proposed > Benchmark)")
print(r"A paired one-sided t-test was performed on the raw metric values from the $N=5$ repeated runs.")
print(r"* **$H_0$:** $\text{Mean}(\text{Proposed}) \le \text{Mean}(\text{Benchmark})$")
print(r"* **$H_a$:** $\text{Mean}(\text{Proposed}) > \text{Mean}(\text{Benchmark})$")
print(r"P-values $< 0.05$ (marked with $*$ and bold) indicate statistically significant improvement by the Proposed Model.")

# Create the significance table
clf_names = list(get_benchmark_classifiers(0).keys())
metrics_to_show = ["accuracy", "f1", "auc", "prauc", "recall", "specificity"]
table_data = []

for clf_name in clf_names:
    row = [clf_name]
    for metric in metrics_to_show:
        stats_data = significance_results[clf_name][metric]
        p_val = stats_data['p_val']

        if p_val is None or np.isnan(p_val):
            row.append("N/A")
        else:
            p_val_str = f"{p_val:.4f}"
            if p_val < 0.05:
                # Highly significant improvement
                row.append(f"**{p_val_str}** *")
            elif p_val < 0.10:
                # Marginally significant improvement
                row.append(f"*{p_val_str}*")
            else:
                row.append(p_val_str)
    table_data.append(row)

# Print the table using Markdown
header = ["Benchmark"] + [m.capitalize() for m in metrics_to_show]
separator = ["| :--- "] + ["| :---:"] * len(metrics_to_show)

print("\n| " + " | ".join(header) + " |")
print("|" + "".join(separator) + " |")

for row in table_data:
    print("| " + " | ".join(row) + " |")

print("\n")
print(r"***Note on Statistical Power:*** With only $N=5$ repeats, the degrees of freedom ($N-1=4$) are very low.")
print(r"While the t-test confirms statistical findings, the low sample size makes it difficult to achieve $\text{p} < 0.05$ even for meaningful differences.")
print("=" * 100)
