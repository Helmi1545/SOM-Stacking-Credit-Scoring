from itertools import product
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, f1_score, roc_auc_score, \
    precision_recall_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
from minisom import MiniSom
from scipy import stats
import warnings
import numpy as np
import random
import pandas as pd


warnings.filterwarnings("ignore", message=".*SAMME.R algorithm.*")
warnings.simplefilter(action='ignore', category=FutureWarning)



POLISH_DATASET_CONFIG = {
    "path": r'E:\PyCharm\Proposed_Method_2\Proposed_Method\Polish_data\3of5Year.csv',
    "target_col": 0,  # Assuming 'class' is the first column (index 0) in the 3of5Year.csv format
    "sep": ',',  # Common for CSVs, but check your file
}

# ---------------------------
# DATASET SELECTION (TOGGLE HERE)
# ---------------------------
# Currently set to run the Taiwan data as provided in the prompt's context.
# To run the Polish data, change 'CURRENT_DATASET' to 'POLISH'.

CURRENT_DATASET = 'TAIWAN'
# CURRENT_DATASET = 'POLISH' # ⬅ UNCOMMENT THIS TO RUN POLISH DATA

if CURRENT_DATASET == 'TAIWAN':
    # ---------------------------
    # TAIWAN DATASET LOADING AND CLEANING
    # ---------------------------
    taiwan_data_path = r'E:\PyCharm\Proposed_Method_2\Proposed_Method\Taiwan_data\data.csv'
    try:
        data = pd.read_csv(taiwan_data_path)
        data.rename(columns={'Bankrupt?': 'class'}, inplace=True)
        X = data.drop(columns=['class'])
        y = data['class'].astype(int)
        DATASET_NAME = 'TAIWAN'
        print(f"✅ {DATASET_NAME} Data Loaded and Cleaned Successfully. Features: {X.shape[1]}, Samples: {X.shape[0]}")
    except Exception as e:
        print(f"Critical Error loading Taiwan data: {e}")
        exit()

elif CURRENT_DATASET == 'POLISH':
    # ---------------------------
    # POLISH DATASET LOADING AND CLEANING
    # ---------------------------
    try:
        # Load data, assuming no header and class is the first column
        data = pd.read_csv(POLISH_DATASET_CONFIG["path"], sep=POLISH_DATASET_CONFIG["sep"], header=None)
        # Assuming the class column is the one defined in config
        y = data[POLISH_DATASET_CONFIG["target_col"]].astype(int)
        X = data.drop(columns=[POLISH_DATASET_CONFIG["target_col"]])
        DATASET_NAME = 'POLISH'
        print(f"✅ {DATASET_NAME} Data Loaded and Cleaned Successfully. Features: {X.shape[1]}, Samples: {X.shape[0]}")
    except Exception as e:
        print(f"Critical Error loading Polish data: {e}")
        exit()

else:
    print("Invalid DATASET_SELECTION. Please choose 'TAIWAN' or 'POLISH'.")
    exit()

# ---------------------------
# PARAMETERS
# ---------------------------
num_repeats = 5
test_size = 0.10
val_size = 0.20
alpha = 0.6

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
best_thresh_list = []
total_cm = np.zeros((2, 2))


# ---------------------------
# PARAMETER SUMMARY FUNCTION (for SOM/Thresholds)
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
# BENCHMARK CLASSIFIERS - DEFINITION (Uses repeat_seed)
# ---------------------------
def get_benchmark_classifiers(seed):
    """Initializes benchmark classifiers using the given repeat_seed."""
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


# Initialization for result aggregation (outside the loop)
benchmark_results = {name: [] for name in get_benchmark_classifiers(42).keys()}
benchmark_thresholds = {name: [] for name in get_benchmark_classifiers(42).keys()}

# ---------------------------
# REPEATED SPLITS (PROPOSED MODEL & BENCHMARKS)
# ---------------------------
for repeat_seed in range(num_repeats):
    np.random.seed(repeat_seed)
    random.seed(repeat_seed)

    # Train+val / test split
    X_train_val_raw, X_test_raw, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=repeat_seed
    )
    # Train / val split
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_train_val_raw, y_train_val, test_size=val_size, stratify=y_train_val, random_state=repeat_seed
    )

    # ---------------------------
    # PREPROCESSING: IMPUTATION + SCALING
    # ---------------------------
    imputer = SimpleImputer(strategy='mean')
    scaler = StandardScaler()

    # 1. Impute missing values (fit on train only)
    # The Polish dataset is known for having many NaNs, so imputation is critical here.
    X_train_imputed = imputer.fit_transform(X_train_raw)
    X_val_imputed = imputer.transform(X_val_raw)
    X_test_imputed = imputer.transform(X_test_raw)
    X_train_val_imputed = imputer.transform(X_train_val_raw)

    # 2. Scale features (fit on train imputed only)
    X_train = scaler.fit_transform(X_train_imputed)
    X_val = scaler.transform(X_val_imputed)
    X_test_processed = scaler.transform(X_test_imputed)
    X_train_val_processed = scaler.transform(X_train_val_imputed)

    # Define X_val_processed here for use in the benchmark loop below
    X_val_processed = X_val  # The same scaled/imputed validation set

    # X_val for SOM search / Stacking (using the same variable name as the original script)
    X_val_for_som_stack = X_val_processed  # They are the same set, ensuring this name exists too

    # -----------------------------------------------------
    # A. PROPOSED MODEL (SOM-STACKING)
    # -----------------------------------------------------

    # ---------------------------
    # SOM GRID SEARCH (validation set) - FIND BEST SOM PARAMS
    # ---------------------------
    input_len = X_train.shape[1]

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
        som = MiniSom(x=x_val, y=y_val_grid, input_len=input_len,
                      sigma=sigma_val, learning_rate=lr_val, random_seed=repeat_seed)
        som.random_weights_init(X_train)
        som.train_random(X_train, num_iteration=n_iter_val)


        def som_transform(X, y_dim):
            # Encode 2D winner coordinates into a single feature for safe hstack
            return np.array([(r[0] * y_dim) + r[1] for r in [som.winner(row) for row in X]]).reshape(-1, 1)


        X_train_som_grid = np.hstack((X_train, som_transform(X_train, y_val_grid)))
        X_val_som_grid = np.hstack((X_val, som_transform(X_val, y_val_grid)))

        clf = LogisticRegression(random_state=repeat_seed, max_iter=5000)
        clf.fit(X_train_som_grid, y_train)

        y_val_pred = clf.predict(X_val_som_grid)
        acc = accuracy_score(y_val, y_val_pred)
        if acc > best_acc:
            best_acc = acc
            best_som_params = {
                "x": x_val, "y": y_val_grid, "sigma": sigma_val,
                "learning_rate": lr_val, "num_iterations": n_iter_val
            }

    if best_som_params is None:  # Fallback in case the loop fails or provides no improvement
        best_som_params = old_best
    best_som_params_list.append(best_som_params)

    # ---------------------------
    # TRAIN FINAL SOM + STACKING
    # ---------------------------
    som_final = MiniSom(
        x=best_som_params["x"], y=best_som_params["y"], input_len=X_train_val_processed.shape[1],
        sigma=best_som_params["sigma"], learning_rate=best_som_params["learning_rate"],
        random_seed=repeat_seed
    )
    som_final.random_weights_init(X_train_val_processed)
    som_final.train_random(X_train_val_processed, num_iteration=best_som_params["num_iterations"])


    def som_transform_final(X):
        y_dim = best_som_params["y"]
        return np.array([(r[0] * y_dim) + r[1] for r in [som_final.winner(row) for row in X]]).reshape(-1, 1)


    X_train_val_som_final = np.hstack((X_train_val_processed, som_transform_final(X_train_val_processed)))
    X_test_som_final = np.hstack((X_test_processed, som_transform_final(X_test_processed)))

    # Use the correctly processed X_val for final stacking prediction (X_val_processed/X_val_for_som_stack)
    X_val_som_final = np.hstack((X_val_for_som_stack, som_transform_final(X_val_for_som_stack)))

    # STACKING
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

    # ---------------------------
    # THRESHOLD OPTIMIZATION (validation) - FIND BEST THRESHOLD
    # ---------------------------
    y_val_proba = stacking.predict_proba(X_val_som_final)[:, 1]
    best_thresh = 0.5
    best_score = 0
    # Optimization objective: Maximize 0.6*Accuracy + 0.4*Recall
    for thresh in np.arange(0.3, 0.7, 0.01):
        y_val_pred = (y_val_proba >= thresh).astype(int)
        acc = accuracy_score(y_val, y_val_pred)
        rec = recall_score(y_val, y_val_pred, zero_division=0)
        score = alpha * acc + (1 - alpha) * rec
        if score > best_score:
            best_score = score
            best_thresh = thresh

    best_thresh_list.append(best_thresh)

    # ---------------------------
    # APPLY THRESHOLD ON TEST & CALCULATE ALL METRICS
    # ---------------------------
    y_test_proba = stacking.predict_proba(X_test_som_final)[:, 1]
    y_test_pred = (y_test_proba >= best_thresh).astype(int)

    # Confusion Matrix and Specificity
    cm = confusion_matrix(y_test, y_test_pred)
    total_cm += cm
    TN, FP, FN, TP = cm.ravel()
    # Specificity = TN / (TN + FP)
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

    # PRAUC calculation
    precision_pr, recall_pr, _ = precision_recall_curve(y_test, y_test_proba)
    prauc = auc(recall_pr, precision_pr)

    # Metrics list update for Proposed Model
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

    # -----------------------------------------------------
    # B. BENCHMARK CLASSIFIERS
    # -----------------------------------------------------

    benchmark_classifiers = get_benchmark_classifiers(repeat_seed)

    for clf_name, clf in benchmark_classifiers.items():
        # Train classifier on TRAIN+VAL processed features
        clf.fit(X_train_val_processed, y_train_val)

        # ---------------------------
        # THRESHOLD OPTIMIZATION ON VALIDATION
        # ---------------------------
        # X_val_processed is correctly defined inside the main loop above
        y_val_proba = clf.predict_proba(X_val_processed)[:, 1] if hasattr(clf, "predict_proba") else None

        best_thresh_b = 0.5
        if y_val_proba is not None:
            best_score = 0
            alpha = 0.6
            for thresh in np.arange(0.3, 0.7, 0.01):
                y_val_pred = (y_val_proba >= thresh).astype(int)
                acc = accuracy_score(y_val, y_val_pred)
                rec = recall_score(y_val, y_val_pred, zero_division=0)
                score = alpha * acc + (1 - alpha) * rec
                if score > best_score:
                    best_score = score
                    best_thresh_b = thresh

        benchmark_thresholds[clf_name].append(best_thresh_b)

        # Apply threshold on test
        y_test_proba_b = clf.predict_proba(X_test_processed)[:, 1] if hasattr(clf, "predict_proba") else None

        if y_test_proba_b is not None:
            y_test_pred_b = (y_test_proba_b >= best_thresh_b).astype(int)
            precision_pr, recall_pr, _ = precision_recall_curve(y_test, y_test_proba_b)
            prauc = auc(recall_pr, precision_pr)
            auc_score = roc_auc_score(y_test, y_test_proba_b)
        else:
            y_test_pred_b = clf.predict(X_test_processed)
            prauc = None
            auc_score = None

        cm = confusion_matrix(y_test, y_test_pred_b)
        specificity = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0

        # Store metrics for this repeat
        benchmark_results[clf_name].append({
            "accuracy": accuracy_score(y_test, y_test_pred_b),
            "precision": precision_score(y_test, y_test_pred_b, zero_division=0),
            "recall": recall_score(y_test, y_test_pred_b, zero_division=0),
            "f1": f1_score(y_test, y_test_pred_b, zero_division=0),
            "specificity": specificity,
            "auc": auc_score,
            "prauc": prauc
        })

# Summary statistics for all models
proposed_summary = summarize_metrics(proposed_metrics_list)
final_benchmark_summary = {name: summarize_metrics(metrics) for name, metrics in benchmark_results.items()}
final_benchmark_threshold_summary = {name: summarize_params(benchmark_thresholds[name]) for name in
                                     benchmark_thresholds.keys()}

# -----------------------------------------------------
##  PROPOSED MODEL REPORT (FOR MANUSCRIPT)
# -----------------------------------------------------
print("\n" + "=" * 100)
print(f"===  PROPOSED MODEL (SOM-STACKING) PERFORMANCE REPORT: {DATASET_NAME} DATASET ===")
print("=" * 100)

### 1. Key Model Parameters and Search Space
print("\n### 1. Key Model Parameters and Search Space")
print(
    f"* **SOM Grid Search Space (x, y, sigma, LR):** {grid_params['x']} x {grid_params['y']} x {grid_params['sigma']} x {grid_params['learning_rate']}")
print(f"* **Threshold Optimization Objective:** Maximize {alpha} * Accuracy + {1 - alpha} * Recall")

### 2. Mean Optimal Parameters from Repeated Splits (With Uncertainty)
print("\n### 2. Mean Optimal Parameters from Repeated Splits (Mean \u00B1 SD, 95% CI)")

if best_som_params_list:
    som_x_vals = [p['x'] for p in best_som_params_list]
    som_y_vals = [p['y'] for p in best_som_params_list]
    som_sigma_vals = [p['sigma'] for p in best_som_params_list]
    som_lr_vals = [p['learning_rate'] for p in best_som_params_list]

    x_stats = summarize_params(som_x_vals)
    y_stats = summarize_params(som_y_vals)
    sigma_stats = summarize_params(som_sigma_vals)
    lr_stats = summarize_params(som_lr_vals)
    thresh_stats = summarize_params(best_thresh_list)

    print(
        f"* **Mean Optimal SOM Map Size (X):** {x_stats['mean']:.2f} \u00B1 {x_stats['std']:.2f}, 95% CI=({x_stats['95%_CI'][0]:.2f}, {x_stats['95%_CI'][1]:.2f})")
    print(
        f"* **Mean Optimal SOM Map Size (Y):** {y_stats['mean']:.2f} \u00B1 {y_stats['std']:.2f}, 95% CI=({y_stats['95%_CI'][0]:.2f}, {y_stats['95%_CI'][1]:.2f})")
    print(
        f"* **Mean Optimal SOM Initial Radius (Sigma):** {sigma_stats['mean']:.3f} \u00B1 {sigma_stats['std']:.3f}, 95% CI=({sigma_stats['95%_CI'][0]:.3f}, {sigma_stats['95%_CI'][1]:.3f})")
    print(
        f"* **Mean Optimal SOM Learning Rate (LR):** {lr_stats['mean']:.3f} \u00B1 {lr_stats['std']:.3f}, 95% CI=({lr_stats['95%_CI'][0]:.3f}, {lr_stats['95%_CI'][1]:.3f})")
    print(
        f"* **Mean Optimal Threshold (on Validation):** {thresh_stats['mean']:.3f} \u00B1 {thresh_stats['std']:.3f}, 95% CI=({thresh_stats['95%_CI'][0]:.3f}, {thresh_stats['95%_CI'][1]:.3f})")

### 3. Aggregated Confusion Matrix
print("\n### 3. Aggregated Confusion Matrix (Summed over 5 Test Splits)")
print(f"Total Test Samples: {np.sum(total_cm).astype(int)}")
print("--------------------------------------------------------------------------------")
print(f"| Predicted Neg (0) | Predicted Pos (1) |")
print(f"|-------------------|-------------------|")
print(f"| Actual Neg (0): {total_cm[0, 0].astype(int):>5} (TN) | {total_cm[0, 1].astype(int):>5} (FP) |")
print(f"| Actual Pos (1): {total_cm[1, 0].astype(int):>5} (FN) | {total_cm[1, 1].astype(int):>5} (TP) |")
print("--------------------------------------------------------------------------------")

### 4. Full Performance Metrics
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

# ---------------------------
# PRINT BENCHMARK RESULTS
# ---------------------------
print("\n" + "=" * 100)
print(f"=== BENCHMARK CLASSIFIERS PERFORMANCE REPORT: {DATASET_NAME} DATASET ===")
print("=" * 100)
for clf_name in final_benchmark_summary.keys():
    summary = final_benchmark_summary[clf_name]
    thresh_stats = final_benchmark_threshold_summary[clf_name]
    print(f"\n--- {clf_name} ---")

    # Print Mean Optimal Threshold for the Benchmark (as requested)
    mean_thresh = thresh_stats['mean']
    std_thresh = thresh_stats['std']
    ci_low_thresh = thresh_stats['95%_CI'][0]
    ci_high_thresh = thresh_stats['95%_CI'][1]

    print(
        f"* **Mean Optimal Threshold (on Validation):** {mean_thresh:.3f} \u00B1 {std_thresh:.3f}, 95% CI=({ci_low_thresh:.3f}, {ci_high_thresh:.3f})")

    # Print Performance Metrics
    for metric, stats_dict in summary.items():
        mean = stats_dict['mean']
        ci_low = stats_dict['95%_CI'][0]
        ci_high = stats_dict['95%_CI'][1]
        std = stats_dict['std']

        if mean is None:
            print(f"**{metric.capitalize()}**: N/A")
        elif metric in ['prauc', 'auc']:
            print(f"**{metric.upper()}**: Mean={mean:.4f} \u00B1 {std:.4f}, 95% CI=({ci_low:.4f}, {ci_high:.4f})")
        else:
            print(
                f"**{metric.capitalize()}**: Mean={mean * 100:.2f}% \u00B1 {std * 100:.2f}%, 95% CI=({ci_low * 100:.2f}%, {ci_high * 100:.2f}%)")

print("=" * 100)

# ----------------------------------------------------------------------------------------------------
## 🔬 STATISTICAL SIGNIFICANCE ANALYSIS (Proposed vs. Benchmark)
# ----------------------------------------------------------------------------------------------------
print("\n" + "=" * 100)
print(f"===  STATISTICAL SIGNIFICANCE ANALYSIS ({DATASET_NAME} DATASET: Proposed vs. Benchmark) ===")
print("=" * 100)

print("\n### Paired One-Sided T-Test (Proposed > Benchmark)")
print("A paired one-sided t-test was performed on the raw metric values from the $N=5$ repeated runs.")
print(r"* $\mathbf{H_0}$: $\text{Mean}(\text{Proposed}) \le \text{Mean}(\text{Benchmark})$")
print(r"* $\mathbf{H_a}$: $\text{Mean}(\text{Proposed}) > \text{Mean}(\text{Benchmark})$")
print(
    "P-values $< 0.05$ (marked with $*$ and bold) indicate statistically significant improvement by the Proposed Model.")

# Metric list for the table
metrics = ["accuracy", "f1", "auc", "prauc", "recall", "specificity"]

# Build the table header
table_header = "| Benchmark | " + " | ".join(m.capitalize() for m in metrics) + " |"
table_separator = "| :--- |" + " :---:|" * len(metrics)
print("\n" + table_header)
print(table_separator)

# Iterate through each benchmark for the t-test
for clf_name, bench_metrics in benchmark_results.items():
    p_values = {}
    proposed_values = [m[metric] for m in proposed_metrics_list]

    # Extract benchmark values, skipping if any AUC/PRAUC value is None (for non-probabilistic models like base SVM)
    bench_values = {metric: [m[metric] for m in bench_metrics] for metric in metrics}

    row = f"| {clf_name} |"

    for metric in metrics:
        prop_vals = np.array([m[metric] for m in proposed_metrics_list if m[metric] is not None])
        bench_vals = np.array([m for m in bench_values[metric] if m is not None])

        # Ensure we have data and the same length for paired test
        if len(prop_vals) == len(bench_vals) and len(prop_vals) >= 2:
            try:
                # Paired one-sided t-test: Proposed > Benchmark (popA > popB) -> t-test on popA - popB > 0
                # We use stats.ttest_rel(Proposed_values, Benchmark_values)
                t_stat, p_two_sided = stats.ttest_rel(prop_vals, bench_vals, alternative='greater')
                p_value = p_two_sided
            except Exception:
                p_value = 1.0  # Default to non-significant if test fails

            # Format P-value
            if p_value < 0.05:
                row += f" **{p_value:.4f}** * |"
            elif p_value < 0.10:  # Mark near-significant with *
                row += f" *{p_value:.4f}* |"
            else:
                row += f" {p_value:.4f} |"
        else:
            # Handle cases with insufficient data or N/A metrics
            row += " N/A |"

    print(row)

print("\n***Note on Statistical Power:*** With only $N=5$ repeats, the degrees of freedom ($N-1=4$) are very low.")
print(
    "While the t-test confirms statistical findings, the low sample size makes it difficult to achieve $\text{p} < 0.05$ even for meaningful differences.")
print("=" * 100)