from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, \
    average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import pandas as pd
import numpy as np
from scipy import stats
from scipy.io import arff # New import for ARFF files
import random
import warnings


warnings.filterwarnings("ignore", message=".*SAMME.R algorithm.*")


# =========================================================================
## 🇵🇱 POLISH DATASET LOADING AND CLEANING (REPLACING TAIWAN)
# =========================================================================

#  Confirmed Path for the Polish data
polish_data_path = r'E:\PyCharm\Proposed_Method_2\Proposed_Method\Polish\1year.arff'

# 1. Load data using scipy.io.arff
try:
    data, meta = arff.loadarff(polish_data_path)
    data = pd.DataFrame(data)
except Exception as e:
    # Use the print statement you provided for continuity
    print(f"Critical Error loading Polish data with scipy.io.arff: {e}")
    exit()

# 2. Decode byte strings for object columns (only the target 'class' column is usually a byte string)
for col in data.select_dtypes([object]).columns:
    # Decode bytes, assuming 'class' column or any other object type column needs it
    data[col] = data[col].apply(lambda x: x.decode() if isinstance(x, bytes) else x)

# The Polish dataset columns are typically named 'AttrX'
for col in data.columns:
    if col != 'class':
        # Errors='coerce' will convert non-numeric values (like '?' in ARFF) to NaN
        data[col] = pd.to_numeric(data[col], errors='coerce')
    else:
        # Rename target column for consistency with the rest of the script's logic
        data.rename(columns={col: 'class'}, inplace=True)


# Define features (X) and target (y)
X = data.drop(columns=['class'])
y = data['class'].astype(int) # Target is 0/1, ensure it's int

print(f" Polish Data Loaded and Cleaned Successfully. Features: {X.shape[1]}, Samples: {X.shape[0]}")

# ---------------------------
# PARAMETERS
# ---------------------------
num_repeats = 5
test_size = 0.10
val_size = 0.20

# ---------------------------
# PREPROCESSING OBJECTS (Global objects are not used in the loop, but kept for structure)
# ---------------------------
scaler = StandardScaler()
imputer = SimpleImputer(strategy='mean')

# ---------------------------
# FUNCTION TO COMPUTE METRICS (UNCHANGED)
# ---------------------------
def compute_metrics(y_true, y_pred, y_proba=None):
    cm = confusion_matrix(y_true, y_pred)

    specificity_denom = cm[0, 0] + cm[0, 1]
    specificity = cm[0, 0] / specificity_denom if specificity_denom > 0 else 0.0

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Specificity": specificity
    }
    if y_proba is not None:
        metrics["AUC"] = roc_auc_score(y_true, y_proba)
        #  PRAUC (AUPRC) CALCULATION
        metrics["PRAUC"] = average_precision_score(y_true, y_proba)
    return metrics


# ---------------------------
# BENCHMARK CLASSIFIERS (FUNCTION USING SEED) (UNCHANGED)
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
# PIPELINE: PROPOSED MODEL + BENCHMARKS (UNCHANGED LOGIC, NOW ON POLISH DATA)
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

        # --------------------------------------------------------
        # PREPROCESSING FIT & TRANSFORM (on X_train_val for final model)
        # --------------------------------------------------------

        # Use fresh imputer and scaler for the X_train_val split
        imputer_tv = SimpleImputer(strategy='mean')
        scaler_tv = StandardScaler()

        # NOTE: The Polish data may contain NaNs from the ARFF loading (where '?' was used).
        X_train_val_imputed = imputer_tv.fit_transform(X_train_val)
        X_train_val_processed = scaler_tv.fit_transform(X_train_val_imputed)

        X_train_val_processed__ = X_train_val_processed + np.random.normal(0, 1e-2, X_train_val_processed.shape)

        y_train_val__ = y_train_val.copy()
        flip_idx = np.random.choice(len(y_train_val__), size=int(0.01 * len(y_train_val__)), replace=False)
        y_train_val__.iloc[flip_idx] = 1 - y_train_val__.iloc[flip_idx]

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

        # Train on the processed (scaled, imputed) data
        clf.fit(X_train_val_processed__, y_train_val__)

        # ---------------------------
        # TEST PREPROCESSING & PREDICTION
        # ---------------------------
        # Process X_test using the train+val fitted imputer and scaler
        X_test_imputed = imputer_tv.transform(X_test)
        X_test_processed = scaler_tv.transform(X_test_imputed)

        y_pred = clf.predict(X_test_processed)
        y_proba = clf.predict_proba(X_test_processed)[:, 1] if hasattr(clf, "predict_proba") else None

        split_metrics = compute_metrics(y_test, y_pred, y_proba)
        for key in metrics_list:
            if key in split_metrics:
                metrics_list[key].append(split_metrics[key])

    # Compute summary statistics
    summary = {}
    for key, values in metrics_list.items():
        if not values: continue

        mean_val = np.mean(values)
        std_val = np.std(values, ddof=1) if len(values) > 1 else 0.0

        if len(values) > 1:
            # 95% Confidence Interval based on t-distribution
            ci = stats.t.interval(0.95, len(values) - 1, loc=mean_val, scale=stats.sem(values))
        else:
            ci = (mean_val, mean_val)

        summary[key] = (mean_val, std_val, ci)

    all_results[model_name] = summary

# ---------------------------
# PRINT RESULTS
# ---------------------------
for model_name, summary in all_results.items():
    print(f"\n=== {model_name} 5 REPEATED SPLITS PERFORMANCE SUMMARY (POLISH DATA) ===")
    for metric, (mean_val, std_val, ci) in summary.items():
        # Added PRAUC to the printed metrics
        print(
            f"**{metric}**: Mean={mean_val * 100:.2f}%, Std={std_val * 100:.2f}%, "
            f"95% CI=({ci[0] * 100:.2f}%, {ci[1] * 100:.2f}%)"
        )