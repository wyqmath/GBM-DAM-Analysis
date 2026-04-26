"""
14_multimodel_comparison.py
Multi-model comparison for GBM prognostic model validation.
Compares LASSO Cox (existing model) against Ridge, ElasticNet, RSF, and Stepwise Cox.
"""

import matplotlib
matplotlib.use('Agg')

import os
import warnings
import numpy as np
import pandas as pd
import zipfile
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# scikit-survival
from sksurv.util import Surv
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc

# lifelines
from lifelines import CoxPHFitter

# sklearn
from sklearn.model_selection import KFold

# ── Constants ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
N_BOOTSTRAP = 1000
RANDOM_STATE = 42
DPI = 600
RESULT_DIR = os.path.join(BASE_DIR, "results", "Multimodel_Comparison")

np.random.seed(RANDOM_STATE)

# Columns to exclude when identifying gene feature columns in the TCGA matrix
_NON_GENE_COLS = {
    "OS", "OS.time", "OS.time.year",
    "Risk_Group", "Risk_Group_Step2",
    "DAM_Score", "DAM_Score_Step2",
    "Unnamed: 0", "sample_id", "Risk_Score",
}

# Model colors
MODEL_COLORS = {
    "LASSO":      "#E64B35",
    "Ridge":      "#4DBBD5",
    "ElasticNet": "#00A087",
    "RSF":        "#3C5488",
    "Stepwise":   "#F39B7F",
}


# ── Data loading ─────────────────────────────────────────────────────────────

def load_tcga_data():
    """Load TCGA-GBM training data.

    Returns
    -------
    X : pd.DataFrame  (N × p) gene expression features
    y : structured ndarray  sksurv survival array
    gene_cols : list[str]  ordered list of gene feature names
    df_final : pd.DataFrame  full loaded dataframe
    """
    csv_path = os.path.join(
        BASE_DIR,
        "results", "step2_TCGA_Clinical",
        "TCGA_Clinical_Validation_Matrix.csv",
    )
    df = pd.read_csv(csv_path)

    # Identify gene columns: numeric columns not in the exclusion set
    gene_cols = [
        c for c in df.columns
        if c not in _NON_GENE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]

    X = df[gene_cols].copy()

    # Build sksurv Surv array: event=OS (1=dead), time=OS.time
    event = df["OS"].astype(bool).values
    time = df["OS.time"].astype(float).values
    y = Surv.from_arrays(event=event, time=time)

    df_final = df.copy()
    return X, y, gene_cols, df_final


def load_cgga_data(gene_cols):
    """Load and pre-process CGGA validation data.

    Parameters
    ----------
    gene_cols : list[str]  gene names from the TCGA training set

    Returns
    -------
    X_cgga : pd.DataFrame  (N × p) expression features aligned to gene_cols
    y_cgga : structured ndarray  sksurv survival array
    """
    expr_zip = os.path.join(
        BASE_DIR, "data",
        "CGGA.mRNAseq_693.RSEM-genes.20200506.txt.zip",
    )
    clin_zip = os.path.join(
        BASE_DIR, "data",
        "CGGA.mRNAseq_693_clinical.20200506.txt.zip",
    )

    # ── Expression ──────────────────────────────────────────────────────────
    with zipfile.ZipFile(expr_zip) as z:
        fname = z.namelist()[0]
        expr_df = pd.read_csv(z.open(fname), sep="\t", index_col="Gene_Name")

    # Transpose so rows = samples, columns = genes
    expr_df = expr_df.T  # shape: (samples × genes)

    # Log2-transform if values look like raw counts / TPM (max > 100)
    if expr_df.values.max() > 100:
        expr_df = np.log2(expr_df + 1)

    # ── Clinical ─────────────────────────────────────────────────────────────
    with zipfile.ZipFile(clin_zip) as z:
        fname = z.namelist()[0]
        clin_df = pd.read_csv(z.open(fname), sep="\t", index_col="CGGA_ID")

    # Filter to GBM: Histology contains 'GBM' OR Grade contains 'IV'
    gbm_mask = (
        clin_df["Histology"].str.contains("GBM", na=False)
        | clin_df["Grade"].str.contains("IV", na=False)
    )
    clin_gbm = clin_df[gbm_mask].copy()

    # Keep only samples present in both expression and clinical
    common_ids = expr_df.index.intersection(clin_gbm.index)
    expr_gbm = expr_df.loc[common_ids]
    clin_gbm = clin_gbm.loc[common_ids]

    # Drop rows with missing survival info
    survival_cols = ["OS", "Censor (alive=0; dead=1)"]
    valid_mask = clin_gbm[survival_cols].notna().all(axis=1)
    expr_gbm = expr_gbm.loc[valid_mask]
    clin_gbm = clin_gbm.loc[valid_mask]

    # ── Align feature columns to TCGA gene set ───────────────────────────────
    X_cgga = pd.DataFrame(index=expr_gbm.index)
    for gene in gene_cols:
        if gene in expr_gbm.columns:
            X_cgga[gene] = expr_gbm[gene].values
        else:
            X_cgga[gene] = 0.0  # fill missing gene with zero

    # ── Build sksurv Surv array ──────────────────────────────────────────────
    event = clin_gbm["Censor (alive=0; dead=1)"].astype(bool).values
    time = clin_gbm["OS"].astype(float).values

    y_cgga = np.array(
        [(e, t) for e, t in zip(event, time)],
        dtype=[("event", bool), ("time", float)],
    )

    return X_cgga, y_cgga


# ── Model training functions ──────────────────────────────────────────────────

def _cv_cindex(model_cls, model_kwargs, X, y, n_splits=5):
    """Return mean CV C-index for a CoxnetSurvivalAnalysis at a given alpha."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    X_arr = X.values if hasattr(X, "values") else X
    for train_idx, val_idx in kf.split(X_arr):
        X_tr, X_val = X_arr[train_idx], X_arr[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        m = model_cls(**model_kwargs)
        try:
            m.fit(X_tr, y_tr)
            risk = m.predict(X_val)
            event_val = y_val["event"] if y_val.dtype.names else y_val[:, 0].astype(bool)
            time_val  = y_val["time"]  if y_val.dtype.names else y_val[:, 1]
            c, _, _, _, _ = concordance_index_censored(event_val, time_val, risk)
            scores.append(c)
        except Exception:
            pass
    return float(np.mean(scores)) if scores else 0.5


def train_lasso(X, y):
    """LASSO Cox: pick smallest alpha giving 3-9 nonzero features."""
    print("  [LASSO] Fitting alpha path ...")
    model = CoxnetSurvivalAnalysis(
        l1_ratio=1.0,
        alpha_min_ratio=0.01,
        fit_baseline_model=True,
        max_iter=10000,
    )
    X_arr = X.values
    model.fit(X_arr, y)

    alphas = model.alphas_
    coef_path = model.coef_   # shape: (n_features, n_alphas)

    # Find smallest alpha (most regularized end) with 3-9 nonzero coefs
    chosen_alpha = None
    chosen_idx = None
    for i, a in enumerate(alphas):
        n_nonzero = np.sum(coef_path[:, i] != 0)
        if 3 <= n_nonzero <= 9:
            chosen_alpha = a
            chosen_idx = i
            break

    # Fallback: pick alpha closest to 5 nonzero features
    if chosen_alpha is None:
        n_nonzero_path = np.sum(coef_path != 0, axis=0)
        chosen_idx = int(np.argmin(np.abs(n_nonzero_path - 5)))
        chosen_alpha = alphas[chosen_idx]

    coefs = coef_path[:, chosen_idx]
    selected_genes = [g for g, c in zip(X.columns, coefs) if c != 0]
    n_genes = len(selected_genes)

    # Refit final model at chosen alpha
    final_model = CoxnetSurvivalAnalysis(
        l1_ratio=1.0,
        alphas=[chosen_alpha],
        fit_baseline_model=True,
        max_iter=10000,
    )
    final_model.fit(X_arr, y)

    # CV C-index estimate at chosen alpha
    cv_c = _cv_cindex(
        CoxnetSurvivalAnalysis,
        dict(l1_ratio=1.0, alphas=[chosen_alpha], max_iter=10000),
        X, y,
    )

    def predict_fn(X_new):
        Xn = X_new.values if hasattr(X_new, "values") else X_new
        return final_model.predict(Xn)

    info = {
        "model": "LASSO",
        "alpha": chosen_alpha,
        "n_genes": n_genes,
        "genes": selected_genes,
        "cv_cindex": cv_c,
    }
    print(f"    alpha={chosen_alpha:.4f}, n_genes={n_genes}, cv_C={cv_c:.3f}")
    return predict_fn, info


def train_ridge(X, y):
    """Ridge Cox: CV over alpha path to maximize C-index.

    CoxnetSurvivalAnalysis requires l1_ratio in (0, 1]; use 0.001 to approximate ridge.
    """
    print("  [Ridge] Fitting alpha path ...")
    X_arr = X.values
    L1 = 0.001  # near-ridge

    # Build alpha grid
    base = CoxnetSurvivalAnalysis(l1_ratio=L1, alpha_min_ratio=0.01, max_iter=10000)
    base.fit(X_arr, y)
    alphas = base.alphas_

    # Sample at most 20 alphas for CV speed
    step = max(1, len(alphas) // 20)
    test_alphas = alphas[::step]

    best_alpha = test_alphas[0]
    best_c = 0.0
    for a in test_alphas:
        c = _cv_cindex(
            CoxnetSurvivalAnalysis,
            dict(l1_ratio=L1, alphas=[a], max_iter=10000),
            X, y,
        )
        if c > best_c:
            best_c = c
            best_alpha = a

    final_model = CoxnetSurvivalAnalysis(
        l1_ratio=L1, alphas=[best_alpha], max_iter=10000
    )
    final_model.fit(X_arr, y)

    def predict_fn(X_new):
        Xn = X_new.values if hasattr(X_new, "values") else X_new
        return final_model.predict(Xn)

    info = {
        "model": "Ridge",
        "alpha": best_alpha,
        "n_genes": X.shape[1],
        "genes": list(X.columns),
        "cv_cindex": best_c,
    }
    print(f"    best_alpha={best_alpha:.4f}, cv_C={best_c:.3f}")
    return predict_fn, info


def train_elasticnet(X, y):
    """ElasticNet Cox: CV over alpha path."""
    print("  [ElasticNet] Fitting alpha path ...")
    X_arr = X.values

    base = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, max_iter=10000)
    base.fit(X_arr, y)
    alphas = base.alphas_

    step = max(1, len(alphas) // 20)
    test_alphas = alphas[::step]

    best_alpha = test_alphas[0]
    best_c = 0.0
    for a in test_alphas:
        c = _cv_cindex(
            CoxnetSurvivalAnalysis,
            dict(l1_ratio=0.5, alphas=[a], max_iter=10000),
            X, y,
        )
        if c > best_c:
            best_c = c
            best_alpha = a

    final_model = CoxnetSurvivalAnalysis(
        l1_ratio=0.5, alphas=[best_alpha], max_iter=10000
    )
    final_model.fit(X_arr, y)

    # Count nonzero coefs
    coefs = final_model.coef_.flatten()
    selected_genes = [g for g, c in zip(X.columns, coefs) if c != 0]

    def predict_fn(X_new):
        Xn = X_new.values if hasattr(X_new, "values") else X_new
        return final_model.predict(Xn)

    info = {
        "model": "ElasticNet",
        "alpha": best_alpha,
        "n_genes": len(selected_genes),
        "genes": selected_genes,
        "cv_cindex": best_c,
    }
    print(f"    best_alpha={best_alpha:.4f}, n_genes={len(selected_genes)}, cv_C={best_c:.3f}")
    return predict_fn, info


def train_rsf(X, y):
    """Random Survival Forest: CV over small grid."""
    print("  [RSF] Grid search with CV ...")
    X_arr = X.values

    param_grid = [
        {"n_estimators": 100, "max_depth": 3,    "min_samples_leaf": 10},
        {"n_estimators": 100, "max_depth": 5,    "min_samples_leaf": 10},
        {"n_estimators": 200, "max_depth": 3,    "min_samples_leaf": 15},
        {"n_estimators": 200, "max_depth": 5,    "min_samples_leaf": 15},
        {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 20},
    ]

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    best_params = param_grid[0]
    best_c = 0.0

    for params in param_grid:
        scores = []
        for train_idx, val_idx in kf.split(X_arr):
            X_tr, X_val = X_arr[train_idx], X_arr[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]
            m = RandomSurvivalForest(
                n_estimators=params["n_estimators"],
                max_depth=params["max_depth"],
                min_samples_leaf=params["min_samples_leaf"],
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            try:
                m.fit(X_tr, y_tr)
                risk = m.predict(X_val)
                event_val = y_val["event"]
                time_val  = y_val["time"]
                c, _, _, _, _ = concordance_index_censored(event_val, time_val, risk)
                scores.append(c)
            except Exception:
                pass
        mean_c = float(np.mean(scores)) if scores else 0.0
        print(f"    params={params}, cv_C={mean_c:.3f}")
        if mean_c > best_c:
            best_c = mean_c
            best_params = params

    # Refit on full data
    final_model = RandomSurvivalForest(
        n_estimators=best_params["n_estimators"],
        max_depth=best_params["max_depth"],
        min_samples_leaf=best_params["min_samples_leaf"],
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    final_model.fit(X_arr, y)

    def predict_fn(X_new):
        Xn = X_new.values if hasattr(X_new, "values") else X_new
        return final_model.predict(Xn)

    info = {
        "model": "RSF",
        "best_params": best_params,
        "n_genes": X.shape[1],
        "genes": list(X.columns),
        "cv_cindex": best_c,
    }
    print(f"    Best params={best_params}, cv_C={best_c:.3f}")
    return predict_fn, info


def train_stepwise(X, y):
    """Forward stepwise Cox with AIC stopping criterion (lifelines)."""
    print("  [Stepwise] Forward AIC selection ...")

    # Build a DataFrame with time/event for lifelines
    event = y["event"].astype(int)
    time  = y["time"].astype(float)

    genes = list(X.columns)
    selected = []
    remaining = list(genes)
    best_aic = np.inf

    while remaining:
        candidate_aics = {}
        for gene in remaining:
            cols = selected + [gene]
            df_fit = X[cols].copy()
            df_fit["duration"] = time
            df_fit["event"]    = event
            try:
                cph = CoxPHFitter(penalizer=0.1)
                cph.fit(df_fit, duration_col="duration", event_col="event")
                candidate_aics[gene] = cph.AIC_partial_
            except Exception:
                candidate_aics[gene] = np.inf

        best_gene = min(candidate_aics, key=candidate_aics.get)
        best_new_aic = candidate_aics[best_gene]

        if best_new_aic < best_aic:
            best_aic = best_new_aic
            selected.append(best_gene)
            remaining.remove(best_gene)
            print(f"    Added '{best_gene}', AIC={best_aic:.2f}, n_selected={len(selected)}")
        else:
            break  # no improvement

    if not selected:
        # Fallback: use first gene
        selected = [genes[0]]

    # Fit final model on selected genes
    df_final = X[selected].copy()
    df_final["duration"] = time
    df_final["event"]    = event
    final_cph = CoxPHFitter(penalizer=0.1)
    final_cph.fit(df_final, duration_col="duration", event_col="event")
    coefs = final_cph.params_[selected].values

    # CV C-index using linear combination
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    X_arr = X[selected].values
    cv_scores = []
    for train_idx, val_idx in kf.split(X_arr):
        X_tr_s, X_val_s = X_arr[train_idx], X_arr[val_idx]
        y_tr_s, y_val_s = y[train_idx], y[val_idx]
        df_cv = pd.DataFrame(X_tr_s, columns=selected)
        df_cv["duration"] = y_tr_s["time"]
        df_cv["event"]    = y_tr_s["event"].astype(int)
        try:
            cph_cv = CoxPHFitter(penalizer=0.1)
            cph_cv.fit(df_cv, duration_col="duration", event_col="event")
            coefs_cv = cph_cv.params_[selected].values
            risk = X_val_s @ coefs_cv
            c, _, _, _, _ = concordance_index_censored(
                y_val_s["event"], y_val_s["time"], risk
            )
            cv_scores.append(c)
        except Exception:
            pass
    cv_c = float(np.mean(cv_scores)) if cv_scores else 0.5

    def predict_fn(X_new):
        Xn = X_new[selected].values if hasattr(X_new, "values") else X_new
        return Xn @ coefs

    info = {
        "model": "Stepwise",
        "n_genes": len(selected),
        "genes": selected,
        "aic": best_aic,
        "cv_cindex": cv_c,
    }
    print(f"    Selected {len(selected)} genes, AIC={best_aic:.2f}, cv_C={cv_c:.3f}")
    return predict_fn, info


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_cindex_bootstrap(y, risk_scores, n_boot=N_BOOTSTRAP):
    """C-index with 1000-bootstrap 95% CI.

    Returns (c_point, ci_lo, ci_hi).
    """
    event = y["event"].astype(bool)
    time  = y["time"].astype(float)
    risk  = np.asarray(risk_scores, dtype=float)

    c_point, _, _, _, _ = concordance_index_censored(event, time, risk)

    rng = np.random.RandomState(RANDOM_STATE)
    boot_cs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        ev_b = event[idx]
        ti_b = time[idx]
        ri_b = risk[idx]
        if ev_b.sum() < 2:
            continue
        try:
            c_b, _, _, _, _ = concordance_index_censored(ev_b, ti_b, ri_b)
            boot_cs.append(c_b)
        except Exception:
            pass

    ci_lo = float(np.percentile(boot_cs, 2.5))  if boot_cs else c_point
    ci_hi = float(np.percentile(boot_cs, 97.5)) if boot_cs else c_point
    return float(c_point), ci_lo, ci_hi


def compute_td_auc(y_train, y_test, risk_scores, timepoints_years=None):
    """Time-dependent AUC at 1, 3, 5 years.

    Returns dict like {'AUC_1yr': 0.65, 'AUC_3yr': 0.70, 'AUC_5yr': 0.75}.
    """
    if timepoints_years is None:
        timepoints_years = [1, 3, 5]

    # CGGA OS is in days; TCGA OS.time is in days too
    # Detect units: if max time < 100, assume years; else days
    max_time_test = y_test["time"].max()
    if max_time_test > 100:
        # times are in days — convert years to days
        timepoints = [t * 365.25 for t in timepoints_years]
    else:
        timepoints = list(timepoints_years)

    max_test_time = y_test["time"].max()

    result = {}
    for tp, label_yr in zip(timepoints, timepoints_years):
        key = f"AUC_{label_yr}yr"
        # Skip if timepoint exceeds max follow-up
        if tp >= max_test_time:
            result[key] = np.nan
            continue
        try:
            auc_arr, mean_auc = cumulative_dynamic_auc(y_train, y_test, risk_scores, [tp])
            # auc_arr shape (1,); mean_auc is scalar — use auc_arr[0]
            result[key] = float(auc_arr[0])
        except Exception:
            result[key] = np.nan
    return result


def evaluate_all_models(models, X_tcga, y_tcga, X_cgga, y_cgga):
    """Evaluate all models on TCGA and CGGA.

    Parameters
    ----------
    models : dict  {name: (predict_fn, info_dict)}
    X_tcga, y_tcga : TCGA features and survival
    X_cgga, y_cgga : CGGA features and survival

    Returns
    -------
    pd.DataFrame  results with C-index and AUC columns
    """
    rows = []
    for name, (predict_fn, info) in models.items():
        print(f"  Evaluating {name} ...")

        # TCGA
        risk_tcga = predict_fn(X_tcga)
        c_tcga, ci_lo_tcga, ci_hi_tcga = compute_cindex_bootstrap(y_tcga, risk_tcga)
        auc_tcga = compute_td_auc(y_tcga, y_tcga, risk_tcga)

        # CGGA — train set is TCGA for AUC reference distribution
        # Convert y_tcga to same structured dtype as y_cgga for compatibility
        y_tcga_ref = np.array(
            [(bool(e), float(t)) for e, t in zip(y_tcga["event"], y_tcga["time"])],
            dtype=[("event", bool), ("time", float)],
        )
        risk_cgga = predict_fn(X_cgga)
        c_cgga, ci_lo_cgga, ci_hi_cgga = compute_cindex_bootstrap(y_cgga, risk_cgga)
        auc_cgga = compute_td_auc(y_tcga_ref, y_cgga, risk_cgga)

        row = {
            "Model": name,
            "N_genes": info.get("n_genes", "N/A"),
            "CV_Cindex": round(info.get("cv_cindex", np.nan), 3),
            # TCGA
            "TCGA_Cindex": round(c_tcga, 3),
            "TCGA_CI_lo":  round(ci_lo_tcga, 3),
            "TCGA_CI_hi":  round(ci_hi_tcga, 3),
            "TCGA_AUC_1yr": round(auc_tcga.get("AUC_1yr", np.nan), 3),
            "TCGA_AUC_3yr": round(auc_tcga.get("AUC_3yr", np.nan), 3),
            "TCGA_AUC_5yr": round(auc_tcga.get("AUC_5yr", np.nan), 3),
            # CGGA
            "CGGA_Cindex": round(c_cgga, 3),
            "CGGA_CI_lo":  round(ci_lo_cgga, 3),
            "CGGA_CI_hi":  round(ci_hi_cgga, 3),
            "CGGA_AUC_1yr": round(auc_cgga.get("AUC_1yr", np.nan), 3),
            "CGGA_AUC_3yr": round(auc_cgga.get("AUC_3yr", np.nan), 3),
            "CGGA_AUC_5yr": round(auc_cgga.get("AUC_5yr", np.nan), 3),
        }
        rows.append(row)
        print(
            f"    TCGA C={c_tcga:.3f} [{ci_lo_tcga:.3f}-{ci_hi_tcga:.3f}]  "
            f"CGGA C={c_cgga:.3f} [{ci_lo_cgga:.3f}-{ci_hi_cgga:.3f}]"
        )

    return pd.DataFrame(rows)


# ── Visualization ─────────────────────────────────────────────────────────────

def plot_comparison(results_df, ax_cindex, ax_auc):
    """Grouped bar chart comparing models on C-index and 3-year AUC."""
    model_names = results_df["Model"].tolist()
    n_models = len(model_names)
    x = np.arange(n_models)
    bar_w = 0.35

    # ── C-index panel ────────────────────────────────────────────────────────
    for i, row in results_df.iterrows():
        name  = row["Model"]
        color = MODEL_COLORS.get(name, "#888888")
        xi    = i

        # TCGA solid bar
        c_tcga  = row["TCGA_Cindex"]
        lo_tcga = c_tcga - row["TCGA_CI_lo"]
        hi_tcga = row["TCGA_CI_hi"] - c_tcga
        ax_cindex.bar(
            xi - bar_w / 2, c_tcga, bar_w,
            color=color, alpha=0.9,
            yerr=[[lo_tcga], [hi_tcga]], capsize=3,
        )
        ax_cindex.text(
            xi - bar_w / 2, c_tcga + hi_tcga + 0.005,
            f"{c_tcga:.3f}", ha="center", va="bottom", fontsize=6,
        )

        # CGGA hatched bar
        c_cgga  = row["CGGA_Cindex"]
        lo_cgga = c_cgga - row["CGGA_CI_lo"]
        hi_cgga = row["CGGA_CI_hi"] - c_cgga
        ax_cindex.bar(
            xi + bar_w / 2, c_cgga, bar_w,
            color=color, alpha=0.5, hatch="//",
            yerr=[[lo_cgga], [hi_cgga]], capsize=3,
        )
        ax_cindex.text(
            xi + bar_w / 2, c_cgga + hi_cgga + 0.005,
            f"{c_cgga:.3f}", ha="center", va="bottom", fontsize=6,
        )

    ax_cindex.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Baseline 0.5")
    ax_cindex.set_xticks(x)
    ax_cindex.set_xticklabels(model_names, rotation=30, ha="right", fontsize=8)
    ax_cindex.set_ylabel("C-index", fontsize=9)
    ax_cindex.set_title("C-index Comparison", fontsize=10)
    ax_cindex.set_ylim(0.4, 1.0)

    # Legend patches
    import matplotlib.patches as mpatches
    tcga_patch = mpatches.Patch(color="gray", alpha=0.9, label="TCGA (solid)")
    cgga_patch = mpatches.Patch(color="gray", alpha=0.5, hatch="//", label="CGGA (hatched)")
    ax_cindex.legend(handles=[tcga_patch, cgga_patch], fontsize=7, loc="upper right")

    # ── 3-year AUC panel ─────────────────────────────────────────────────────
    for i, row in results_df.iterrows():
        name  = row["Model"]
        color = MODEL_COLORS.get(name, "#888888")
        xi    = i

        auc_tcga = row["TCGA_AUC_3yr"]
        auc_cgga = row["CGGA_AUC_3yr"]

        if not np.isnan(auc_tcga):
            ax_auc.bar(xi - bar_w / 2, auc_tcga, bar_w, color=color, alpha=0.9)
            ax_auc.text(
                xi - bar_w / 2, auc_tcga + 0.005,
                f"{auc_tcga:.3f}", ha="center", va="bottom", fontsize=6,
            )
        if not np.isnan(auc_cgga):
            ax_auc.bar(xi + bar_w / 2, auc_cgga, bar_w, color=color, alpha=0.5, hatch="//")
            ax_auc.text(
                xi + bar_w / 2, auc_cgga + 0.005,
                f"{auc_cgga:.3f}", ha="center", va="bottom", fontsize=6,
            )

    ax_auc.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Baseline 0.5")
    ax_auc.set_xticks(x)
    ax_auc.set_xticklabels(model_names, rotation=30, ha="right", fontsize=8)
    ax_auc.set_ylabel("3-year AUC", fontsize=9)
    ax_auc.set_title("3-year Time-Dependent AUC", fontsize=10)
    ax_auc.set_ylim(0.4, 1.0)
    ax_auc.legend(handles=[tcga_patch, cgga_patch], fontsize=7, loc="upper right")


# ── Main block ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(RESULT_DIR, exist_ok=True)

    # 1. Load data
    print("=" * 60)
    print("Loading TCGA data ...")
    X_tcga, y_tcga, gene_cols, df_tcga = load_tcga_data()
    print(f"  TCGA  shape : {X_tcga.shape}  (N={X_tcga.shape[0]}, genes={X_tcga.shape[1]})")

    print("\nLoading CGGA data ...")
    X_cgga, y_cgga = load_cgga_data(gene_cols)
    print(f"  CGGA  shape : {X_cgga.shape}  (N={X_cgga.shape[0]}, genes={X_cgga.shape[1]})")

    # 2. Train all 5 models
    print("\n" + "=" * 60)
    print("Training models ...")
    models = {}

    print("\n[1/5] LASSO Cox")
    fn, info = train_lasso(X_tcga, y_tcga)
    models["LASSO"] = (fn, info)

    print("\n[2/5] Ridge Cox")
    fn, info = train_ridge(X_tcga, y_tcga)
    models["Ridge"] = (fn, info)

    print("\n[3/5] ElasticNet Cox")
    fn, info = train_elasticnet(X_tcga, y_tcga)
    models["ElasticNet"] = (fn, info)

    print("\n[4/5] Random Survival Forest")
    fn, info = train_rsf(X_tcga, y_tcga)
    models["RSF"] = (fn, info)

    print("\n[5/5] Stepwise Cox")
    fn, info = train_stepwise(X_tcga, y_tcga)
    models["Stepwise"] = (fn, info)

    # 3. Evaluate all models
    print("\n" + "=" * 60)
    print("Evaluating models (bootstrap C-index + time-dep AUC) ...")
    results_df = evaluate_all_models(models, X_tcga, y_tcga, X_cgga, y_cgga)

    # 4. Save TableS4
    table_path = os.path.join(RESULT_DIR, "TableS4_Model_Comparison.csv")
    results_df.to_csv(table_path, index=False)
    print(f"\nSaved: {table_path}")

    # 5. Save FigS6
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    plot_comparison(results_df, ax1, ax2)
    plt.tight_layout()
    fig_path = os.path.join(RESULT_DIR, "FigS6_Model_Comparison.png")
    fig.savefig(fig_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig_path}")

    # 6. Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    summary_cols = [
        "Model", "N_genes", "CV_Cindex",
        "TCGA_Cindex", "TCGA_CI_lo", "TCGA_CI_hi",
        "CGGA_Cindex", "CGGA_CI_lo", "CGGA_CI_hi",
        "TCGA_AUC_3yr", "CGGA_AUC_3yr",
    ]
    print(results_df[summary_cols].to_string(index=False))
    print("\nDone.")
