import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.model_selection import GridSearchCV, KFold

INPUT_FILE = './results/step2_TCGA_Clinical/TCGA_Clinical_Validation_Matrix.csv'
OUTPUT_DIR = './results/step3_Prognostic_Model'
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.style.use('default')
sns.set_context("paper", font_scale=1.2)

df = pd.read_csv(INPUT_FILE)

exclude_cols = [
    'OS', 'OS.time', 'OS.time.year', 'Risk_Group', 'Risk_Group_Step2',
    'DAM_Score', 'DAM_Score_Step2', 'Unnamed: 0', 'sample_id'
]

df_numeric = df.select_dtypes(include=[np.number])
drop_target = [c for c in exclude_cols if c in df_numeric.columns]
X = df_numeric.drop(columns=drop_target)
X = X.dropna()
df_final = df.loc[X.index].copy()
y = Surv.from_dataframe('OS', 'OS.time', df_final)

# ===== LASSO Path & Cross-Validation =====
lasso_cox = CoxnetSurvivalAnalysis(l1_ratio=1.0, alpha_min_ratio=0.01, fit_baseline_model=True)
lasso_cox.fit(X, y)

coefficients = pd.DataFrame(lasso_cox.coef_, index=X.columns, columns=lasso_cox.alphas_)
n_features = (coefficients != 0).sum()

# Filter out overly large alpha values that zero all coefficients
nonzero_mask = n_features > 0
valid_alphas = [a for a in lasso_cox.alphas_ if nonzero_mask.loc[a]]

cv = KFold(n_splits=5, shuffle=True, random_state=42)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    gcv = GridSearchCV(
        CoxnetSurvivalAnalysis(l1_ratio=1.0),
        param_grid={"alphas": [[v] for v in valid_alphas]},
        cv=cv,
        n_jobs=4,
        scoring=None,
    )
    gcv.fit(X, y)

cv_results = pd.DataFrame(gcv.cv_results_)
mean_scores = cv_results["mean_test_score"]
std_scores = cv_results["std_test_score"]

# ===== Best Model Selection =====
best_alpha = None
target_range = range(3, 10)
for alpha in n_features.index:
    count = n_features.loc[alpha]
    if count in target_range:
        best_alpha = alpha
        break

if best_alpha is None:
    best_idx = np.abs(n_features.values - 5).argmin()
    best_alpha = n_features.index[best_idx]

final_coefs = coefficients.loc[:, best_alpha]
selected_genes = final_coefs[final_coefs != 0]
selected_genes.to_csv(f'{OUTPUT_DIR}/Final_LASSO_Coefficients.csv')

# ===== Risk Score =====
risk_scores = lasso_cox.predict(X, alpha=best_alpha)
df_final['Risk_Score'] = risk_scores
cutoff = np.median(risk_scores)
df_final['Risk_Group'] = df_final['Risk_Score'].apply(lambda x: 'High' if x > cutoff else 'Low')
df_final.to_csv(f'{OUTPUT_DIR}/TCGA_RiskScore_Result.csv', index=False)

model_title = ' + '.join(selected_genes.index)

# ===== Generate four separate figures =====

# --- Figure 1: LASSO Coefficient Path ---
fig1, ax1 = plt.subplots(figsize=(8, 6))
plot_genes = selected_genes.index
for gene in X.columns:
    if gene in plot_genes:
        ax1.plot(lasso_cox.alphas_, coefficients.loc[gene], label=gene, linewidth=2)
    else:
        ax1.plot(lasso_cox.alphas_, coefficients.loc[gene], color='grey', alpha=0.1)
ax1.set_xscale("log")
ax1.set_xlabel("Alpha (Log Scale)")
ax1.set_ylabel("Coefficients")
ax1.set_title(f"LASSO Coefficient Path\n({model_title})")
ax1.axvline(best_alpha, linestyle='--', color='k', label='Selected Lambda')
ax1.legend(loc='upper right', fontsize='small')

ax1_twin = ax1.twinx()
ax1_twin.plot(valid_alphas, mean_scores, 'k:', linewidth=2, label='C-index (CV)')
ax1_twin.set_ylabel("C-index (Cross Validation)")

fig1.tight_layout()
fig1.savefig(f'{OUTPUT_DIR}/Figure3A_LASSO_Path.png', dpi=300)
plt.close(fig1)

# --- Figure 2: Risk Score Distribution ---
# Reduce visual clutter from death status markers
fig2, ax2 = plt.subplots(figsize=(8, 6))
df_sorted = df_final.sort_values('Risk_Score').reset_index(drop=True)
x = np.arange(len(df_sorted))
colors_risk = df_sorted['Risk_Group'].map({'High': '#E64B35', 'Low': '#4DBBD5'})
ax2.scatter(x, df_sorted['Risk_Score'], c=colors_risk, s=15, alpha=0.8, zorder=2)
ax2.axhline(cutoff, linestyle='--', color='k', label='Median Cutoff')

dead_idx = df_sorted[df_sorted['OS'] == 1].index
ax2.scatter(dead_idx, df_sorted.loc[dead_idx, 'Risk_Score'],
            marker='x', color='black', s=15, alpha=0.4, linewidths=0.8, label='Dead Status', zorder=3)

ax2.set_title(f"Risk Score Distribution\n({model_title})")
ax2.set_xlabel("Patients (Ranked by Risk Score)")
ax2.set_ylabel("Risk Score")
ax2.legend(loc='upper left')
fig2.tight_layout()
fig2.savefig(f'{OUTPUT_DIR}/Figure3B_RiskScore.png', dpi=300)
plt.close(fig2)

# --- Figure 3: KM Survival Curve ---
# Place Log-rank P at top
fig3, ax3 = plt.subplots(figsize=(8, 6))
kmf = KaplanMeierFitter()
T = df_final['OS.time'] / 365
E = df_final['OS']

idx_high = df_final['Risk_Group'] == 'High'
kmf.fit(T[idx_high], event_observed=E[idx_high], label="High Risk")
kmf.plot_survival_function(ax=ax3, color='#E64B35', linewidth=2)

idx_low = df_final['Risk_Group'] == 'Low'
kmf.fit(T[idx_low], event_observed=E[idx_low], label="Low Risk")
kmf.plot_survival_function(ax=ax3, color='#4DBBD5', linewidth=2)

p_val = logrank_test(T[idx_high], T[idx_low], event_observed_A=E[idx_high], event_observed_B=E[idx_low]).p_value
ax3.text(0.35, 0.95, f"Log-rank P = {p_val:.4e}", transform=ax3.transAxes,
         fontsize=12, fontweight='bold', verticalalignment='top')
ax3.set_title(f"Kaplan-Meier Survival Analysis\n({model_title})")
ax3.set_xlabel("Time (Years)")
ax3.set_ylabel("Survival Probability")
fig3.tight_layout()
fig3.savefig(f'{OUTPUT_DIR}/Figure3C_KM.png', dpi=300)
plt.close(fig3)

# --- Figure 4: Time-dependent ROC ---
# Plot time-dependent ROC curves
fig4, ax4 = plt.subplots(figsize=(8, 6))
times = np.array([1, 3, 5]) * 365
valid_times = np.array([t for t in times if t < df_final['OS.time'].max() and t > df_final['OS.time'].min()])

if len(valid_times) > 0:
    from sksurv.nonparametric import kaplan_meier_estimator
    from sklearn.metrics import roc_curve

    aucs, mean_auc = cumulative_dynamic_auc(y, y, risk_scores, valid_times)
    colors = ['#00A087', '#3C5488', '#F39B7F']
    labels_year = [int(t / 365) for t in valid_times]

    for i, t in enumerate(valid_times):
        binary_outcome = ((df_final['OS'] == 1) & (df_final['OS.time'] <= t)).astype(int)
        fpr, tpr, _ = roc_curve(binary_outcome, risk_scores)
        ax4.plot(fpr, tpr, color=colors[i], linewidth=2, label=f"{labels_year[i]}-Year (AUC={aucs[i]:.3f})")

    ax4.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    ax4.legend(loc="lower right", fontsize=11)
    ax4.set_title(f"Time-dependent ROC Performance\n({model_title})")
    ax4.set_xlabel("False Positive Rate")
    ax4.set_ylabel("True Positive Rate")
    ax4.set_xlim([0, 1])
    ax4.set_ylim([0, 1])
else:
    ax4.text(0.5, 0.5, "Insufficient Follow-up for ROC", ha='center')

fig4.tight_layout()
fig4.savefig(f'{OUTPUT_DIR}/Figure3D_ROC.png', dpi=300)
plt.close(fig4)