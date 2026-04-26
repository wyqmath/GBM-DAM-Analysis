import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.metrics import roc_curve, auc
import zipfile

# ================= Configuration =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULT_DIR = os.path.join(BASE_DIR, 'results', 'step4_External_Validation')
MODEL_DIR = os.path.join(BASE_DIR, 'results', 'step3_Prognostic_Model')

# Color palette
COLOR_RISK = {'High': '#E64B35', 'Low': '#4DBBD5'}
COLOR_ROC  = {1: '#00A087', 3: '#3C5488', 5: '#F39B7F'}

os.makedirs(RESULT_DIR, exist_ok=True)

# ================= Utility Functions =================
def read_cgga_zip(zip_path):
    """Read CGGA zip file"""
    with zipfile.ZipFile(zip_path, 'r') as z:
        target = [f for f in z.namelist() if f.endswith('.txt') and not f.startswith('__MACOSX')][0]
        print(f"   Extracting: {target}")
        with z.open(target) as f:
            return pd.read_csv(f, sep='\t')

# ================= 1. Load Model Coefficients =================
print(f"Loading Model Coefficients...")
coef_path = os.path.join(MODEL_DIR, 'Final_LASSO_Coefficients.csv')
if not os.path.exists(coef_path):
    print(" Error: Coefficients file not found. Run Step 3 first.")
    exit()

coef_df = pd.read_csv(coef_path)
# Normalize column names
if 'Gene' not in coef_df.columns: coef_df.columns = ['Gene', 'Coefficients']
MODEL_COEFS = dict(zip(coef_df['Gene'], coef_df['Coefficients']))
print(f" Model: {MODEL_COEFS}")

# ================= 2. Data Loading and Cleaning =================
print("\nLoading & Cleaning CGGA Data...")

# 2.1 Expression profile
exp_path = os.path.join(DATA_DIR, 'CGGA.mRNAseq_693.RSEM-genes.20200506.txt.zip')
cgga_exp = read_cgga_zip(exp_path)
cgga_exp = cgga_exp.groupby(cgga_exp.columns[0]).mean()
cgga_exp = cgga_exp.T

# --- Log-transform if needed ---
# Check if data is already log-transformed
max_val = cgga_exp.max().max()
if max_val > 100:
    print(f"️ Detected raw values (Max={max_val:.1f}). Applying Log2(x+1) transformation...")
    cgga_exp = np.log2(cgga_exp + 1)
else:
    print(f"ℹ️ Data seems already log-transformed (Max={max_val:.1f}). Skipping Log2.")

# 2.2 Clinical data
clin_path = os.path.join(DATA_DIR, 'CGGA.mRNAseq_693_clinical.20200506.txt.zip')
cgga_clin = read_cgga_zip(clin_path)
cgga_clin.set_index('CGGA_ID', inplace=True)

# 2.3 Filter GBM patients
mask_gbm = (cgga_clin['Histology'] == 'GBM') | (cgga_clin['Grade'] == 'WHO IV')
gbm_patients = cgga_clin[mask_gbm].index
valid_patients = list(set(gbm_patients) & set(cgga_exp.index))
print(f"   Valid GBM Samples: {len(valid_patients)}")

# 2.4 Prepare survival data
final_df = pd.DataFrame(index=valid_patients)
final_df['OS.time'] = pd.to_numeric(cgga_clin.loc[valid_patients, 'OS'], errors='coerce')
final_df['OS'] = pd.to_numeric(cgga_clin.loc[valid_patients, 'Censor (alive=0; dead=1)'], errors='coerce')

# Remove invalid survival data
final_df.dropna(subset=['OS.time', 'OS'], inplace=True)
final_df = final_df[final_df['OS.time'] > 0]
final_exp = cgga_exp.loc[final_df.index]

print(f"   Final Analysis Samples: {len(final_df)}")

# ================= 3. Calculate Risk Score =================
print("\nCalculating Risk Scores...")
final_df['RiskScore'] = 0.0

for gene, coef in MODEL_COEFS.items():
    if gene in final_exp.columns:
        final_df['RiskScore'] += final_exp[gene] * coef
    else:
        print(f"️ Warning: Gene {gene} missing in CGGA. Assuming expression = 0.")

# Save results
final_df.to_csv(os.path.join(RESULT_DIR, 'CGGA_RiskScore_Result.csv'))

# ================= 4. Plotting =================
print("\nGenerating Figures...")

# Group stratification (Median Cutoff)
cutoff = final_df['RiskScore'].median()
final_df['RiskGroup'] = np.where(final_df['RiskScore'] >= cutoff, 'High', 'Low')

# Create figure
fig = plt.figure(figsize=(13, 6))
plt.style.use('default')

# --- A. KM Plot ---
ax1 = plt.subplot(1, 2, 1)
kmf = KaplanMeierFitter()
T = final_df['OS.time']
E = final_df['OS']

# Plot High group
idx_h = (final_df['RiskGroup'] == 'High')
kmf.fit(T[idx_h], event_observed=E[idx_h], label='High Risk')
kmf.plot_survival_function(ax=ax1, color=COLOR_RISK['High'], linewidth=2.5, ci_show=True, ci_alpha=0.1)

# Plot Low group
idx_l = (final_df['RiskGroup'] == 'Low')
kmf.fit(T[idx_l], event_observed=E[idx_l], label='Low Risk')
kmf.plot_survival_function(ax=ax1, color=COLOR_RISK['Low'], linewidth=2.5, ci_show=True, ci_alpha=0.1)

# Log-rank Test
p_val = logrank_test(T[idx_h], T[idx_l], event_observed_A=E[idx_h], event_observed_B=E[idx_l]).p_value

# Style KM plot
ax1.set_title(f'CGGA Validation Cohort (GBM)\nLog-rank P = {p_val:.2e}', fontsize=12, fontweight='bold')
ax1.set_xlabel('Time (Days)', fontsize=10)
ax1.set_ylabel('Survival Probability', fontsize=10)
ax1.legend(loc='lower left', frameon=False)
ax1.grid(axis='y', linestyle='--', alpha=0.3)
# Remove top/right spines
ax1.spines['right'].set_visible(False)
ax1.spines['top'].set_visible(False)

# --- B. ROC Plot ---
ax2 = plt.subplot(1, 2, 2)

# Define time points (years -> days)
years = [1, 3, 5]
valid_times = [y for y in years if (y * 365) < final_df['OS.time'].max()]

for year in valid_times:
    days = year * 365
    color = COLOR_ROC[year]
    
    # Dynamic ROC calculation (Standard Binary Approximation)
    # 1. Remove samples censored before time point
    # 2. Label: survived past time point = 0, died before = 1
    subset = final_df.copy()
    subset['target'] = np.nan
    
    # Dead before T -> 1
    subset.loc[(subset['OS'] == 1) & (subset['OS.time'] <= days), 'target'] = 1
    # Alive after T -> 0
    subset.loc[(subset['OS.time'] > days), 'target'] = 0
    
    subset = subset.dropna(subset=['target'])
    
    if len(subset) > 10:
        fpr, tpr, _ = roc_curve(subset['target'], subset['RiskScore'])
        roc_auc = auc(fpr, tpr)
        ax2.plot(fpr, tpr, color=color, linewidth=2.5, label=f'{year}-Year AUC = {roc_auc:.3f}')

# Style ROC plot
ax2.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
ax2.set_title('Time-dependent ROC', fontsize=12, fontweight='bold')
ax2.set_xlabel('False Positive Rate', fontsize=10)
ax2.set_ylabel('True Positive Rate', fontsize=10)
ax2.legend(loc='lower right', frameon=False)
ax2.grid(linestyle='--', alpha=0.3)
ax2.spines['right'].set_visible(False)
ax2.spines['top'].set_visible(False)

# Save
plt.tight_layout()
out_file = os.path.join(RESULT_DIR, 'Figure4_External_Validation.png')
plt.savefig(out_file, dpi=300, bbox_inches='tight')
print(f" Figure 4 saved to: {out_file}")
print("Step 4 Completed Successfully.")