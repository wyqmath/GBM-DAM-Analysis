import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter
import zipfile
import warnings
warnings.filterwarnings("ignore")

# ================= Configuration =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULT_DIR = os.path.join(BASE_DIR, 'results', 'step4_External_Validation')
RISK_FILE = os.path.join(RESULT_DIR, 'CGGA_RiskScore_Result.csv')
CLIN_ZIP = os.path.join(DATA_DIR, 'CGGA.mRNAseq_693_clinical.20200506.txt.zip')

# ================= 1. Data Preparation =================
print(">>> Loading Data...")
df_risk = pd.read_csv(RISK_FILE, index_col=0)

with zipfile.ZipFile(CLIN_ZIP, 'r') as z:
    target = [f for f in z.namelist() if 'clinical' in f and not f.startswith('__')][0]
    with z.open(target) as f:
        clin_full = pd.read_csv(f, sep='\t', index_col='CGGA_ID')

# Merge all raw data (no dropping)
cols_needed = ['Age', 'IDH_mutation_status', 'MGMTp_methylation_status']
common_samples = df_risk.index.intersection(clin_full.index)
# Merge only, do not dropna here
data = pd.concat([df_risk.loc[common_samples, ['OS', 'OS.time', 'RiskScore']], 
                  clin_full.loc[common_samples, cols_needed]], axis=1)

print(f"   Total available samples: {len(data)}")

# ================= 2. Per-variable Cleaning =================
# Process each column independently for regression
# So that RiskScore is not affected by MGMT missingness

# IDH cleaning
data['IDH'] = np.nan
data.loc[data['IDH_mutation_status'].astype(str).str.contains('Wildtype', case=False, na=False), 'IDH'] = 0
data.loc[data['IDH_mutation_status'].astype(str).str.contains('Mutant', case=False, na=False), 'IDH'] = 1

# MGMT cleaning
data['MGMT'] = np.nan
mask_neg = data['MGMTp_methylation_status'].astype(str).str.contains(r'un-|Un', regex=True, case=False, na=False)
data.loc[mask_neg, 'MGMT'] = 0
mask_pos = data['MGMTp_methylation_status'].astype(str).str.contains('methylated', case=False, na=False)
data.loc[mask_pos & (~mask_neg), 'MGMT'] = 1

# Age cleaning
data['Age'] = pd.to_numeric(data['Age'], errors='coerce')

# ================= 3. Univariate Cox (maximizing sample size) =================
print("\n>>> Running Independent Univariate Cox Loop...")
results = []
variables = ['RiskScore', 'Age', 'IDH', 'MGMT']

for var in variables:
    # Extract subset per variable, dropna independently
    subset = data[['OS', 'OS.time', var]].dropna()
    n_samples = len(subset)
    
    print(f"   Fitting {var} (N={n_samples})...")
    
    cph = CoxPHFitter()
    try:
        cph.fit(subset, duration_col='OS.time', event_col='OS')
        
        # Extract results
        row = cph.summary.loc[var]
        res = {
            'Variable': var,
            'HR': np.exp(row['coef']),
            'Lower_CI': np.exp(row['coef'] - 1.96 * row['se(coef)']),
            'Upper_CI': np.exp(row['coef'] + 1.96 * row['se(coef)']),
            'P': row['p'],
            'N': n_samples
        }
        results.append(res)
    except Exception as e:
        print(f"   Error fitting {var}: {e}")

res_df = pd.DataFrame(results).set_index('Variable')
print("-" * 60)
print(res_df)
print("-" * 60)

# ================= 4. Plotting =================
print("\n>>> Plotting Figure 4C (Fixed)...")
plt.figure(figsize=(11, 6))
plt.style.use('default')

vars_to_plot = res_df.index[::-1]
hr = res_df.loc[vars_to_plot, 'HR']
lower = res_df.loc[vars_to_plot, 'Lower_CI']
upper = res_df.loc[vars_to_plot, 'Upper_CI']
p_values = res_df.loc[vars_to_plot, 'P']
samples = res_df.loc[vars_to_plot, 'N']

y_pos = np.arange(len(vars_to_plot))

plt.errorbar(hr, y_pos, xerr=[hr - lower, upper - hr], fmt='s', color='black', 
             ecolor='gray', elinewidth=2, capsize=4, markersize=8)

plt.axvline(x=1, color='#E64B35', linestyle='--', linewidth=1.5)

# Adjust Y-axis labels
plt.yticks(y_pos, vars_to_plot, fontsize=12)
plt.xlabel("Hazard Ratio (95% CI)", fontsize=12)
plt.title("Univariate Cox Analysis (CGGA Validation)", fontsize=14, fontweight='bold')

# Add detailed text
for i, y in enumerate(y_pos):
    p = p_values.iloc[i]
    n = int(samples.iloc[i])
    p_text = "P < 0.001" if p < 0.001 else f"P = {p:.3f}"
    # Show N to demonstrate maximum sample usage
    text = f"HR={hr.iloc[i]:.2f} ({p_text}, N={n})"
    plt.text(upper.iloc[i] * 1.1, y, text, va='center', fontsize=10, color='#3C5488')

plt.xscale('log')
# Dynamically adjust x limit to prevent text clipping
plt.xlim(right=max(upper)*5) 
plt.grid(axis='x', which='both', linestyle='--', alpha=0.3)
plt.tight_layout()

out_file = os.path.join(RESULT_DIR, 'Figure4C_Univariate_Forest_Fixed.png')
plt.savefig(out_file, dpi=300)
print(f" Fixed Figure 4C saved to: {out_file}")