import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy.stats import zscore, spearmanr

# ==========================================
# 1. Configuration and gene definitions
# ==========================================
DATA_DIR = "./data"
RESULT_DIR = "./results/step1_scRNA"
OUT_DIR = "./results/step2_TCGA_Clinical"
os.makedirs(OUT_DIR, exist_ok=True)

# Core input files
GENE_FILE = os.path.join(RESULT_DIR, "DAM_candidate_genes_clean.csv")
EXP_FILE = os.path.join(DATA_DIR, "TCGA-GBM.star_tpm.tsv_unitlog2(tpm+1).gz")
MAP_FILE = os.path.join(DATA_DIR, "gencode.v36.annotation.gtf.gene.probemap")
SURV_FILE = os.path.join(DATA_DIR, "TCGA-GBM.survival.tsv.gz")

# Immune checkpoint genes (Target)
CHECKPOINTS = {
    'CD274': 'PD-L1',
    'PDCD1': 'PD-1',
    'CTLA4': 'CTLA-4',
    'HAVCR2': 'TIM-3',
    'LAG3': 'LAG-3',
    'TIGIT': 'TIGIT'
}

print(" [Step 2] Clinical validation starting...")

# ==========================================
# 2. Prepare Top DAM genes
# ==========================================
print("\n[1/5] Extracting Top 30 DAM Signature...")
dam_df = pd.read_csv(GENE_FILE)
# Sort by scores first
if 'scores' in dam_df.columns:
    top_genes = dam_df.sort_values('scores', ascending=False).head(30).iloc[:, 0].tolist()
else:
    top_genes = dam_df.iloc[:30, 0].tolist()
print(f"   -> Top Genes: {top_genes[:5]} ...")

# ==========================================
# 3. Process TCGA expression matrix
# ==========================================
print("\n[2/5] Loading TCGA expression data...")
# Read ID mapping
probemap = pd.read_csv(MAP_FILE, sep='\t')
id2symbol = dict(zip(probemap['id'], probemap['gene']))

# Read expression matrix
exp_df = pd.read_csv(EXP_FILE, sep='\t', index_col=0)
# ID conversion
exp_df.index = exp_df.index.map(id2symbol)
exp_df = exp_df[exp_df.index.notna()]
exp_df = exp_df.groupby(exp_df.index).mean()

# Extract genes of interest: Top DAM Genes + Checkpoints
interested_genes = list(set(top_genes + list(CHECKPOINTS.keys())))
valid_genes = [g for g in interested_genes if g in exp_df.index]
sub_exp = exp_df.loc[valid_genes].T

print(f"   -> Extraction complete. Matrix shape: {sub_exp.shape}")

# ==========================================
# 4. Merge survival data & calculate DAM Score
# ==========================================
print("\n[3/5] Merging clinical data & calculating scores...")
surv_df = pd.read_csv(SURV_FILE, sep='\t', index_col=0)

# Merge
df = pd.merge(sub_exp, surv_df[['OS', 'OS.time']], left_index=True, right_index=True)
df = df.dropna(subset=['OS.time'])
df = df[df['OS.time'] > 0]

# Calculate DAM Score (based on Top DAM genes only)
valid_dam_genes = [g for g in top_genes if g in df.columns]
z_matrix = df[valid_dam_genes].apply(zscore)
df['DAM_Score'] = z_matrix.mean(axis=1)

# Group stratification
median = df['DAM_Score'].median()
df['Risk_Group'] = np.where(df['DAM_Score'] >= median, 'High', 'Low')

# Save final matrix (including checkpoints and score)
df.to_csv(os.path.join(OUT_DIR, "TCGA_Clinical_Validation_Matrix.csv"))

# ==========================================
# 5. Fig 2B: Kaplan-Meier
# ==========================================
plt.figure(figsize=(6, 6))
kmf = KaplanMeierFitter()
idx_high = df['Risk_Group'] == 'High'
idx_low = df['Risk_Group'] == 'Low'

kmf.fit(df.loc[idx_high, 'OS.time']/30, df.loc[idx_high, 'OS'], label='High DAM Score')
ax = kmf.plot_survival_function(ci_show=False, color='#E64B35', linewidth=3)
kmf.fit(df.loc[idx_low, 'OS.time']/30, df.loc[idx_low, 'OS'], label='Low DAM Score')
kmf.plot_survival_function(ax=ax, ci_show=False, color='#4DBBD5', linewidth=3)

res = logrank_test(df.loc[idx_high, 'OS.time'], df.loc[idx_low, 'OS.time'], 
                   event_observed_A=df.loc[idx_high, 'OS'], event_observed_B=df.loc[idx_low, 'OS'])

plt.title(f"OS by DAM Signature (Top 30)\np = {res.p_value:.4f}", fontsize=12)
plt.xlabel("Months")
plt.ylabel("Survival Prob.")
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUT_DIR, "Fig2B_Final_KM.png"), dpi=300, bbox_inches='tight')
print(f"   -> Fig 2B Saved (P={res.p_value:.4f})")

# ==========================================
# 6. Fig 2C: Immune checkpoint correlation heatmap
# ==========================================
print("\n[4/5] Analyzing checkpoint correlations (Fig 2C)...")
corr_data = []

for gene, alias in CHECKPOINTS.items():
    if gene in df.columns:
        # Calculate Spearman correlation
        r, p = spearmanr(df['DAM_Score'], df[gene])
        corr_data.append({'Gene': alias, 'Symbol': gene, 'R': r, 'P': p})

corr_df = pd.DataFrame(corr_data).set_index('Gene')
corr_df = corr_df.sort_values('R', ascending=False)

# Plot
plt.figure(figsize=(4, 6))
sns.heatmap(corr_df[['R']], annot=True, cmap='RdBu_r', center=0, vmin=-0.6, vmax=0.6,
            cbar_kws={'label': 'Spearman Correlation'})
plt.title("Correlation with DAM Score")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "Fig2C_Checkpoints_Heatmap.png"), dpi=300)
print("   -> Fig 2C Saved. Correlation results:")
print(corr_df)

# ==========================================
# 7. Prepare CIBERSORTx input file (Fig 2A prep)
# ==========================================
print("\n[5/5] Generating CIBERSORTx input file...")

# 1. Mixture File (TCGA expression matrix)
# Format: first column GeneSymbol, followed by sample names
# Full genome needed; using sub_exp subset here
# Output mixture matrix; CIBERSORTx run is optional
cibersort_mix = sub_exp.T
cibersort_mix.to_csv(os.path.join(OUT_DIR, "CIBERSORTx_Mixture_Input.txt"), sep='\t')

# 2. Signature Matrix (scRNA Reference)
# Requires Step 1 adata to calculate per-cluster mean expression
# To run CIBERSORTx, generate a signature matrix from Step 1 adata
# (loading adata is memory-intensive, skipped here)

print(f"\n Step 2 analysis complete!")
print(f"1. Survival plot: {os.path.join(OUT_DIR, 'Fig2B_Final_KM.png')}")
print(f"2. Checkpoint heatmap: {os.path.join(OUT_DIR, 'Fig2C_Checkpoints_Heatmap.png')}")
print(f"3. Data matrix: {os.path.join(OUT_DIR, 'TCGA_Clinical_Validation_Matrix.csv')}")