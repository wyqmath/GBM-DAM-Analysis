import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.gridspec as gridspec
import os

# ================= Configuration =================
OUT_DIR = "./results/step2_TCGA_Clinical"
MATRIX_FILE = os.path.join(OUT_DIR, "TCGA_Clinical_Validation_Matrix.csv")

print(" [Step 2] Generating Fig 2A...")

# 1. Read data
df = pd.read_csv(MATRIX_FILE, index_col=0)

# 2. Smart gene selection for display
# Exclude non-gene columns (Metadata)
metadata_cols = ['OS', 'OS.time', 'DAM_Score', 'Risk_Group']
available_genes = [c for c in df.columns if c not in metadata_cols]

# Define classic markers to prioritize for display
preferred_markers = ['MMP9', 'CTSZ', 'PLA2G7', 'SPP1', 'CD68', 'APOE', 'FTL', 'FTH1', 'CTSB']

# Intersection: only plot genes present in the file
show_genes = [g for g in preferred_markers if g in available_genes]

# If too few genes (<3), supplement with available genes
if len(show_genes) < 3:
    remaining = [g for g in available_genes if g not in show_genes]
    show_genes.extend(remaining[:5])
    
# Display at most 5-8 genes to avoid clutter
show_genes = show_genes[:8]

print(f"   -> Genes for plotting: {show_genes}")

# 3. Sort by DAM Score
df_sorted = df.sort_values('DAM_Score', ascending=False)

# 4. Prepare plotting data
scores = df_sorted['DAM_Score'].values
risk_colors = df_sorted['Risk_Group'].map({'High': '#E64B35', 'Low': '#4DBBD5'}).tolist()

# Z-score normalize heatmap data
heatmap_data = df_sorted[show_genes].T
# Prevent division by zero
heatmap_data = (heatmap_data - heatmap_data.mean(axis=1).values[:, None]) / (heatmap_data.std(axis=1).values[:, None] + 1e-6)
# Clip extreme values for better color display
heatmap_data[heatmap_data > 2.5] = 2.5
heatmap_data[heatmap_data < -2.5] = -2.5

# 5. Plot (Top: Bar, Middle: Risk, Bottom: Heatmap)
fig = plt.figure(figsize=(10, 8))
gs = gridspec.GridSpec(3, 1, height_ratios=[1, 0.1, 1.5], hspace=0.1)

# [Top] DAM Score
ax1 = plt.subplot(gs[0])
ax1.bar(range(len(scores)), scores, color=risk_colors, width=1.0, edgecolor='none')
ax1.set_xlim(0, len(scores))
ax1.set_ylabel("DAM Score", fontsize=11)
ax1.set_xticks([])
ax1.set_title("Landscape of DAM-like TAM Infiltration (TCGA-GBM)", fontsize=14, fontweight='bold')
ax1.axhline(0, color='black', lw=0.5, ls='--')

# [Middle] Risk Group Strip
ax2 = plt.subplot(gs[1])
risk_matrix = np.array([df_sorted['Risk_Group'].map({'High': 1, 'Low': 0}).values])
sns.heatmap(risk_matrix, cmap=['#4DBBD5', '#E64B35'], cbar=False, ax=ax2, xticklabels=False, yticklabels=False)
ax2.set_ylabel("Risk", rotation=0, va='center', labelpad=20)

# [Bottom] Gene Heatmap
ax3 = plt.subplot(gs[2])
sns.heatmap(heatmap_data, cmap='RdBu_r', center=0, cbar_kws={'label': 'Z-score', 'orientation': 'horizontal', 'fraction': 0.05, 'pad': 0.15}, 
            xticklabels=False, ax=ax3)
ax3.set_ylabel("Core Genes", fontsize=11)
ax3.set_xlabel(f"Patients (n={len(scores)})", fontsize=11)

# Save
out_file = os.path.join(OUT_DIR, "Fig2A_Infiltration_Landscape.png")
plt.savefig(out_file, dpi=300, bbox_inches='tight')
print(f" Fig 2A saved: {out_file}")