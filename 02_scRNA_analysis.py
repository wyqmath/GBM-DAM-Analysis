import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

# ================= Configuration =================
warnings.filterwarnings("ignore")
sc.settings.n_jobs = 30
sc.settings.verbosity = 3
sc.settings.set_figure_params(dpi=600, dpi_save=600, facecolor='white', figsize=(6, 6), format='png')

DATA_FILE = "./data/scRNA_extracted/GSM3828673_10X_GBM_IDHwt_processed_TPM.tsv.gz"
RESULT_DIR = "./results/step1_scRNA"
os.makedirs(RESULT_DIR, exist_ok=True)

# ================= 1. Load Data =================
print("[1/6] Loading scRNA matrix...")
df = pd.read_csv(DATA_FILE, sep='\t', index_col=0)
adata = sc.AnnData(df.T)
del df

# ================= 2. Preprocessing (QC & Log) =================
print("[2/6] Preprocessing...")
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)

if np.max(adata.X) > 50:
    print("    Linear space detected. Running log1p...")
    sc.pp.log1p(adata)
else:
    print("    Log space detected. Skipping log1p.")

adata.var['mt'] = adata.var_names.str.startswith('MT-')
adata.var['rp'] = adata.var_names.str.startswith(('RPS', 'RPL'))

sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)
adata.raw = adata
adata = adata[:, adata.var.highly_variable]

sc.pp.scale(adata, max_value=10)

# ================= 3. Global Clustering =================
print("[3/6] Dimensionality reduction and clustering...")
sc.tl.pca(adata, svd_solver='arpack')
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=40)
sc.tl.umap(adata)
try:
    sc.tl.leiden(adata, resolution=0.6, flavor='igraph', n_iterations=2)
except:
    sc.tl.leiden(adata, resolution=0.6)

sc.pl.umap(adata, color=['leiden'], title='GBM Global Clusters', show=False, legend_loc='on data')
plt.savefig(f"{RESULT_DIR}/Fig1A_Global_UMAP.png", bbox_inches='tight', dpi=600)

# ================= 4. Identify TAMs =================
print("[4/6] Identifying TAM clusters...")
markers = {'TAM': ['CD68', 'AIF1', 'TYROBP', 'C1QA', 'C1QB']}
valid_markers = [g for g in markers['TAM'] if g in adata.raw.var_names]
sc.tl.score_genes(adata, gene_list=valid_markers, score_name='TAM_score')

cluster_scores = adata.obs.groupby('leiden', observed=True)['TAM_score'].mean()
threshold = cluster_scores.mean() + cluster_scores.std()
tam_clusters = cluster_scores[cluster_scores > threshold].index.tolist()

if len(tam_clusters) == 0:
    tam_clusters = cluster_scores.nlargest(2).index.tolist()

print(f"    TAM Clusters identified: {tam_clusters}")

try:
    sc.pl.dotplot(adata, valid_markers, groupby='leiden', dendrogram=True, show=False)
    plt.savefig(f"{RESULT_DIR}/Fig1B_Global_Dotplot.png", bbox_inches='tight', dpi=600)
except:
    pass

# ================= 5. TAM Sub-clustering and DAM Identification =================
print("[5/6] TAM sub-clustering...")
adata_tam = adata[adata.obs['leiden'].isin(tam_clusters)].copy()

sc.pp.neighbors(adata_tam, n_neighbors=10, n_pcs=30)
sc.tl.umap(adata_tam)
try:
    sc.tl.leiden(adata_tam, resolution=0.4, flavor='igraph', n_iterations=2)
except:
    sc.tl.leiden(adata_tam, resolution=0.4)

dam_genes = ['TREM2', 'APOE', 'SPP1', 'GPNMB', 'LPL', 'CST7', 'CD9', 'CTSZ', 'FABP5']
valid_dam_genes = [g for g in dam_genes if g in adata_tam.raw.var_names]
sc.tl.score_genes(adata_tam, gene_list=valid_dam_genes, score_name='DAM_score')

dam_cluster_id = adata_tam.obs.groupby('leiden', observed=True)['DAM_score'].mean().idxmax()
print(f"    DAM-like core subcluster: Cluster {dam_cluster_id}")

sc.pl.umap(adata_tam, color=['leiden', 'DAM_score'] + valid_dam_genes[:2],
           show=False, cmap='Reds', ncols=2, frameon=False)
plt.savefig(f"{RESULT_DIR}/Fig1C_TAM_DAM_Markers.png", bbox_inches='tight', dpi=600)

sc.pl.violin(adata_tam, keys='DAM_score', groupby='leiden', rotation=90, show=False)
plt.savefig(f"{RESULT_DIR}/Fig1D_DAM_Score_Violin.png", bbox_inches='tight', dpi=600)

# ================= 6. Differential Gene Screening (exclude RP/MT) =================
print("[6/6] Generating clean candidate genes...")
sc.tl.rank_genes_groups(adata_tam, 'leiden', method='wilcoxon')
degs = sc.get.rank_genes_groups_df(adata_tam, group=dam_cluster_id)

degs = degs[(degs.logfoldchanges > 0.5) & (degs.pvals_adj < 0.05)]

degs['is_MT'] = degs['names'].str.startswith('MT-')
degs['is_RP'] = degs['names'].str.startswith(('RPS', 'RPL'))
degs_clean = degs[~(degs['is_MT'] | degs['is_RP'])].sort_values('scores', ascending=False)

out_csv = f"{RESULT_DIR}/DAM_candidate_genes_clean.csv"
degs_clean.to_csv(out_csv, index=False)

print(f"\nAnalysis complete.")
print(f"   Clean gene list: {out_csv}")
print(f"   Figures saved at 600 DPI")
