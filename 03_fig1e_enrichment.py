import pandas as pd
import gseapy as gp
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import textwrap

# ================= Configuration =================
sns.set(style="whitegrid")

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans', 'sans-serif']
plt.rcParams['pdf.fonttype'] = 42

RESULT_DIR = "./results/step1_scRNA"
GENE_FILE = f"{RESULT_DIR}/DAM_candidate_genes_clean.csv"
FINAL_CSV = f"{RESULT_DIR}/GO_KEGG_Results_Sep.csv"
SAVE_PATH = f"{RESULT_DIR}/Fig1E_Enrichment_Sep.png"

if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)

# ================= 1. Read Gene List =================
print("[1/4] Reading DAM candidate genes...")
if os.path.exists(GENE_FILE):
    df = pd.read_csv(GENE_FILE)
    gene_list = df['names'].head(100).tolist()
    print(f"      Input genes: {len(gene_list)}")
else:
    print(f"Error: {GENE_FILE} not found.")
    pass

# ================= 2. GO Enrichment =================
print("[2/4] Requesting Enrichr: GO_Biological_Process_2021...")
try:
    enr_go = gp.enrichr(
        gene_list=gene_list,
        gene_sets='GO_Biological_Process_2021',
        organism='Human',
        outdir=None
    )
    res_go = enr_go.results
    res_go = res_go[res_go['Adjusted P-value'] < 0.05].copy()
    res_go['Gene_set'] = 'GO BP'
    print(f"      GO results: {len(res_go)}")
except Exception as e:
    print(f"      GO request failed: {e}")
    res_go = pd.DataFrame()

# ================= 3. KEGG Enrichment =================
print("[3/4] Requesting Enrichr: KEGG_2021_Human...")
try:
    enr_kegg = gp.enrichr(
        gene_list=gene_list,
        gene_sets='KEGG_2021_Human',
        organism='Human',
        outdir=None
    )
    res_kegg = enr_kegg.results
    res_kegg = res_kegg[res_kegg['Adjusted P-value'] < 0.05].copy()
    res_kegg['Gene_set'] = 'KEGG'
    print(f"      KEGG results: {len(res_kegg)}")
except Exception as e:
    print(f"      KEGG request failed: {e}")
    res_kegg = pd.DataFrame()

# ================= 4. Merge and Plot =================
print("[4/4] Merging data and plotting...")

if res_go.empty and res_kegg.empty:
    print("      No enrichment results found. Exiting.")
    exit()

top_go = res_go.sort_values('Adjusted P-value').head(10)
top_kegg = res_kegg.sort_values('Adjusted P-value').head(10)

df_final = pd.concat([top_go, top_kegg])
df_final.to_csv(FINAL_CSV, index=False)

df_final['Count'] = df_final['Overlap'].apply(lambda x: int(str(x).split('/')[0]))
df_final['LogP'] = -np.log10(df_final['Adjusted P-value'])

def clean_and_wrap_term(row):
    term = row['Term'].split(' (GO')[0].split('R-HSA')[0]
    return textwrap.fill(term, width=40)

df_final['Term_Display'] = df_final.apply(clean_and_wrap_term, axis=1)
df_final.rename(columns={'Gene_set': 'Gene Set'}, inplace=True)
df_final = df_final.sort_values(['Gene Set', 'LogP'], ascending=[False, True])

plt.figure(figsize=(9, 10), dpi=600)

sns.scatterplot(
    data=df_final,
    x='LogP',
    y='Term_Display',
    size='Count',
    hue='Gene Set',
    palette={'GO BP': '#3b75af', 'KEGG': '#d65f5f'},
    sizes=(150, 900),
    alpha=0.9,
    edgecolor='black',
    linewidth=0.8
)

max_val = df_final['LogP'].max()
plt.xlim(0, max_val * 1.2)

plt.xlabel('-Log10 (Adjusted P-value)', fontsize=14, fontweight='bold')
plt.ylabel('')
plt.yticks(fontsize=12)

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc='upper left',
    title='Database',
    fontsize=11,
    title_fontsize=13,
    labelspacing=1.6,
    handletextpad=1.2,
    borderpad=1.2,
    frameon=True,
    edgecolor='black'
)

plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()

plt.savefig(SAVE_PATH, bbox_inches='tight')
print(f"Done! Figure saved to: {SAVE_PATH}")
