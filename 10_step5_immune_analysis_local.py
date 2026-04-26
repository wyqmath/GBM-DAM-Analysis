import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu

# ================= Configuration =================
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WORK_DIR, "results", "step5_Immuno_Drug")
PLOT_DIR = os.path.join(WORK_DIR, "results", "step5_Immuno_Drug")

if not os.path.exists(PLOT_DIR):
    os.makedirs(PLOT_DIR)

# Gene signature definitions
SIGNATURES = {
    'TIS_Score': ['CD274', 'CD8A', 'LAG3', 'STAT1', 'CXCL9', 'CXCL10', 'IDO1', 'HLA-DRA', 'HLA-E', 'PSMB10', 'CMKLR1', 'NKG7', 'CCL5', 'CXCR6', 'TIGIT', 'CD276', 'CD27', 'PDCD1LG2'],
    'Exclusion_Score': ['TGFB1', 'COL4A1', 'FAP', 'ACTA2'],
    'M2_TAM_Score': ['CD163', 'MRC1', 'CSF1R']
}

# Core checkpoints (for Fig 5B)
CHECKPOINTS = ['PDCD1', 'CD274', 'CTLA4', 'TIGIT']

# ================= Core Functions =================

def calculate_signature(expr_df, gene_list):
    """Calculate mean Z-score"""
    valid = [g for g in gene_list if g in expr_df.index]
    if len(valid) < 2:
        return None
    sub = expr_df.loc[valid]
    z = (sub - sub.mean(axis=1).values.reshape(-1, 1)) / sub.std(axis=1).values.reshape(-1, 1)
    return z.mean(axis=0)


def _annotate_pvalues_uniform(ax, categories, meta_df, col_name, plot_data, data_col, group_col='RiskGroup'):
    """
    Annotate all P values at a uniform height above the global data maximum.
    """
    # Global y range
    global_ymax = plot_data[data_col].max()
    global_ymin = plot_data[data_col].min()
    y_range = global_ymax - global_ymin
    
    # Annotate P values above global_ymax with 8% spacing
    p_y = global_ymax + y_range * 0.08

    for i, cat in enumerate(categories):
        high = meta_df[meta_df[group_col] == 'High'][cat].dropna()
        low = meta_df[meta_df[group_col] == 'Low'][cat].dropna()
        _, p = mannwhitneyu(high, low)
        ax.text(i, p_y, f"P={p:.1e}", ha='center', va='bottom', fontsize=10)

    # Adjust y-axis upper limit for P value text
    ax.set_ylim(ax.get_ylim()[0], p_y + y_range * 0.12)


def plot_fig5a_signatures(meta_df, dataset_name):
    """Fig 5A: TIS, Exclusion, M2 combined boxplot with stripplot"""
    cols = ['TIS_Score', 'Exclusion_Score', 'M2_TAM_Score']
    cols = [c for c in cols if c in meta_df.columns]
    if not cols:
        return

    plot_data = meta_df.melt(id_vars=['RiskGroup'], value_vars=cols, var_name='Signature', value_name='Score')

    fig, ax = plt.subplots(figsize=(12, 6))

    my_pal = {"High": "#E64B35", "Low": "#4DBBD5"}

    # Boxplot
    sns.boxplot(data=plot_data, x='Signature', y='Score', hue='RiskGroup',
                order=cols, hue_order=['Low', 'High'], palette=my_pal, showfliers=False, ax=ax)

    # Stripplot
    sns.stripplot(data=plot_data, x='Signature', y='Score', hue='RiskGroup',
                  order=cols, hue_order=['Low', 'High'], palette=my_pal,
                  dodge=True, size=2, alpha=0.4, jitter=True, ax=ax)

    # Remove duplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], title='Risk Group',
              loc='upper right', bbox_to_anchor=(1.15, 1.0), frameon=True)

    # Annotate P values at uniform height
    _annotate_pvalues_uniform(ax, cols, meta_df, 'Signature', plot_data, 'Score')

    ax.set_title(f"Immune Signatures ({dataset_name})", fontsize=14)
    ax.set_xlabel("")
    ax.set_ylabel("Z-Score")

    outfile = os.path.join(PLOT_DIR, f"Fig5A_Signatures_{dataset_name}.png")
    fig.savefig(outfile, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"    Generated Fig 5A: {outfile}")


def plot_fig5b_checkpoints(meta_df, expr_df, dataset_name):
    """Fig 5B: Core checkpoint expression panel with stripplot"""
    valid_genes = [g for g in CHECKPOINTS if g in expr_df.index]
    if not valid_genes:
        return

    sub_expr = expr_df.loc[valid_genes].T
    merged = meta_df.join(sub_expr)

    plot_data = merged.melt(id_vars=['RiskGroup'], value_vars=valid_genes, var_name='Checkpoint', value_name='Expression')

    fig, ax = plt.subplots(figsize=(12, 6))
    my_pal = {"High": "#E64B35", "Low": "#4DBBD5"}

    # Boxplot
    sns.boxplot(data=plot_data, x='Checkpoint', y='Expression', hue='RiskGroup',
                order=valid_genes, hue_order=['Low', 'High'], palette=my_pal, showfliers=False, ax=ax)

    # Stripplot
    sns.stripplot(data=plot_data, x='Checkpoint', y='Expression', hue='RiskGroup',
                  order=valid_genes, hue_order=['Low', 'High'], palette=my_pal,
                  dodge=True, size=2, alpha=0.4, jitter=True, ax=ax)

    # Remove duplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], title='RiskGroup',
              loc='upper right', bbox_to_anchor=(1.15, 1.0), frameon=True)

    # Annotate P values at uniform height
    _annotate_pvalues_uniform(ax, valid_genes, merged, 'Checkpoint', plot_data, 'Expression')

    ax.set_title(f"Immune Checkpoints ({dataset_name})", fontsize=14)
    ax.set_xlabel("")
    ax.set_ylabel("Expression (log2)")

    outfile = os.path.join(PLOT_DIR, f"Fig5B_Checkpoints_{dataset_name}.png")
    fig.savefig(outfile, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"    Generated Fig 5B: {outfile}")


# ================= Main Pipeline =================

def main():
    tcga_file = os.path.join(DATA_DIR, "TCGA_for_TIDE.txt")
    cgga_file = os.path.join(DATA_DIR, "CGGA_for_TIDE.txt")
    meta_file = os.path.join(DATA_DIR, "Clinical_Risk_Groups_Merged.csv")

    if not os.path.exists(meta_file):
        print(" Missing group assignment file")
        return

    meta_df = pd.read_csv(meta_file, index_col=0)

    for name, path in [("TCGA", tcga_file), ("CGGA", cgga_file)]:
        print(f"\n Processing {name}...")
        if not os.path.exists(path):
            continue

        expr = pd.read_csv(path, sep='\t', index_col=0)
        sub_meta = meta_df[meta_df['Dataset'] == name].copy()

        common = sub_meta.index.intersection(expr.columns)
        sub_meta = sub_meta.loc[common]
        expr = expr[common]

        for sig_name, genes in SIGNATURES.items():
            score = calculate_signature(expr, genes)
            if score is not None:
                sub_meta[sig_name] = score

        plot_fig5a_signatures(sub_meta, name)
        plot_fig5b_checkpoints(sub_meta, expr, name)

    print("\n Step 5.2 complete!")
    print(f"Figures saved to: {PLOT_DIR}")
    print("Next: Fig 5C (drug targets, Step 5.3)")


if __name__ == "__main__":
    main()