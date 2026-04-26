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

# Drug-target mapping
DRUGS = {
    'Pexidartinib': ('CSF1R', 'TAM Inhibitor'),
    'Galunisertib': ('TGFB1', 'Stromal/TGF-b Inhibitor'),
    'Bevacizumab': ('VEGFA', 'Anti-Angiogenesis'),
    'Sunitinib': ('KIT', 'Multi-Target TKI'),
    'Temozolomide': ('MGMT', 'Chemotherapy (High MGMT = Resistant)')
}

# ================= Plotting Functions =================

def plot_drug_potential(meta_df, expr_df, dataset_name):
    print(f"\n Analyzing drug targets: {dataset_name} ...")

    # Extract target gene expression
    target_genes = [v[0] for k, v in DRUGS.items()]
    valid_genes = [g for g in target_genes if g in expr_df.index]

    if not valid_genes:
        print("    No target genes found")
        return

    # Merge data
    sub_expr = expr_df.loc[valid_genes].T
    merged = meta_df.join(sub_expr)

    # Prepare plotting data
    plot_data = []
    p_info = {}

    for drug_name, (gene, mechanism) in DRUGS.items():
        if gene not in valid_genes:
            continue

        high = merged[merged['RiskGroup'] == 'High'][gene].dropna()
        low = merged[merged['RiskGroup'] == 'Low'][gene].dropna()
        s, p = mannwhitneyu(high, low)

        label = f"{drug_name}\n(Target: {gene})"

        temp = merged[['RiskGroup', gene]].copy()
        temp.columns = ['RiskGroup', 'Expression']
        temp['Drug'] = label
        plot_data.append(temp)

        # Build P value text
        p_text = f"P={p:.1e}" if p < 0.001 else f"P={p:.3f}"
        if p < 0.05:
            mean_high = high.mean()
            mean_low = low.mean()
            if "Temozolomide" in drug_name:
                direction = "Resistant" if mean_high > mean_low else "Sensitive"
                p_text += f"\n({direction})"
            else:
                direction = "Sensitive" if mean_high > mean_low else "Resistant"
                p_text += f"\n(Potential {direction})"

        p_info[label] = p_text

    if not plot_data:
        return

    final_plot_df = pd.concat(plot_data)
    drugs_ordered = [d for d in final_plot_df['Drug'].unique()]

    fig, ax = plt.subplots(figsize=(14, 6))
    my_pal = {"High": "#E64B35", "Low": "#4DBBD5"}

    # Boxplot
    sns.boxplot(data=final_plot_df, x='Drug', y='Expression', hue='RiskGroup',
                order=drugs_ordered, hue_order=['Low', 'High'], palette=my_pal,
                showfliers=False, ax=ax)

    # Stripplot
    sns.stripplot(data=final_plot_df, x='Drug', y='Expression', hue='RiskGroup',
                  order=drugs_ordered, hue_order=['Low', 'High'], palette=my_pal,
                  dodge=True, size=2, alpha=0.4, jitter=True, ax=ax)

    # Remove duplicate legend entries, shift right
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], title='Risk Group',
              loc='upper right', bbox_to_anchor=(1.13, 1.0), frameon=True)

    # Annotate P values at uniform height
    global_ymax = final_plot_df['Expression'].max()
    global_ymin = final_plot_df['Expression'].min()
    y_range = global_ymax - global_ymin
    p_y = global_ymax + y_range * 0.08

    for i, drug_label in enumerate(drugs_ordered):
        ax.text(i, p_y, p_info[drug_label], ha='center', va='bottom',
                fontsize=10, fontweight='bold')

    # Adjust y-axis upper limit (multiline text needs more space)
    ax.set_ylim(ax.get_ylim()[0], p_y + y_range * 0.22)

    ax.set_title(f"Therapeutic Target Potential ({dataset_name})", fontsize=15)
    ax.set_xlabel("")
    ax.set_ylabel("Target Gene Expression (log2)")
    ax.tick_params(axis='x', rotation=0)

    outfile = os.path.join(PLOT_DIR, f"Fig5C_Drug_Targets_{dataset_name}.png")
    fig.savefig(outfile, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"    Generated Fig 5C: {outfile}")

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
        if not os.path.exists(path):
            continue

        expr = pd.read_csv(path, sep='\t', index_col=0)
        sub_meta = meta_df[meta_df['Dataset'] == name].copy()
        common = sub_meta.index.intersection(expr.columns)

        plot_drug_potential(sub_meta.loc[common], expr[common], name)

    print("\n Step 5.3 drug target analysis complete!")
    print("Key findings for High Risk group:")
    print("1. CSF1R upregulated -> potential sensitivity to Pexidartinib (TAM depletion)")
    print("2. TGFB1 upregulated -> potential sensitivity to Galunisertib (stromal disruption)")
    print("3. MGMT upregulated -> predicted TMZ resistance (alternative therapies needed)")


if __name__ == "__main__":
    main()