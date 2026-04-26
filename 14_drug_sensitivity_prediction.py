"""
TODO-14: Drug Sensitivity Prediction using oncoPredict approach
GDSC2 (Temozolomide, Dasatinib, LY2109761) + CTRP2 (Galunisertib/LY-2157299)
Ridge regression: cell-line expression → drug IC50, applied to patient bulk expression
"""
import matplotlib
matplotlib.use('Agg')

import os
import numpy as np
import pandas as pd
import zipfile
import warnings
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import pyreadr

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULT_DIR = os.path.join(BASE_DIR, 'results', 'Drug_Sensitivity')
STEP3_DIR = os.path.join(BASE_DIR, 'results', 'step3_Prognostic_Model')
STEP4_DIR = os.path.join(BASE_DIR, 'results', 'step4_External_Validation')
os.makedirs(RESULT_DIR, exist_ok=True)

RANDOM_STATE = 42
DPI = 600

TRAINING_DATA_DIR = os.path.join(
    DATA_DIR, 'oncoPredict_data', 'DataFiles', 'DataFiles', 'Training Data'
)

GDSC2_DRUGS = {
    'Temozolomide': 'Temozolomide_1375',
    'Dasatinib': 'Dasatinib_1079',
}
CTRP2_DRUGS = {
    'Galunisertib': 'LY-2157299',
}


# ── Data Loading ──────────────────────────────────────────────

def load_gdsc2_training():
    expr_path = os.path.join(
        TRAINING_DATA_DIR,
        'GDSC2_Expr (RMA Normalized and Log Transformed).rds'
    )
    res_path = os.path.join(TRAINING_DATA_DIR, 'GDSC2_Res.rds')

    print("  Loading GDSC2 expression...")
    expr = pyreadr.read_r(expr_path)[None]
    print(f"    {expr.shape[0]} genes × {expr.shape[1]} cell-lines")

    print("  Loading GDSC2 drug response (ln IC50)...")
    res = pyreadr.read_r(res_path)[None]
    print(f"    {res.shape[0]} cell-lines × {res.shape[1]} drugs")

    return expr, res


def load_ctrp2_training():
    expr_path = os.path.join(
        TRAINING_DATA_DIR,
        'CTRP2_Expr (TPM, not log transformed).rds'
    )
    res_path = os.path.join(TRAINING_DATA_DIR, 'CTRP2_Res.rds')

    print("  Loading CTRP2 expression (TPM)...")
    expr = pyreadr.read_r(expr_path)[None]
    expr = np.log2(expr + 1)
    print(f"    {expr.shape[0]} genes × {expr.shape[1]} cell-lines (log2-transformed)")

    print("  Loading CTRP2 drug response (AUC)...")
    res = pyreadr.read_r(res_path)[None]
    print(f"    {res.shape[0]} cell-lines × {res.shape[1]} drugs")

    return expr, res


def load_tcga_expression():
    raw_path = os.path.join(DATA_DIR, 'TCGA-GBM.star_tpm.tsv_unitlog2(tpm+1).gz')
    probemap_path = os.path.join(DATA_DIR, 'gencode.v36.annotation.gtf.gene.probemap')

    print("  Loading TCGA-GBM expression...")
    expr = pd.read_csv(raw_path, sep='\t', index_col=0)
    pm = pd.read_csv(probemap_path, sep='\t')
    ens_to_sym = dict(zip(pm['id'], pm['gene']))
    expr.index = expr.index.map(lambda x: ens_to_sym.get(x, x))
    expr = expr[~expr.index.duplicated(keep='first')]

    rs = pd.read_csv(
        os.path.join(STEP3_DIR, 'TCGA_RiskScore_Result.csv'),
        index_col='Unnamed: 0'
    )
    common = expr.columns.intersection(rs.index)
    expr = expr[common]
    risk_groups = rs.loc[common, 'Risk_Group']

    print(f"    {expr.shape[0]} genes × {expr.shape[1]} samples")
    print(f"    High: {(risk_groups == 'High').sum()}, Low: {(risk_groups == 'Low').sum()}")
    return expr, risk_groups


def load_cgga_expression():
    expr_zip = os.path.join(DATA_DIR, 'CGGA.mRNAseq_693.RSEM-genes.20200506.txt.zip')
    clin_zip = os.path.join(DATA_DIR, 'CGGA.mRNAseq_693_clinical.20200506.txt.zip')

    print("  Loading CGGA expression...")
    with zipfile.ZipFile(expr_zip) as z:
        fname = [f for f in z.namelist() if f.endswith('.txt') and not f.startswith('__')][0]
        expr = pd.read_csv(z.open(fname), sep='\t', index_col=0)
    if expr.values.max() > 100:
        expr = np.log2(expr + 1)

    with zipfile.ZipFile(clin_zip) as z:
        fname = [f for f in z.namelist() if f.endswith('.txt') and not f.startswith('__')][0]
        clin = pd.read_csv(z.open(fname), sep='\t', index_col='CGGA_ID')

    gbm_mask = (clin['Histology'].str.contains('GBM', na=False)) | \
               (clin['Grade'].str.contains('IV', na=False))
    gbm_ids = clin[gbm_mask].index

    rs = pd.read_csv(
        os.path.join(STEP4_DIR, 'CGGA_RiskScore_Result.csv'), index_col=0
    )
    common = expr.columns.intersection(gbm_ids).intersection(rs.index)
    expr = expr[common]

    cutoff = rs.loc[common, 'RiskScore'].median()
    risk_groups = pd.Series('Low', index=common)
    risk_groups[rs.loc[common, 'RiskScore'] > cutoff] = 'High'

    print(f"    {expr.shape[0]} genes × {expr.shape[1]} samples")
    print(f"    High: {(risk_groups == 'High').sum()}, Low: {(risk_groups == 'Low').sum()}")
    return expr, risk_groups


# ── Core Prediction ───────────────────────────────────────────

def predict_drug_sensitivity(train_expr, train_res, patient_expr, drug_col):
    """Ridge regression: train on cell-line data, predict patient IC50/AUC."""
    ic50 = train_res[drug_col].dropna()
    cell_lines = train_expr.columns.intersection(ic50.index)
    if len(cell_lines) < 30:
        print(f"      WARNING: only {len(cell_lines)} cell-lines, skipping")
        return None

    common_genes = train_expr.index.intersection(patient_expr.index)
    if len(common_genes) < 100:
        print(f"      WARNING: only {len(common_genes)} common genes, skipping")
        return None

    X_train = train_expr.loc[common_genes, cell_lines].T.values
    y_train = ic50.loc[cell_lines].values
    X_test = patient_expr.loc[common_genes].T.values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = Ridge(alpha=1.0, random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)

    predicted = model.predict(X_test_scaled)
    return pd.Series(predicted, index=patient_expr.columns, name=drug_col)


def predict_drugs(train_expr, train_res, patient_expr, drug_map, db_label):
    results = {}
    for display_name, col_name in drug_map.items():
        if col_name not in train_res.columns:
            print(f"    {display_name}: column '{col_name}' not found in {db_label}, skipping")
            continue
        n_valid = train_res[col_name].notna().sum()
        print(f"    {display_name} ({col_name}): {n_valid} cell-lines with data")
        pred = predict_drug_sensitivity(train_expr, train_res, patient_expr, col_name)
        if pred is not None:
            results[display_name] = pred
            print(f"      Predicted: N={len(pred)}, range=[{pred.min():.3f}, {pred.max():.3f}]")
    return results


# ── Statistical Comparison ────────────────────────────────────

def compare_risk_groups(ic50_dict, risk_groups, cohort_label, db_labels):
    rows = []
    for drug_name, ic50_series in ic50_dict.items():
        common = ic50_series.index.intersection(risk_groups.index)
        ic50 = ic50_series.loc[common]
        groups = risk_groups.loc[common]

        high_vals = ic50[groups == 'High'].values
        low_vals = ic50[groups == 'Low'].values

        if len(high_vals) < 5 or len(low_vals) < 5:
            continue

        stat, pval = mannwhitneyu(high_vals, low_vals, alternative='two-sided')

        db = db_labels.get(drug_name, 'GDSC2')
        h_med = np.median(high_vals)
        l_med = np.median(low_vals)

        # GDSC2 ln(IC50): higher = more resistant; CTRP2 AUC/ActArea: higher = more sensitive
        if db == 'CTRP2':
            sensitive = h_med > l_med
        else:
            sensitive = h_med < l_med

        rows.append({
            'Cohort': cohort_label,
            'Drug': drug_name,
            'Database': db,
            'Metric': 'AUC (ActArea)' if db == 'CTRP2' else 'ln(IC50)',
            'High_median': h_med,
            'Low_median': l_med,
            'Interpretation': 'High-risk more sensitive' if sensitive
                              else 'High-risk more resistant',
            'P_value': pval,
            'N_high': len(high_vals),
            'N_low': len(low_vals),
        })
        p_str = f"P={pval:.2e}" if pval < 0.001 else f"P={pval:.3f}"
        direction = "MORE sensitive" if sensitive else "MORE resistant"
        print(f"    {drug_name} [{db}]: High-risk {direction}, {p_str}")

    return pd.DataFrame(rows)


# ── Visualization ─────────────────────────────────────────────

DRUG_ORDER = ['Temozolomide', 'Dasatinib', 'Galunisertib']
DB_LABELS = {
    'Temozolomide': 'GDSC2',
    'Dasatinib': 'GDSC2',
    'Galunisertib': 'CTRP2',
}
YLABEL_MAP = {
    'GDSC2': 'Predicted ln(IC50)\n(lower = more sensitive)',
    'CTRP2': 'Predicted AUC (ActArea)\n(higher = more sensitive)',
}


def plot_drug_sensitivity(ic50_dict, risk_groups, cohort_label, axes_row):
    colors = {'High': '#E64B35', 'Low': '#4DBBD5'}

    for idx, drug_name in enumerate(DRUG_ORDER):
        ax = axes_row[idx]
        if drug_name not in ic50_dict:
            ax.set_visible(False)
            continue

        ic50 = ic50_dict[drug_name]
        common = ic50.index.intersection(risk_groups.index)
        ic50 = ic50.loc[common]
        groups = risk_groups.loc[common]

        low_vals = ic50[groups == 'Low'].values
        high_vals = ic50[groups == 'High'].values

        parts = ax.violinplot([low_vals, high_vals], positions=[0, 1],
                              showmedians=True, showextrema=False)
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors['Low'] if i == 0 else colors['High'])
            pc.set_alpha(0.7)
        parts['cmedians'].set_color('black')
        parts['cmedians'].set_linewidth(1.5)

        rng = np.random.RandomState(RANDOM_STATE)
        for pos, vals, grp in [(0, low_vals, 'Low'), (1, high_vals, 'High')]:
            jitter = rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(pos + jitter, vals, s=6, alpha=0.3, color=colors[grp],
                       edgecolors='none', zorder=3)

        stat, pval = mannwhitneyu(high_vals, low_vals, alternative='two-sided')
        if pval < 0.001:
            p_str = f"P = {pval:.2e}"
        else:
            p_str = f"P = {pval:.3f}"

        y_max = max(high_vals.max(), low_vals.max())
        y_min = min(high_vals.min(), low_vals.min())
        y_range = y_max - y_min
        bracket_y = y_max + y_range * 0.08
        ax.plot([0, 0, 1, 1],
                [bracket_y, bracket_y + y_range * 0.02,
                 bracket_y + y_range * 0.02, bracket_y],
                color='black', linewidth=1)
        ax.text(0.5, bracket_y + y_range * 0.04, p_str,
                ha='center', va='bottom', fontsize=8, fontstyle='italic')

        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Low Risk', 'High Risk'], fontsize=9)
        db = DB_LABELS.get(drug_name, 'GDSC2')
        ax.set_ylabel(YLABEL_MAP[db], fontsize=9)
        ax.set_title(f'{drug_name}\n(Data: {db})', fontsize=10, fontweight='bold')
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)

        ax.set_ylim(y_min - y_range * 0.1, bracket_y + y_range * 0.15)


# ── Main ──────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 65)
    print("Drug Sensitivity Prediction (TODO-14)")
    print("oncoPredict approach: Ridge regression from cell-line to patient")
    print("=" * 65)

    # 1. Load training data
    print("\n[1/6] Loading GDSC2 training data...")
    gdsc2_expr, gdsc2_res = load_gdsc2_training()

    print("\n[2/6] Loading CTRP2 training data...")
    ctrp2_expr, ctrp2_res = load_ctrp2_training()

    # 2. Load patient data
    print("\n[3/6] Loading TCGA-GBM patient data...")
    tcga_expr, tcga_groups = load_tcga_expression()

    print("\n[4/6] Loading CGGA-GBM patient data...")
    cgga_expr, cgga_groups = load_cgga_expression()

    # 3. Predict drug sensitivity
    print("\n[5/6] Predicting drug sensitivity...")
    print("  --- TCGA cohort ---")
    print("  GDSC2 drugs:")
    tcga_gdsc2 = predict_drugs(gdsc2_expr, gdsc2_res, tcga_expr, GDSC2_DRUGS, 'GDSC2')
    print("  CTRP2 drugs:")
    tcga_ctrp2 = predict_drugs(ctrp2_expr, ctrp2_res, tcga_expr, CTRP2_DRUGS, 'CTRP2')
    tcga_all = {**tcga_gdsc2, **tcga_ctrp2}

    print("\n  --- CGGA cohort ---")
    print("  GDSC2 drugs:")
    cgga_gdsc2 = predict_drugs(gdsc2_expr, gdsc2_res, cgga_expr, GDSC2_DRUGS, 'GDSC2')
    print("  CTRP2 drugs:")
    cgga_ctrp2 = predict_drugs(ctrp2_expr, ctrp2_res, cgga_expr, CTRP2_DRUGS, 'CTRP2')
    cgga_all = {**cgga_gdsc2, **cgga_ctrp2}

    # 4. Statistical comparison
    print("\n[6/6] Comparing risk groups...")
    print("  --- TCGA ---")
    tcga_comp = compare_risk_groups(tcga_all, tcga_groups, 'TCGA', DB_LABELS)
    print("  --- CGGA ---")
    cgga_comp = compare_risk_groups(cgga_all, cgga_groups, 'CGGA', DB_LABELS)

    all_comp = pd.concat([tcga_comp, cgga_comp], ignore_index=True)
    table_path = os.path.join(RESULT_DIR, 'TableS5_Drug_Sensitivity.csv')
    all_comp.to_csv(table_path, index=False)
    print(f"\n  -> TableS5 saved: {table_path}")

    # 5. Visualization
    n_drugs = len(DRUG_ORDER)
    fig, axes = plt.subplots(2, n_drugs, figsize=(4 * n_drugs, 8))

    plot_drug_sensitivity(tcga_all, tcga_groups, 'TCGA-GBM', axes[0])
    plot_drug_sensitivity(cgga_all, cgga_groups, 'CGGA-GBM', axes[1])

    plt.tight_layout(h_pad=5.0)

    for i, label in enumerate(['a) TCGA-GBM (Training cohort)',
                                'b) CGGA-GBM (Validation cohort)']):
        row_top = axes[i][1].get_position().y1
        fig.text(0.5, row_top + 0.045, label,
                 fontsize=13, fontweight='bold', ha='center', va='bottom')
    fig_path = os.path.join(RESULT_DIR, 'FigS7_Drug_Sensitivity.png')
    fig.savefig(fig_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> FigS7 saved: {fig_path}")

    # 6. Summary
    print("\n" + "=" * 65)
    print("RESULTS SUMMARY")
    print("=" * 65)
    print(all_comp.to_string(index=False))
    print(f"\nAll outputs saved to: {RESULT_DIR}")
