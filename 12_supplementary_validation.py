import pandas as pd
import numpy as np
import os
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from sksurv.metrics import concordance_index_censored
from sklearn.metrics import roc_curve, auc
from dcurves import dca

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULT_DIR = os.path.join(BASE_DIR, 'results', 'Supplementary_Validation')
STEP3_DIR = os.path.join(BASE_DIR, 'results', 'step3_Prognostic_Model')
STEP4_DIR = os.path.join(BASE_DIR, 'results', 'step4_External_Validation')
os.makedirs(RESULT_DIR, exist_ok=True)

XENA_CLINICAL_URL = (
    'https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/'
    'TCGA.GBM.sampleMap%2FGBM_clinicalMatrix'
)

N_BOOTSTRAP = 1000
RANDOM_STATE = 42
DPI = 600

np.random.seed(RANDOM_STATE)


# ===================== Data Loading =====================

def load_tcga_data():
    rs = pd.read_csv(os.path.join(STEP3_DIR, 'TCGA_RiskScore_Result.csv'))
    rs = rs.rename(columns={'Unnamed: 0': 'sample_id'})
    rs['sample_id_15'] = rs['sample_id'].str[:15]
    rs = rs.drop_duplicates(subset='sample_id_15', keep='first')

    clin = pd.read_csv(XENA_CLINICAL_URL, sep='\t')
    clin = clin.rename(columns={'sampleID': 'sample_id_15'})
    merged = rs.merge(clin, on='sample_id_15', how='left')

    df = pd.DataFrame()
    df['OS'] = merged['OS'].values
    df['OS_time'] = merged['OS.time'].values
    df['RiskScore'] = merged['Risk_Score'].values
    df['Age'] = pd.to_numeric(merged['CDE_DxAge'], errors='coerce')
    df['Gender'] = (merged['gender'] == 'MALE').astype(float)
    df['IDH'] = np.nan
    df.loc[merged['G_CIMP_STATUS'].values == 'G-CIMP', 'IDH'] = 1.0
    df.loc[merged['G_CIMP_STATUS'].values == 'NON G-CIMP', 'IDH'] = 0.0

    df = df.dropna(subset=['OS', 'OS_time', 'RiskScore'])
    df = df[df['OS_time'] > 0].reset_index(drop=True)
    print(f"  TCGA: N={len(df)}, Age={df['Age'].notna().sum()}, IDH={df['IDH'].notna().sum()}")
    return df


def load_cgga_data():
    rs = pd.read_csv(os.path.join(STEP4_DIR, 'CGGA_RiskScore_Result.csv'), index_col=0)

    clin_zip = os.path.join(DATA_DIR, 'CGGA.mRNAseq_693_clinical.20200506.txt.zip')
    with zipfile.ZipFile(clin_zip, 'r') as z:
        target = [f for f in z.namelist() if f.endswith('.txt') and not f.startswith('__')][0]
        with z.open(target) as f:
            clin = pd.read_csv(f, sep='\t')
    clin = clin.set_index('CGGA_ID')

    common = rs.index.intersection(clin.index)
    df = pd.DataFrame(index=range(len(common)))
    df['OS'] = rs.loc[common, 'OS'].values
    df['OS_time'] = rs.loc[common, 'OS.time'].values
    df['RiskScore'] = rs.loc[common, 'RiskScore'].values
    df['Age'] = pd.to_numeric(clin.loc[common, 'Age'], errors='coerce').values
    df['Gender'] = (clin.loc[common, 'Gender'].values == 'Male').astype(float)

    idh_raw = clin.loc[common, 'IDH_mutation_status'].astype(str)
    df['IDH'] = np.nan
    df.loc[idh_raw.str.contains('Wildtype', case=False, na=False).values, 'IDH'] = 0.0
    df.loc[idh_raw.str.contains('Mutant', case=False, na=False).values, 'IDH'] = 1.0

    df = df.dropna(subset=['OS', 'OS_time', 'RiskScore'])
    df = df[df['OS_time'] > 0].reset_index(drop=True)
    print(f"  CGGA: N={len(df)}, Age={df['Age'].notna().sum()}, IDH={df['IDH'].notna().sum()}")
    return df


# ===================== Analysis Functions =====================

def run_cox_analysis(df, label, covariates):
    all_vars = ['RiskScore'] + covariates

    uni_rows = []
    for var in all_vars:
        subset = df[['OS', 'OS_time', var]].dropna()
        if len(subset) < 10:
            continue
        cph = CoxPHFitter()
        cph.fit(subset, duration_col='OS_time', event_col='OS')
        s = cph.summary.loc[var]
        uni_rows.append({
            'Variable': var, 'HR': np.exp(s['coef']),
            'Lower': np.exp(s['coef'] - 1.96 * s['se(coef)']),
            'Upper': np.exp(s['coef'] + 1.96 * s['se(coef)']),
            'P': s['p'], 'N': len(subset), 'Analysis': 'Univariate'
        })
    uni_results = pd.DataFrame(uni_rows)

    multi_cols = ['OS', 'OS_time'] + all_vars
    multi_subset = df[multi_cols].dropna()
    print(f"    {label} multivariate N={len(multi_subset)}")

    multi_rows = []
    if len(multi_subset) >= 20:
        cph = CoxPHFitter()
        cph.fit(multi_subset, duration_col='OS_time', event_col='OS')
        for var in all_vars:
            s = cph.summary.loc[var]
            multi_rows.append({
                'Variable': var, 'HR': np.exp(s['coef']),
                'Lower': np.exp(s['coef'] - 1.96 * s['se(coef)']),
                'Upper': np.exp(s['coef'] + 1.96 * s['se(coef)']),
                'P': s['p'], 'N': len(multi_subset), 'Analysis': 'Multivariate'
            })
    return uni_results, pd.DataFrame(multi_rows)


def plot_forest(uni_df, multi_df, title, ax):
    from matplotlib.lines import Line2D
    color_uni, color_multi = '#4DBBD5', '#E64B35'

    all_vars = list(uni_df['Variable'].unique()) if not uni_df.empty else []
    for v in (list(multi_df['Variable'].unique()) if not multi_df.empty else []):
        if v not in all_vars:
            all_vars.append(v)

    y_ticks, y_labels, plot_items = [], [], []
    y_pos = 0

    for var in all_vars:
        for src, color, suffix in [(uni_df, color_uni, 'U'), (multi_df, color_multi, 'M')]:
            row = src[src['Variable'] == var] if not src.empty else pd.DataFrame()
            if not row.empty:
                r = row.iloc[0]
                plot_items.append((y_pos, r['HR'], r['Lower'], r['Upper'], r['P'], color, suffix))
                y_ticks.append(y_pos)
                y_labels.append(f"{var} ({suffix})")
                y_pos += 1
        y_pos += 0.5

    ax.axvline(x=1, color='black', linestyle='--', linewidth=0.8, alpha=0.7)

    for (y, hr, lower, upper, p, color, suffix) in plot_items:
        marker = 's' if suffix == 'U' else 'o'
        ax.errorbar(hr, y, xerr=[[hr - lower], [upper - hr]],
                    fmt=marker, color=color, markersize=6,
                    ecolor=color, elinewidth=1.5, capsize=3, zorder=3)
        p_str = f"p={p:.3f}" if p >= 0.001 else "p<0.001"
        ax.text(upper * 1.05, y, f"HR={hr:.2f}, {p_str}",
                va='center', ha='left', fontsize=7, color=color)

    ax.set_xscale('log')
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlabel('Hazard Ratio (95% CI)', fontsize=9)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(handles=[
        Line2D([0], [0], marker='s', color='w', markerfacecolor=color_uni, markersize=7, label='Univariate'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=color_multi, markersize=7, label='Multivariate'),
    ], loc='upper right', fontsize=8)


def compute_cindex_bootstrap(df, predictors_dict, n_boot=N_BOOTSTRAP):
    results = []
    for name, cols in predictors_dict.items():
        subset = df[['OS', 'OS_time'] + cols].dropna()
        if len(subset) < 20:
            continue
        event = subset['OS'].astype(bool).values
        time = subset['OS_time'].values

        if len(cols) == 1:
            risk = subset[cols[0]].values
        else:
            cph = CoxPHFitter()
            cph.fit(subset, duration_col='OS_time', event_col='OS')
            risk = cph.predict_partial_hazard(subset).values.ravel()

        c_point = concordance_index_censored(event, time, risk)[0]

        rng = np.random.RandomState(RANDOM_STATE)
        boot_cs = []
        for _ in range(n_boot):
            idx = rng.choice(len(subset), size=len(subset), replace=True)
            try:
                boot_cs.append(concordance_index_censored(event[idx], time[idx], risk[idx])[0])
            except ValueError:
                continue

        ci_lo, ci_hi = np.percentile(boot_cs, 2.5), np.percentile(boot_cs, 97.5)
        results.append({'Model': name, 'C_index': c_point, 'CI_lower': ci_lo, 'CI_upper': ci_hi, 'N': len(subset)})
        print(f"    {name}: C={c_point:.4f} ({ci_lo:.4f}-{ci_hi:.4f}), N={len(subset)}")

    return pd.DataFrame(results)


def plot_calibration(df, timepoints_years, label, ax):
    colors = {1: '#00A087', 3: '#3C5488', 5: '#F39B7F'}
    subset = df[['OS', 'OS_time', 'RiskScore']].dropna()

    cph = CoxPHFitter()
    cph.fit(subset, duration_col='OS_time', event_col='OS')

    for yr in timepoints_years:
        days = yr * 365
        if days >= subset['OS_time'].max():
            continue

        predicted = cph.predict_survival_function(subset, times=[days]).values.ravel()
        n_bins = 5
        bin_edges = np.percentile(predicted, np.linspace(0, 100, n_bins + 1))
        bin_edges[-1] += 0.01
        bin_labels = np.clip(np.digitize(predicted, bin_edges) - 1, 0, n_bins - 1)

        pred_means, obs_means = [], []
        for b in range(n_bins):
            mask = bin_labels == b
            if mask.sum() < 5:
                continue
            pred_means.append(predicted[mask].mean())
            kmf = KaplanMeierFitter()
            kmf.fit(subset.loc[mask, 'OS_time'], event_observed=subset.loc[mask, 'OS'])
            obs_means.append(kmf.survival_function_at_times(days).values[0])

        if len(pred_means) > 1:
            ax.plot(pred_means, obs_means, 'o-', color=colors.get(yr, 'gray'),
                    label=f'{yr}-Year', markersize=6, linewidth=1.5)

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=1)
    ax.set_xlabel('Predicted Survival Probability', fontsize=10)
    ax.set_ylabel('Observed Survival Probability', fontsize=10)
    ax.set_title(f'Calibration Curve ({label})', fontsize=11, fontweight='bold')
    ax.legend(loc='lower right', frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
    ax.set_aspect('equal')


def plot_dca(df, label, ax):
    subset = df[['OS', 'OS_time', 'RiskScore']].dropna().copy()
    time_cutoff = min(365, subset['OS_time'].median())

    subset['outcome'] = 0
    subset.loc[(subset['OS'] == 1) & (subset['OS_time'] <= time_cutoff), 'outcome'] = 1
    subset = subset[~((subset['OS'] == 0) & (subset['OS_time'] < time_cutoff))]

    if len(subset) < 20:
        ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax.transAxes)
        return

    try:
        dca_result = dca(data=subset, outcome='outcome', modelnames=['RiskScore'],
                         thresholds=np.arange(0, 0.81, 0.01))
        for model_name, color, ls, disp in [('RiskScore', '#E64B35', '-', 'Risk Score'),
                                              ('All', 'gray', '--', 'Treat All'),
                                              ('None', 'black', ':', 'Treat None')]:
            d = dca_result[dca_result['model'] == model_name]
            if len(d) > 0:
                ax.plot(d['threshold'], d['net_benefit'], color=color, linestyle=ls, linewidth=2, label=disp)
    except Exception as e:
        print(f"    dcurves failed for {label}: {e}")

    ax.set_xlabel('Threshold Probability', fontsize=10)
    ax.set_ylabel('Net Benefit', fontsize=10)
    ax.set_title(f'Decision Curve Analysis ({label})', fontsize=11, fontweight='bold')
    ax.legend(loc='upper right', frameon=False, fontsize=9)
    ax.set_xlim(0, 0.8)
    ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)


def plot_roc_with_ci(df, timepoints_years, label, ax, n_boot=N_BOOTSTRAP):
    colors = {1: '#00A087', 3: '#3C5488', 5: '#F39B7F'}
    subset = df[['OS', 'OS_time', 'RiskScore']].dropna()

    for yr in timepoints_years:
        days = yr * 365
        work = subset.copy()
        work['target'] = np.nan
        work.loc[(work['OS'] == 1) & (work['OS_time'] <= days), 'target'] = 1
        work.loc[work['OS_time'] > days, 'target'] = 0
        work = work.dropna(subset=['target'])

        if len(work) < 20:
            continue

        fpr, tpr, _ = roc_curve(work['target'], work['RiskScore'])
        auc_point = auc(fpr, tpr)

        rng = np.random.RandomState(RANDOM_STATE + yr)
        boot_aucs = []
        for _ in range(n_boot):
            idx = rng.choice(len(work), size=len(work), replace=True)
            by, bx = work['target'].values[idx], work['RiskScore'].values[idx]
            if len(np.unique(by)) < 2:
                continue
            try:
                boot_aucs.append(auc(*roc_curve(by, bx)[:2]))
            except ValueError:
                continue

        ci_lo, ci_hi = np.percentile(boot_aucs, 2.5), np.percentile(boot_aucs, 97.5)
        ax.plot(fpr, tpr, color=colors.get(yr, 'gray'), linewidth=2.5,
                label=f'{yr}-Year AUC={auc_point:.3f} ({ci_lo:.3f}-{ci_hi:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=10)
    ax.set_ylabel('True Positive Rate', fontsize=10)
    ax.set_title(f'Time-dependent ROC ({label})', fontsize=11, fontweight='bold')
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)


def y_randomization(df, n_perm=N_BOOTSTRAP):
    subset = df[['OS', 'OS_time', 'RiskScore']].dropna()
    event = subset['OS'].astype(bool).values
    time = subset['OS_time'].values
    risk = subset['RiskScore'].values

    real_c = concordance_index_censored(event, time, risk)[0]

    rng = np.random.RandomState(RANDOM_STATE)
    null_cs = []
    for _ in range(n_perm):
        perm_idx = rng.permutation(len(subset))
        try:
            null_cs.append(concordance_index_censored(event[perm_idx], time[perm_idx], risk)[0])
        except ValueError:
            continue

    null_cs = np.array(null_cs)
    return real_c, null_cs, (null_cs >= real_c).mean()


# ===================== Main =====================

if __name__ == '__main__':
    print("=" * 60)
    print("Supplementary Statistical Validation")
    print("=" * 60)

    print("\nLoading data...")
    tcga = load_tcga_data()
    cgga = load_cgga_data()

    covariates = ['Age', 'Gender', 'IDH']

    # --- 1. Multivariate Cox ---
    print("\n[1/6] Multivariate Cox Regression...")
    tcga_uni, tcga_multi = run_cox_analysis(tcga, 'TCGA', covariates)
    cgga_uni, cgga_multi = run_cox_analysis(cgga, 'CGGA', covariates)

    pd.concat([tcga_uni, tcga_multi]).to_csv(os.path.join(RESULT_DIR, 'TableS1_Cox_TCGA.csv'), index=False)
    pd.concat([cgga_uni, cgga_multi]).to_csv(os.path.join(RESULT_DIR, 'TableS1_Cox_CGGA.csv'), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    plot_forest(tcga_uni, tcga_multi, 'TCGA Training Cohort', ax1)
    plot_forest(cgga_uni, cgga_multi, 'CGGA Validation Cohort', ax2)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, 'FigS1_Forest_Plot.png'), dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print("  -> FigS1 saved.")

    # --- 2. C-index ---
    print("\n[2/6] C-index with Bootstrap CI...")
    models = {
        'RiskScore': ['RiskScore'],
        'Age': ['Age'],
        'IDH': ['IDH'],
        'RiskScore+Age+IDH': ['RiskScore', 'Age', 'IDH'],
    }
    print("  TCGA:")
    tcga_ci = compute_cindex_bootstrap(tcga, models)
    print("  CGGA:")
    cgga_ci = compute_cindex_bootstrap(cgga, models)

    pd.concat([tcga_ci.assign(Cohort='TCGA'), cgga_ci.assign(Cohort='CGGA')]).to_csv(
        os.path.join(RESULT_DIR, 'TableS2_Cindex.csv'), index=False)
    print("  -> TableS2 saved.")

    # --- 3. Calibration ---
    print("\n[3/6] Calibration Curves...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    plot_calibration(tcga, [1, 3, 5], 'TCGA', ax1)
    plot_calibration(cgga, [1, 3, 5], 'CGGA', ax2)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, 'FigS2_Calibration.png'), dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print("  -> FigS2 saved.")

    # --- 4. DCA ---
    print("\n[4/6] Decision Curve Analysis...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    plot_dca(tcga, 'TCGA', ax1)
    plot_dca(cgga, 'CGGA', ax2)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, 'FigS3_DCA.png'), dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print("  -> FigS3 saved.")

    # --- 5. ROC with CI ---
    print("\n[5/6] Time-dependent ROC with Bootstrap CI...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    plot_roc_with_ci(tcga, [1, 3, 5], 'TCGA', ax1)
    plot_roc_with_ci(cgga, [1, 3, 5], 'CGGA', ax2)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, 'FigS4_ROC_with_CI.png'), dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print("  -> FigS4 saved.")

    # --- 6. Y-Randomization ---
    print("\n[6/6] Y-Randomization...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    y_rand_results = []
    for data, label, ax in [(tcga, 'TCGA', ax1), (cgga, 'CGGA', ax2)]:
        real_c, null_dist, p_val = y_randomization(data)
        y_rand_results.append({'Cohort': label, 'Real_Cindex': real_c, 'Permutation_P': p_val})
        print(f"    {label}: C={real_c:.4f}, P={p_val:.4f}")

        ax.hist(null_dist, bins=50, color='#4DBBD5', alpha=0.7, edgecolor='white', density=True)
        ax.axvline(real_c, color='#E64B35', linewidth=2.5, label=f'Observed C-index = {real_c:.4f}')
        ax.set_xlabel('C-index (Permuted)', fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        p_txt = 'P < 0.001' if p_val < 0.001 else f'P = {p_val:.3f}'
        ax.set_title(f'Y-Randomization ({label})\n{p_txt}', fontsize=11, fontweight='bold')
        ax.legend(loc='upper left', frameon=False)
        ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)

    plt.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, 'FigS5_Y_Randomization.png'), dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(y_rand_results).to_csv(os.path.join(RESULT_DIR, 'TableS3_Y_Randomization.csv'), index=False)
    print("  -> FigS5 + TableS3 saved.")

    print("\n" + "=" * 60)
    print("Done! All outputs:", RESULT_DIR)
    print("=" * 60)
